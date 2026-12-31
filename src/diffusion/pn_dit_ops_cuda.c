/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_dit_ops_cuda.c
 * @brief  The DiT op table on one CUDA die (pn_dit_ops_cuda.h): device buffers with a size-class
 *         cache, weights on the die, GEMM (Q8_0 dequant / BF16 widen to scratch + cuBLAS), norms, adaLN modulate,
 *         gates, activations, RoPE and bidirectional attention through Foundry's kernels.
 *
 * @status None
 * @issues See pn_dit_ops_cuda.h (refused shapes).
 * @todo   None
 */
#include "pn_dit_ops_cuda.h"

#include <stdio.h>
#include <string.h>

#ifndef USE_CUDA

const pn_dit_ops *pn_dit_ops_cuda(int device, char *err, size_t cap) {
    (void)device;
    if (err && cap)
        snprintf(err, cap, "this build has no CUDA (make USE_CUDA=1)");
    return NULL;
}
int pn_dit_cuda_take_error(char *err, size_t cap) {
    (void)err, (void)cap;
    return 0;
}
size_t pn_dit_cuda_bytes(size_t *peak) {
    if (peak)
        *peak = 0;
    return 0;
}
void pn_dit_cuda_mem(size_t *free_bytes, size_t *total_bytes) {
    if (free_bytes)
        *free_bytes = 0;
    if (total_bytes)
        *total_bytes = 0;
}
void pn_dit_cuda_sync(void) {}
void pn_dit_cuda_keep_bf16(int on) { (void)on; }
void pn_dit_cuda_trim(void) {}
void pn_dit_cuda_decode_stats_get(pn_dit_cuda_decode_stats *out) {
    if (out)
        memset(out, 0, sizeof(*out));
}

#else

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdlib.h>

#include "../formats/gguf_ingot.h"
#include "ingot/core/ingot_error.h"
#include "cuda/ingot_cuda_fc.h"
#include "pn_dit_ops_cuda_internal.h"

#ifndef ZC_RED
#define ZC_RED 0   /* red mutations for tests/test_zimage_cuda.c */
#endif
#ifndef PN_ACE_CUDA_RED
#define PN_ACE_CUDA_RED 0   /* red mutations for tests/test_acestep_cuda.c */
#endif
#define DC_CACHE_MAX ((size_t)1 << 30)   /* freed device bytes kept for reuse */
#define DC_CONV_FLOATS ((size_t)1 << 20) /* host staging for weight conversion */

struct pn_dit_buf {
    fc_buffer *buf;
    size_t n;     /* floats asked for */
    size_t cls;   /* the device buffer's bytes (its cache class) */
};

/* An uploaded weight: Q8_0 blocks, BF16 or f32 [out][in], and the bias. */
typedef struct {
    pn_dit_wtype type;
    fc_buffer *w, *bias;
    size_t bytes;
} dc_weight;

typedef struct {
    size_t cls;
    fc_buffer *buf;
} dc_cached;

static struct {
    fc_cuda_ctx *fc;
    int device;
    int failed;
    char err[256];
    size_t bytes, peak;
    dc_cached *cache;
    size_t n_cache, cap_cache, cache_bytes;
    fc_buffer *deq;          /* f32 scratch for a dequantised Q8_0 / widened BF16 weight */
    size_t deq_n;
    fc_buffer *ones, *zeros; /* layer_norm's identity affine */
    int ln_dim;
    fc_buffer *mask;         /* attention key mask as bytes */
    size_t mask_n;
    unsigned long long launches;
    int keep_bf16;           /* pn_dit_cuda_keep_bf16 */
} dc;

static pn_dit_ops dc_ops;

void pn_dit_cuda_fail(const char *fmt, ...) {
    if (dc.failed)
        return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(dc.err, sizeof(dc.err), fmt, ap);
    va_end(ap);
    dc.failed = 1;
}

int pn_dit_cuda_rc(int rc, const char *what) {
    dc.launches++;
    if (rc != 0)
        pn_dit_cuda_fail("%s: the kernel refused its arguments", what);
    return rc ? -1 : 0;
}

fc_cuda_ctx *pn_dit_cuda_fc(void) { return dc.fc; }
fc_buffer *pn_dit_cuda_buf(const pn_dit_buf *b) { return b ? b->buf : NULL; }
size_t pn_dit_cuda_len(const pn_dit_buf *b) { return b ? b->n : 0; }

int pn_dit_cuda_take_error(char *err, size_t cap) {
    if (!dc.failed)
        return 0;
    if (err && cap)
        snprintf(err, cap, "%s", dc.err);
    dc.failed = 0;
    dc.err[0] = 0;
    return 1;
}

size_t pn_dit_cuda_bytes(size_t *peak) {
    if (peak)
        *peak = dc.peak;
    return dc.bytes;
}

void pn_dit_cuda_mem(size_t *free_bytes, size_t *total_bytes) {
    size_t f = 0, t = 0;
    if (dc.fc)
        fc_mem_info_ctx(dc.fc, &f, &t);
    if (free_bytes)
        *free_bytes = f;
    if (total_bytes)
        *total_bytes = t;
}

void pn_dit_cuda_sync(void) {
    if (dc.fc)
        fc_sync_ctx(dc.fc);
}

void pn_dit_cuda_keep_bf16(int on) { dc.keep_bf16 = on != 0; }

static void dc_cache_flush(void);

void pn_dit_cuda_trim(void) {
    if (!dc.fc)
        return;
    fc_sync_ctx(dc.fc);
    dc_cache_flush();
}

/* ---- a coded file's tensors decoded on the die while a model loads (one lane) ---- */

static struct {
    ingot_fc *k;      /* Ingot's kernels, opened on the first tensor */
    int off;          /* they did not load: the CPU decodes */
    const ingot_reader *r;  /* the coded file (match entries are decoded with their sources) */
    ingot_fc_match *mm;     /* match lane, opened on the first match entry */
    int mm_off;             /* it did not open: match entries go to the CPU */
    int mm_said;            /* the first match entry left to the CPU was reported */
    pn_dit_cuda_decode_stats st;
} di;

/* A match entry: decoded by the match lane (its layer's walk, partners from the die pool). */
static int di_match(const ingot_entry *e, uint8_t *dst) {
    int rc = 0;
    if (!di.mm_off && !di.mm)
        rc = di.r ? ingot_fc_match_open(di.k, di.r, &di.mm) : -INGOT_EINVAL;
    di.mm_off |= rc != 0;
    if (!di.mm_off)
        rc = ingot_fc_match_to_host(di.mm, (size_t)(e - ingot_reader_entry(di.r, 0)), dst);
    if (rc && !di.mm_said) { /* the CPU decodes match entries with their sources: much slower */
        fprintf(stderr, "zimage: match tensor '%s' left to the CPU (%s)%s\n", e->name,
                ingot_error_name(rc), di.mm_off ? ": the match lane is off" : "");
        di.mm_said = 1;
    }
    if (di.mm_off)
        return -INGOT_EUNSUPPORTED;
    if (!rc) {
        di.st.match_tensors++;
        di.st.match_bytes += e->source_size;
    }
    return rc;
}

/* pn_gguf_decode_fn: e decoded on the die, copied back to dst. What the kernels do not take (other
 * modes, F32) or the die has no room for goes to the CPU (-INGOT_EUNSUPPORTED). */
static int di_decode(void *ctx, int lane, const ingot_entry *e, const uint8_t *payload, uint64_t size,
                     uint8_t *dst) {
    (void)ctx, (void)lane;
    if (!di.off && !di.k && (ZC_RED == 11 || ingot_fc_open(dc.fc, NULL, &di.k) != 0))
        di.off = 1;
    int rc = di.off ? -INGOT_EUNSUPPORTED
             : e->mode == INGOT_MODE_MATCH ? di_match(e, dst)
                                           : ingot_fc_decode_to_host(di.k, e, payload, size, dst);
    if (rc == -INGOT_EUNSUPPORTED || rc == -INGOT_ENOMEM) {
        di.st.cpu_tensors++;
        return -INGOT_EUNSUPPORTED;
    }
    if (rc)
        pn_dit_cuda_fail("'%s' did not decode on the die (%s)", e->name, ingot_error_name(rc));
    return rc;
}

static int cu_file_attach(void *be, void *file) {
    (void)be;
    const char *mode = getenv("PN_INGOT_DECODE");
    if (!pn_gguf_is_coded(file) || (mode && strcmp(mode, "cpu") == 0))
        return -1;
    memset(&di, 0, sizeof(di));
    di.r = pn_gguf_coded_reader(file);
    pn_gguf_set_decoder(file, di_decode, NULL, 1);
    return 0;
}

static void cu_file_detach(void *be, void *file) {
    (void)be;
    pn_gguf_set_decoder(file, NULL, NULL, 0);
    ingot_fc_stats st = {0};
    if (di.k)
        ingot_fc_get_stats(di.k, &st);
    di.st.die_tensors = st.tensors;
    di.st.die_bytes = st.source_bytes;
    di.st.die_s = st.build_s + st.put_s + st.kernel_s + st.get_s;
    ingot_fc_match_stats ms = {0};
    if (di.mm)
        ingot_fc_match_get_stats(di.mm, &ms);
    di.st.match_walks = ms.walks;
    di.st.match_s = ms.build_s + ms.put_s + ms.kernel_s + ms.gather_s + ms.get_s;
    di.st.match_kernel_s = ms.kernel_s;
    di.st.match_pool_peak = ms.pool_peak;
    di.st.match_held_peak = ms.held_peak;
    ingot_fc_match_close(di.mm); /* the partner pool goes before sampling */
    di.mm = NULL;
    ingot_fc_close(di.k);
    di.k = NULL;
}

void pn_dit_cuda_decode_stats_get(pn_dit_cuda_decode_stats *out) {
    if (out)
        *out = di.st;
}

/* ---- device memory: size classes, a cache of freed buffers ---- */

/* 4 KiB minimum, then 8 steps per power of two (at most 12.5 % slack). */
static size_t dc_class(size_t bytes) {
    if (bytes <= 4096)
        return 4096;
    size_t p = 4096;
    while (p * 2 <= bytes)
        p *= 2;
    const size_t step = p / 8;
    return (bytes + step - 1) / step * step;
}

static void dc_count(long long delta) {
    dc.bytes = (size_t)((long long)dc.bytes + delta);
    if (dc.bytes > dc.peak)
        dc.peak = dc.bytes;
}

static void dc_cache_flush(void) {
    for (size_t i = 0; i < dc.n_cache; i++) {
        fc_buffer_free(dc.cache[i].buf);
        dc_count(-(long long)dc.cache[i].cls);
    }
    dc.n_cache = 0;
    dc.cache_bytes = 0;
}

/* A device allocation of `bytes`: the cache flushed and the allocation retried when the die is full. */
static fc_buffer *dc_raw_alloc(size_t bytes) {
    fc_buffer *b = fc_buffer_alloc_ctx(dc.fc, bytes);
    if (!b && dc.n_cache) {
        fc_sync_ctx(dc.fc);
        dc_cache_flush();
        b = fc_buffer_alloc_ctx(dc.fc, bytes);
    }
    if (b) {
        dc_count((long long)bytes);
    } else {
        size_t f = 0, t = 0;
        fc_mem_info_ctx(dc.fc, &f, &t);
        fprintf(stderr, "pn_dit_cuda: %zu MiB on die %d failed (table %zu MiB, %zu MiB free)\n", bytes >> 20,
                dc.device, dc.bytes >> 20, f >> 20);
    }
    return b;
}

static void dc_raw_free(fc_buffer *b, size_t bytes) {
    if (!b)
        return;
    fc_buffer_free(b);
    dc_count(-(long long)bytes);
}

/* A buffer of class cls from the cache, else a new one. */
static fc_buffer *dc_get(size_t cls) {
    for (size_t i = dc.n_cache; i-- > 0;)
        if (dc.cache[i].cls == cls) {
            fc_buffer *b = dc.cache[i].buf;
            dc.cache[i] = dc.cache[--dc.n_cache];
            dc.cache_bytes -= cls;
            return b;
        }
    return dc_raw_alloc(cls);
}

/* Back to the cache (freed for real past DC_CACHE_MAX). Launches are stream-ordered, so a buffer a
 * pending kernel still uses is only handed to later work on the same stream. */
static void dc_put(fc_buffer *b, size_t cls) {
    if (!b)
        return;
    if (dc.cache_bytes + cls > DC_CACHE_MAX) {
        dc_raw_free(b, cls);
        return;
    }
    if (dc.n_cache == dc.cap_cache) {
        const size_t cap = dc.cap_cache ? dc.cap_cache * 2 : 64;
        dc_cached *g = realloc(dc.cache, cap * sizeof(*g));
        if (!g) {
            dc_raw_free(b, cls);
            return;
        }
        dc.cache = g, dc.cap_cache = cap;
    }
    dc.cache[dc.n_cache++] = (dc_cached){ cls, b };
    dc.cache_bytes += cls;
}

fc_buffer *pn_dit_cuda_tmp(size_t n) {
    fc_buffer *b = dc_get(dc_class((n ? n : 1) * sizeof(float)));
    if (!b)
        pn_dit_cuda_fail("temporary of %zu floats: device out of memory", n);
    return b;
}

void pn_dit_cuda_tmp_put(fc_buffer *b, size_t n) { dc_put(b, dc_class((n ? n : 1) * sizeof(float))); }

static pn_dit_buf *cu_alloc(void *be, size_t n) {
    (void)be;
    pn_dit_buf *b = calloc(1, sizeof(*b));
    if (!b)
        return NULL;
    b->n = n;
    b->cls = dc_class((n ? n : 1) * sizeof(float));
    if (!(b->buf = dc_get(b->cls))) {
        pn_dit_cuda_fail("buffer of %zu floats: device out of memory", n);
        free(b);
        return NULL;
    }
    return b;
}

static void cu_free(void *be, pn_dit_buf *b) {
    (void)be;
    if (!b)
        return;
    dc_put(b->buf, b->cls);
    free(b);
}

static int cu_upload(void *be, pn_dit_buf *dst, size_t at, const float *src, size_t n) {
    (void)be;
    if (!dst || !src || at > dst->n || n > dst->n - at)
        return -1;
    if (n) {
        fc_sync_ctx(dc.fc);
        fc_buffer_from_cpu_at(dst->buf, at * sizeof(float), src, n * sizeof(float));
    }
    return 0;
}

static int cu_download(void *be, float *dst, const pn_dit_buf *src, size_t at, size_t n) {
    (void)be;
    if (!dst || !src || at > src->n || n > src->n - at)
        return -1;
    fc_sync_ctx(dc.fc);
    if (n)
        fc_buffer_to_cpu_at(src->buf, dst, at * sizeof(float), n * sizeof(float));
    return dc.failed ? -1 : 0;
}

static int cu_copy(void *be, pn_dit_buf *dst, size_t dst_at, const pn_dit_buf *src, size_t src_at, size_t n) {
    (void)be;
    if (!dst || !src || dst_at > dst->n || n > dst->n - dst_at || src_at > src->n || n > src->n - src_at)
        return -1;
    if (n)
        fc_buffer_copy_d2d_ctx(dc.fc, dst->buf, dst_at * sizeof(float), src->buf, src_at * sizeof(float),
                               n * sizeof(float));
    return 0;
}

/* A view of b from element `at` (free with fc_buffer_free_view). */
static fc_buffer *view_at(const pn_dit_buf *b, size_t at) { return fc_buffer_offset_view(b->buf, at * sizeof(float)); }

static int fits(const pn_dit_buf *b, size_t rows, size_t dim) { return b && rows > 0 && dim > 0 && b->n / dim >= rows; }

/* ---- weights ---- */

static int cu_weight_upload(void *be, pn_dit_weight *w) {
    (void)be;
    if (!w || !w->data || w->out < 1 || w->in < 1)
        return -1;
    dc_weight *d = calloc(1, sizeof(*d));
    if (!d)
        return -1;
    const size_t n = (size_t)w->out * (size_t)w->in;
    int rc = 0;
    if (w->type == PN_DIT_W_Q8_0) {
        d->type = PN_DIT_W_Q8_0;
        d->bytes = (size_t)w->out * (size_t)(w->in / 32) * 34;
        if (w->in % 32 || !(d->w = dc_raw_alloc(d->bytes)))
            rc = -1;
        else
            fc_buffer_from_cpu_at(d->w, 0, w->data, d->bytes);
    } else if (w->type == PN_DIT_W_BF16 && dc.keep_bf16 && fc_widen_bf16_available_ctx(dc.fc) &&
               n <= 0x7fffffff / 2) {   /* as stored; each GEMM widens it (exact) */
        d->type = PN_DIT_W_BF16;
        d->bytes = n * sizeof(uint16_t);
        if (!(d->w = dc_raw_alloc(d->bytes)))
            rc = -1;
        else
            fc_buffer_from_cpu_at(d->w, 0, w->data, d->bytes);
    } else {
        d->type = PN_DIT_W_F32;
        d->bytes = n * sizeof(float);
        float *stage = w->type == PN_DIT_W_BF16 ? malloc(DC_CONV_FLOATS * sizeof(float)) : NULL;
        if (!(d->w = dc_raw_alloc(d->bytes)) || (w->type == PN_DIT_W_BF16 && !stage))
            rc = -1;
        else if (w->type == PN_DIT_W_F32)
            fc_buffer_from_cpu_at(d->w, 0, w->data, d->bytes);
        else
            for (size_t i0 = 0; i0 < n; i0 += DC_CONV_FLOATS) {
                const size_t k = n - i0 < DC_CONV_FLOATS ? n - i0 : DC_CONV_FLOATS;
                const uint16_t *s = (const uint16_t *)w->data + i0;
                for (size_t i = 0; i < k; i++) {
#if ZC_RED == 5
                    const uint32_t x = (uint32_t)s[i] << 15;   /* red: bf16 widened wrong */
#else
                    const uint32_t x = (uint32_t)s[i] << 16;
#endif
                    memcpy(&stage[i], &x, sizeof(float));
                }
                fc_buffer_from_cpu_at(d->w, i0 * sizeof(float), stage, k * sizeof(float));
            }
        free(stage);
    }
    if (rc == 0 && w->bias) {
        if (!(d->bias = dc_raw_alloc((size_t)w->out * sizeof(float))))
            rc = -1;
        else
            fc_buffer_from_cpu_at(d->bias, 0, w->bias, (size_t)w->out * sizeof(float));
    }
    if (rc != 0) {
        pn_dit_cuda_fail("weight %d x %d: device out of memory", w->out, w->in);
        dc_raw_free(d->w, d->bytes);
        free(d);
        return -1;
    }
    w->type = d->type;
    w->data = d;
    w->bias = NULL;
    return 0;
}

static void cu_weight_free(void *be, pn_dit_weight *w) {
    (void)be;
    dc_weight *d = w ? (dc_weight *)w->data : NULL;
    if (!d)
        return;
    fc_sync_ctx(dc.fc);
    dc_raw_free(d->w, d->bytes);
    dc_raw_free(d->bias, (size_t)w->out * sizeof(float));
    free(d);
    w->data = NULL;
}

fc_buffer *pn_dit_cuda_weight_f32(const pn_dit_weight *w, fc_buffer **bias) {
    const dc_weight *d = w ? (const dc_weight *)w->data : NULL;
    if (!d) {
        pn_dit_cuda_fail("weight is not on the die");
        return NULL;
    }
    if (bias)
        *bias = d->bias;
    if (d->type == PN_DIT_W_F32)
        return d->w;
    const size_t n = (size_t)w->out * (size_t)w->in;
    if (dc.deq_n < n) {
        fc_sync_ctx(dc.fc);
        dc_raw_free(dc.deq, dc.deq_n * sizeof(float));
        dc.deq_n = 0;
        if (!(dc.deq = dc_raw_alloc(n * sizeof(float)))) {
            pn_dit_cuda_fail("dequant scratch of %zu floats: device out of memory", n);
            return NULL;
        }
        dc.deq_n = n;
    }
    if (d->type == PN_DIT_W_BF16) {
#if PN_ACE_CUDA_RED == 1
        return dc.deq;   /* red: the scratch is not widened (it holds the last weight) */
#endif
        return pn_dit_cuda_rc(fc_widen_bf16_ctx(dc.fc, d->w, dc.deq, w->out, w->in, w->in * 2), "widen_bf16") ? NULL
                                                                                                              : dc.deq;
    }
    if (pn_dit_cuda_rc(fc_q8_0_to_f32_rows_ctx(dc.fc, d->w, dc.deq, w->out, w->in), "q8_0_to_f32_rows"))
        return NULL;
    return dc.deq;
}

/* ---- ops ---- */

static int cu_gemm(void *be, pn_dit_buf *y, const pn_dit_buf *x, const pn_dit_weight *w, int rows) {
    (void)be;
    if (!w || !fits(x, rows, w->in) || !fits(y, rows, w->out))
        return -1;
    fc_buffer *bias = NULL, *wf = pn_dit_cuda_weight_f32(w, &bias);
    if (!wf || pn_dit_cuda_rc(fc_sgemm_nt_ctx(dc.fc, x->buf, wf, y->buf, rows, w->out, w->in), "sgemm_nt"))
        return -1;
#if ZC_RED == 1
    bias = NULL;   /* red: bias dropped */
#endif
    return bias ? pn_dit_cuda_rc(fc_bias_add_nx_ctx(dc.fc, y->buf, bias, rows, w->out, 1), "bias_add_nx") : 0;
}

static int cu_rms_norm(void *be, pn_dit_buf *y, const pn_dit_buf *x, const pn_dit_buf *gamma, int rows, int dim,
                       float eps) {
    (void)be;
    if (!fits(x, rows, dim) || !fits(y, rows, dim) || (gamma && gamma->n < (size_t)dim))
        return -1;
    fc_rms_norm_nx_ctx(dc.fc, x->buf, gamma ? gamma->buf : NULL, y->buf, dim, eps, rows);
    return pn_dit_cuda_rc(0, "rms_norm_nx");
}

static int cu_layer_norm(void *be, pn_dit_buf *y, const pn_dit_buf *x, int rows, int dim, float eps) {
    (void)be;
    if (!fits(x, rows, dim) || !fits(y, rows, dim))
        return -1;
    if (dc.ln_dim != dim) {   /* gamma 1, beta 0: LayerNorm with no affine */
        float *h = malloc((size_t)dim * sizeof(float));
        if (!h)
            return -1;
        fc_sync_ctx(dc.fc);
        dc_raw_free(dc.ones, (size_t)dc.ln_dim * sizeof(float));
        dc_raw_free(dc.zeros, (size_t)dc.ln_dim * sizeof(float));
        dc.ln_dim = 0;
        dc.ones = dc_raw_alloc((size_t)dim * sizeof(float));
        dc.zeros = dc_raw_alloc((size_t)dim * sizeof(float));
        if (dc.ones && dc.zeros) {
            for (int i = 0; i < dim; i++)
                h[i] = 1.0f;
            fc_buffer_from_cpu_at(dc.ones, 0, h, (size_t)dim * sizeof(float));
            memset(h, 0, (size_t)dim * sizeof(float));
            fc_buffer_from_cpu_at(dc.zeros, 0, h, (size_t)dim * sizeof(float));
            dc.ln_dim = dim;
        }
        free(h);
        if (!dc.ln_dim) {
            pn_dit_cuda_fail("layer_norm: device out of memory");
            return -1;
        }
    }
#if ZC_RED == 10
    eps = 1.0f;   /* red: wrong epsilon */
#endif
    return pn_dit_cuda_rc(fc_layer_norm_bias_nx_ctx(dc.fc, x->buf, dc.ones, dc.zeros, y->buf, dim, rows, eps),
                          "layer_norm_bias_nx");
}

static int cu_head_rms_norm(void *be, pn_dit_buf *x, const pn_dit_buf *gamma, int rows, int heads, int head_dim,
                            float eps) {
    (void)be;
    if (!fits(x, rows, (size_t)heads * head_dim) || !gamma || gamma->n < (size_t)head_dim)
        return -1;
#if ZC_RED == 6
    fc_qk_rms_norm_ctx(dc.fc, x->buf, gamma->buf, rows, head_dim, eps);   /* red: only the first rows heads */
#else
    fc_qk_rms_norm_ctx(dc.fc, x->buf, gamma->buf, rows * heads, head_dim, eps);
#endif
    return pn_dit_cuda_rc(0, "qk_rms_norm");
}

static int cu_modulate(void *be, pn_dit_buf *x, const pn_dit_buf *scale, size_t scale_at, const pn_dit_buf *shift,
                       size_t shift_at, int one_plus, int rows, int dim) {
    (void)be;
    if (!one_plus || !fits(x, rows, dim) || !scale || scale_at > scale->n || scale->n - scale_at < (size_t)dim ||
        (shift && (shift_at > shift->n || shift->n - shift_at < (size_t)dim)))
        return -1;
#if ZC_RED == 2
    scale_at = 0;   /* red: adaLN chunk offset ignored */
#endif
    fc_buffer *sv = view_at(scale, scale_at), *bv = shift ? view_at(shift, shift_at) : NULL;
    int rc = sv && (!shift || bv) ? fc_modulate_nx_ctx(dc.fc, x->buf, sv, bv, x->buf, rows, dim, dim, dim) : -1;
    fc_buffer_free_view(sv);
    fc_buffer_free_view(bv);
    return pn_dit_cuda_rc(rc, "modulate_nx");
}

static int cu_gated_add(void *be, pn_dit_buf *x, const pn_dit_buf *y, const pn_dit_buf *gate, size_t gate_at,
                        int use_tanh, int rows, int dim) {
    (void)be;
    if (!fits(x, rows, dim) || !fits(y, rows, dim) || !gate || gate_at > gate->n || gate->n - gate_at < (size_t)dim)
        return -1;
#if ZC_RED == 9
    use_tanh = !use_tanh;   /* red: gate form flipped */
#endif
    fc_buffer *gv = view_at(gate, gate_at);
    int rc = gv ? fc_gated_add_nx_ctx(dc.fc, x->buf, gv, y->buf, rows, dim, dim, dim, use_tanh) : -1;
    fc_buffer_free_view(gv);
    return pn_dit_cuda_rc(rc, "gated_add_nx");
}

static int cu_swiglu(void *be, pn_dit_buf *out, const pn_dit_buf *a, const pn_dit_buf *b, size_t n) {
    (void)be;
    if (!out || !a || !b || out->n < n || a->n < n || b->n < n || n < 1 || n > 0x7fffffff)
        return -1;
    return pn_dit_cuda_rc(fc_swiglu_nx_ctx(dc.fc, a->buf, b->buf, out->buf, 1, (int)n, (int)n, (int)n), "swiglu_nx");
}

static int cu_silu(void *be, pn_dit_buf *x, size_t n) {
    (void)be;
    if (!x || x->n < n || n > 0x7fffffff)
        return -1;
    if (n)
        fc_silu_ctx(dc.fc, x->buf, x->buf, (int)n);
    return pn_dit_cuda_rc(0, "silu");
}

static int cu_add(void *be, pn_dit_buf *x, const pn_dit_buf *y, size_t n) {
    (void)be;
    if (!x || !y || x->n < n || y->n < n || n > 0x7fffffff)
        return -1;
    if (n)
        fc_add_ctx(dc.fc, x->buf, y->buf, x->buf, (int)n);
    return pn_dit_cuda_rc(0, "add");
}

static int cu_rope(void *be, pn_dit_buf *x, const pn_dit_buf *cos_t, const pn_dit_buf *sin_t, int rows, int heads,
                   int head_dim, pn_dit_rope_layout layout) {
    (void)be;
    const int half = head_dim / 2;
    if (head_dim % 2 || !fits(x, rows, (size_t)heads * head_dim) || !fits(cos_t, rows, half) || !fits(sin_t, rows, half))
        return -1;
#if ZC_RED == 3
    int inter = layout != PN_DIT_ROPE_INTERLEAVED;   /* red: pair layout flipped */
#else
    int inter = layout == PN_DIT_ROPE_INTERLEAVED;
#endif
    return pn_dit_cuda_rc(fc_rope3_apply_ctx(dc.fc, x->buf, cos_t->buf, sin_t->buf, rows, heads, head_dim,
                                             heads * head_dim, inter),
                          "rope3_apply");
}

/* The float key mask as bytes on the die (1 = valid). */
static fc_buffer *mask_bytes(const pn_dit_buf *m, int n) {
    float *h = malloc((size_t)n * sizeof(float));
    unsigned char *u = malloc((size_t)n);
    fc_buffer *out = NULL;
    if (h && u && cu_download(NULL, h, m, 0, (size_t)n) == 0) {
        for (int i = 0; i < n; i++)
            u[i] = h[i] != 0.0f;
        if (dc.mask_n < (size_t)n) {
            dc_raw_free(dc.mask, dc_class(dc.mask_n));
            dc.mask_n = 0;
            if ((dc.mask = dc_raw_alloc(dc_class((size_t)n))))
                dc.mask_n = (size_t)n;
        }
        if (dc.mask) {
            fc_buffer_from_cpu_at(dc.mask, 0, u, (size_t)n);
            out = dc.mask;
        }
    }
    free(h), free(u);
    return out;
}

static int cu_attn(void *be, pn_dit_buf *out, const pn_dit_buf *q, const pn_dit_buf *k, const pn_dit_buf *v,
                   const pn_dit_attn_shape *s) {
    (void)be;
    if (!s || s->heads < 1 || s->kv_heads < 1 || s->heads % s->kv_heads || s->window == 0 ||
        !fits(q, s->rows_q, (size_t)s->heads * s->head_dim) || !fits(out, s->rows_q, (size_t)s->heads * s->head_dim) ||
        !fits(k, s->rows_k, (size_t)s->kv_heads * s->head_dim) || !fits(v, s->rows_k, (size_t)s->kv_heads * s->head_dim) ||
        (s->key_mask && s->key_mask->n < (size_t)s->rows_k))
        return -1;
    fc_attn_bidir_shape sh = { 0 };
    sh.n_heads = s->heads, sh.n_kv_heads = s->kv_heads, sh.head_dim = s->head_dim;
    sh.n_q = s->rows_q, sh.n_k = s->rows_k;
    sh.ld_q = sh.ld_out = s->heads * s->head_dim;
    sh.ld_k = sh.ld_v = s->kv_heads * s->head_dim;
    sh.radius = s->window < 0 ? 0 : s->window;
    sh.scale = s->scale != 0.0f ? s->scale : 1.0f / sqrtf((float)s->head_dim);
#if ZC_RED == 4
    sh.scale = 1.0f / (float)s->head_dim;   /* red: wrong score scale */
#endif
    fc_buffer *mask = s->key_mask ? mask_bytes(s->key_mask, s->rows_k) : NULL;
    if (s->key_mask && !mask)
        return -1;
    return pn_dit_cuda_rc(fc_attn_bidir_ctx(dc.fc, q->buf, k->buf, v->buf, out->buf, &sh, mask, NULL, NULL, 1),
                          "attn_bidir");
}

const pn_dit_ops *pn_dit_ops_cuda(int device, char *err, size_t cap) {
    if (dc.fc) {
        if (device == dc.device)
            return &dc_ops;
        if (err && cap)
            snprintf(err, cap, "the DiT table is already on device %d", dc.device);
        return NULL;
    }
    fc_cuda_ctx *fc = fc_cuda_init_device(device);
    const char *why = !fc                              ? "no CUDA device"
                      : !fc_dit_available_ctx(fc)      ? "Foundry's DiT kernels are not in this build's PTX header"
                      : !fc_encoder_available_ctx(fc)  ? "Foundry's encoder kernels are not in this build's PTX header"
                      : !fc_vocoder_available_ctx(fc)  ? "Foundry's vocoder kernels are not in this build's PTX header"
                                                       : NULL;
    if (why) {
        if (err && cap)
            snprintf(err, cap, "device %d: %s", device, why);
        if (fc)
            fc_cuda_ctx_free(fc);
        return NULL;
    }
    dc.fc = fc;
    dc.device = device;
    dc_ops = (pn_dit_ops){
        .name = "cuda",
        .backend = NULL,
        .alloc = cu_alloc,
        .free_buf = cu_free,
        .upload = cu_upload,
        .download = cu_download,
        .copy = cu_copy,
        .gemm = cu_gemm,
        .rms_norm = cu_rms_norm,
        .layer_norm = cu_layer_norm,
        .head_rms_norm = cu_head_rms_norm,
        .modulate = cu_modulate,
        .gated_add = cu_gated_add,
        .swiglu = cu_swiglu,
        .silu = cu_silu,
        .add = cu_add,
        .rope = cu_rope,
        .attn = cu_attn,
        .weight_upload = cu_weight_upload,
        .weight_free = cu_weight_free,
        .file_attach = cu_file_attach,
        .file_detach = cu_file_detach,
    };
    return &dc_ops;
}

#endif /* USE_CUDA */
