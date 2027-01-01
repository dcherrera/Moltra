/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_ops_cuda.c
 * @brief  The vocoder op table on one CUDA die (vocoder_ops_cuda.h): memory, convolutions,
 *         linear, elementwise ops and norms. LSTM, attention, layout and the DSP heads are in
 *         vocoder_ops_cuda_dsp.c.
 * @status complete
 * @issues See vocoder_ops_cuda.h (ops not on the die yet set the error).
 * @todo   None
 *
 * Synthetic addresses: each allocation gets a range in a non-canonical address window, so
 * pn_vbuf.ptr + n stays meaningful and lands in the same allocation; vc_view turns a pointer
 * back into a Foundry buffer view at that offset. Bases only grow, so the table stays sorted.
 */
#include "vocoder_ops_cuda.h"

#include <stdio.h>
#include <string.h>

#ifndef USE_CUDA

const pn_voc_ops *pn_voc_ops_cuda(int device, char *err, size_t cap)
{
    (void)device;
    if (err && cap)
        snprintf(err, cap, "this build has no CUDA (make USE_CUDA=1)");
    return NULL;
}
int pn_voc_cuda_take_error(char *err, size_t cap) { (void)err; (void)cap; return 0; }
void pn_voc_cuda_profile_report(FILE *f) { (void)f; }
int pn_voc_cuda_device(void) { return -1; }

unsigned long long pn_voc_cuda_launches(void) { return 0; }
size_t pn_voc_cuda_bytes(size_t *peak) { if (peak) *peak = 0; return 0; }
void pn_voc_cuda_sync(void) {}
void pn_voc_cuda_trim(void) {}

#else

#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <time.h>

#include "vocoder_ops_cuda_internal.h"

#define VC_BASE ((uintptr_t)0x4000000000000000ull)   /* non-canonical: a host read faults */
#define VC_ALIGN 256u
#ifndef VC_RED
#define VC_RED 0   /* red mutations for tests/test_vocoder_ops_cuda.c */
#endif
#define VC_CACHE_MAX ((size_t)2 << 30)   /* freed device bytes kept for reuse (PN_VOC_CUDA_CACHE_MB overrides) */
#define VC_PI 3.14159265358979323846

vc_state vc_g;
static pn_voc_ops vc_ops;

void vc_fail(const char *fmt, ...)
{
    if (vc_g.failed)
        return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(vc_g.err, sizeof(vc_g.err), fmt, ap);
    va_end(ap);
    vc_g.failed = 1;
}

static double vc_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Profile: the time since the previous launch ended (host work + this launch) goes to what. */
static void vc_prof(const char *what)
{
    fc_sync_ctx(vc_g.fc);
    double t = vc_now();
    int i = 0;
    while (i < vc_g.n_prof && vc_g.prof_ops[i].what != what)
        i++;
    if (i == vc_g.n_prof && vc_g.n_prof < 64)
        vc_g.prof_ops[vc_g.n_prof++].what = what;
    if (i < 64) {
        vc_g.prof_ops[i].calls++;
        vc_g.prof_ops[i].s += vc_g.prof_last > 0 ? t - vc_g.prof_last : 0.0;
    }
    vc_g.prof_last = t;
}

void vc_rc(int rc, const char *what)
{
    vc_g.launches++;
    if (vc_g.prof)
        vc_prof(what);
    if (rc != 0)
        vc_fail("%s: the kernel refused its arguments", what);
}

/* The allocation holding address a, or NULL. */
static vc_alloc *vc_find(uintptr_t a)
{
    size_t lo = 0, hi = vc_g.n_allocs;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (vc_g.allocs[mid].base <= a)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo == 0)
        return NULL;
    vc_alloc *e = &vc_g.allocs[lo - 1];
    return a < e->base + e->bytes ? e : NULL;
}

fc_buffer *vc_view(const pn_vbuf *p, size_t count, const char *what)
{
    uintptr_t a = p ? (uintptr_t)p->ptr : 0;
    vc_alloc *e = a ? vc_find(a) : NULL;
    if (!e || a + count * sizeof(float) > e->base + e->bytes) {
        vc_fail("%s: buffer is not device memory of this table, or too small", what);
        return NULL;
    }
    fc_buffer *v = fc_buffer_offset_view(e->buf, a - e->base);
    if (!v)
        vc_fail("%s: out of host memory", what);
    return v;
}

fc_buffer *vc_view_opt(const pn_vbuf *p, size_t count, const char *what, int *bad)
{
    if (!p || !p->ptr)
        return NULL;
    fc_buffer *v = vc_view(p, count, what);
    if (!v)
        *bad = 1;
    return v;
}

void vc_put(fc_buffer *v)
{
    if (v)
        fc_buffer_free_view(v);
}

fc_buffer *vc_scratch(int which, size_t n)
{
    fc_buffer **b = which ? &vc_g.scratch_b : &vc_g.scratch_a;
    size_t *have = which ? &vc_g.scratch_b_n : &vc_g.scratch_a_n;
    if (*have >= n && *b)
        return *b;
    fc_buffer_free(*b);
    *b = fc_buffer_alloc_ctx(vc_g.fc, (n ? n : 1) * sizeof(float));
    *have = *b ? n : 0;
    if (!*b)
        vc_fail("scratch of %zu floats: device out of memory", n);
    return *b;
}

fc_buffer *vc_hann(int n)
{
    if (vc_g.window && vc_g.window_n == n)
        return vc_g.window;
    float *w = malloc(sizeof(float) * (size_t)n);
    if (!w) {
        vc_fail("hann window: out of host memory");
        return NULL;
    }
    for (int i = 0; i < n; i++)   /* torch.hann_window(n, periodic = True) */
        w[i] = (float)(0.5 - 0.5 * cos(2.0 * VC_PI * (double)i / (double)n));
    fc_buffer_free(vc_g.window);
    vc_g.window = fc_buffer_alloc_ctx(vc_g.fc, sizeof(float) * (size_t)n);
    if (vc_g.window)
        fc_buffer_from_cpu_n(vc_g.window, w, sizeof(float) * (size_t)n);
    else
        vc_fail("hann window: device out of memory");
    vc_g.window_n = vc_g.window ? n : 0;
    free(w);
    return vc_g.window;
}

/* ---- memory ---- */

/* Size class: 4 KiB minimum, then 8 steps per power of two (at most 12.5 % slack). */
static size_t vc_class(size_t bytes)
{
    if (bytes <= 4096)
        return 4096;
    size_t p = 4096;
    while (p * 2 <= bytes)
        p *= 2;
    size_t step = p / 8;
    return (bytes + step - 1) / step * step;
}

static void vc_cache_free(void)
{
    for (size_t i = 0; i < vc_g.n_cache; i++)
        fc_buffer_free(vc_g.cache[i].buf);
    vc_g.n_cache = 0;
    vc_g.cache_bytes = 0;
}

/* A device buffer of class cls: from the cache, else a new one (the cache freed and retried when
 * the die is full). */
static fc_buffer *vc_get(size_t cls)
{
    for (size_t i = vc_g.n_cache; i-- > 0;)
        if (vc_g.cache[i].cls == cls) {
            fc_buffer *b = vc_g.cache[i].buf;
            vc_g.cache[i] = vc_g.cache[--vc_g.n_cache];
            vc_g.cache_bytes -= cls;
            return b;
        }
    fc_buffer *b = fc_buffer_alloc_ctx(vc_g.fc, cls);
    if (!b && vc_g.n_cache) {
        vc_cache_free();
        b = fc_buffer_alloc_ctx(vc_g.fc, cls);
    }
    return b;
}

/* Back to the cache (up to cache_max bytes), else freed. */
static void vc_put_buf(fc_buffer *b, size_t cls)
{
    if (vc_g.cache_bytes + cls <= vc_g.cache_max) {
        if (vc_g.n_cache == vc_g.cap_cache) {
            size_t cap = vc_g.cap_cache ? 2 * vc_g.cap_cache : 256;
            vc_cached *c = realloc(vc_g.cache, cap * sizeof(*c));
            if (c) {
                vc_g.cache = c;
                vc_g.cap_cache = cap;
            }
        }
        if (vc_g.n_cache < vc_g.cap_cache) {
            vc_g.cache[vc_g.n_cache].cls = cls;
            vc_g.cache[vc_g.n_cache++].buf = b;
            vc_g.cache_bytes += cls;
            return;
        }
    }
    fc_buffer_free(b);
}

fc_buffer *vc_tmp(size_t n)
{
    fc_buffer *b = vc_get(vc_class((n ? n : 1) * sizeof(float)));
    if (!b) {
        vc_fail("scratch of %zu floats: device out of memory", n);
        return NULL;
    }
    vc_g.bytes += (n ? n : 1) * sizeof(float);   /* an op's scratch counts in the table's bytes and peak */
    if (vc_g.bytes > vc_g.peak)
        vc_g.peak = vc_g.bytes;
    return b;
}

void vc_tmp_put(fc_buffer *b, size_t n)
{
    if (b) {
        vc_put_buf(b, vc_class((n ? n : 1) * sizeof(float)));
        vc_g.bytes -= (n ? n : 1) * sizeof(float);
    }
}

/* The GEMM path for a groups-1 conv big enough to pay for its transposes. */
static int vc_use_gemm(const fc_voc_conv1d_shape *s)
{
    int mode = vc_conv_mode();
    if (s->groups != 1 || mode == VC_CONV_DIRECT)
        return 0;
    return mode == VC_CONV_GEMM || ((size_t)s->Cin * s->K >= 64 && (size_t)s->Cout * s->T_out >= 65536);
}

static int vc_alloc_fn(pn_vbuf *b, size_t count)
{
    size_t bytes = (count ? count : 1) * sizeof(float), cls = vc_class(bytes);
    fc_buffer *buf = vc_get(cls);
    if (!buf)
        return -1;
    if (vc_g.n_allocs == vc_g.cap_allocs) {
        size_t cap = vc_g.cap_allocs ? 2 * vc_g.cap_allocs : 256;
        vc_alloc *a = realloc(vc_g.allocs, cap * sizeof(*a));
        if (!a) {
            vc_put_buf(buf, cls);
            return -1;
        }
        vc_g.allocs = a;
        vc_g.cap_allocs = cap;
    }
    /* zeroed, as the table promises (a cached buffer holds its last user's data) */
#if VC_RED == 4
    if (bytes / 4 > 0x7FFFFFFF) {   /* red: never zeroed */
#else
    if (bytes / 4 > 0x7FFFFFFF ||
        fc_voc_axpbz_ctx(vc_g.fc, NULL, NULL, buf, (int)(bytes / 4), 0.0f, 0.0f) != 0) {
#endif
        vc_put_buf(buf, cls);
        return -1;
    }
    vc_g.launches++;
    vc_alloc *e = &vc_g.allocs[vc_g.n_allocs++];
    e->base = vc_g.next_base;
    e->bytes = bytes;
    e->buf = buf;
    e->cls = cls;
    vc_g.next_base += (bytes + 2 * VC_ALIGN - 1) / VC_ALIGN * VC_ALIGN;   /* a gap after each */
    vc_g.bytes += bytes;
    if (vc_g.bytes > vc_g.peak)
        vc_g.peak = vc_g.bytes;
    b->ptr = (float *)e->base;
    b->count = count;
    return 0;
}

static void vc_release_fn(pn_vbuf *b)
{
    if (!b || !b->ptr)
        return;
    vc_alloc *e = vc_find((uintptr_t)b->ptr);
    if (e && e->base == (uintptr_t)b->ptr) {
        vc_put_buf(e->buf, e->cls);
        vc_g.bytes -= e->bytes;
        size_t i = (size_t)(e - vc_g.allocs);
        memmove(e, e + 1, (vc_g.n_allocs - i - 1) * sizeof(*e));
        vc_g.n_allocs--;
    } else {
        vc_fail("release of a pointer this table did not allocate");
    }
    b->ptr = NULL;
    b->count = 0;
}

static int vc_upload_fn(pn_vbuf *dst, const float *src, size_t count)
{
    fc_buffer *v = vc_view(dst, count, "upload");
    if (!v)
        return -1;
    fc_buffer_from_cpu_n(v, src, count * sizeof(float));
    vc_put(v);
    return 0;
}

static int vc_download_fn(float *dst, const pn_vbuf *src, size_t count)
{
    fc_buffer *v = vc_view(src, count, "download");
    if (!v)
        return -1;
    fc_sync_ctx(vc_g.fc);
    fc_buffer_to_cpu_n(v, dst, count * sizeof(float));
    vc_put(v);
    return 0;
}

/* ---- convolutions, linear ---- */

static int one(int v) { return v ? v : 1; }

static void vc_conv1d(const pn_voc_conv1d *p, const pn_vbuf *x, const pn_vbuf *w,
                      const pn_vbuf *bias, pn_vbuf *y)
{
    fc_voc_conv1d_shape s = { p->batch, p->c_in, p->c_out, p->t_in, p->t_out, p->kernel,
                          one(p->stride), one(p->dilation), one(p->groups), p->pad_left };
    int bad = 0;
    fc_buffer *vx = vc_view(x, (size_t)s.B * s.Cin * s.T_in, "conv1d x");
    fc_buffer *vw = vc_view(w, (size_t)s.Cout * (s.Cin / s.groups) * s.K, "conv1d w");
    fc_buffer *vb = vc_view_opt(bias, (size_t)s.Cout, "conv1d bias", &bad);
    fc_buffer *vy = vc_view(y, (size_t)s.B * s.Cout * s.T_out, "conv1d y");
    int g = vx && vw && vy && !bad && vc_use_gemm(&s) ? vc_conv1d_gemm(&s, vx, vw, vb, vy) : 1;
    if (vx && vw && vy && !bad && g == 1)
        vc_rc(fc_conv1d_ctx(vc_g.fc, vx, vw, vb, NULL, vy, &s), "conv1d");
    vc_put(vx); vc_put(vw); vc_put(vb); vc_put(vy);
}

static void vc_conv_t1d(const pn_voc_conv_t1d *p, const pn_vbuf *x, const pn_vbuf *w,
                        const pn_vbuf *bias, pn_vbuf *y)
{
    fc_voc_conv1d_shape s = { p->batch, p->c_in, p->c_out, p->t_in, p->t_out, p->kernel,
                          one(p->stride), 1, one(p->groups), p->pad_left };
    int bad = 0;
    fc_buffer *vx = vc_view(x, (size_t)s.B * s.Cin * s.T_in, "conv_transpose1d x");
    fc_buffer *vw = vc_view(w, (size_t)s.Cin * (s.Cout / s.groups) * s.K, "conv_transpose1d w");
    fc_buffer *vb = vc_view_opt(bias, (size_t)s.Cout, "conv_transpose1d bias", &bad);
    fc_buffer *vy = vc_view(y, (size_t)s.B * s.Cout * s.T_out, "conv_transpose1d y");
    int g = vx && vw && vy && !bad && vc_use_gemm(&s) ? vc_convt1d_gemm(&s, vx, vw, vb, vy) : 1;
    if (vx && vw && vy && !bad && g == 1)
        vc_rc(fc_conv_transpose1d_ctx(vc_g.fc, vx, vw, vb, NULL, vy, &s), "conv_transpose1d");
    vc_put(vx); vc_put(vw); vc_put(vb); vc_put(vy);
}

static void vc_conv2d(const pn_voc_conv2d *p, const pn_vbuf *x, const pn_vbuf *w,
                      const pn_vbuf *bias, pn_vbuf *y)
{
    (void)p; (void)x; (void)w; (void)bias; (void)y;
    vc_fail("conv2d is not on the die yet");
}

static void vc_linear(int rows, int in, int out, const pn_vbuf *x, const pn_vbuf *w,
                      const pn_vbuf *bias, pn_vbuf *y)
{
    int bad = 0;
    fc_buffer *vx = vc_view(x, (size_t)rows * in, "linear x");
    fc_buffer *vw = vc_view(w, (size_t)out * in, "linear w");
    fc_buffer *vb = vc_view_opt(bias, (size_t)out, "linear bias", &bad);
    fc_buffer *vy = vc_view(y, (size_t)rows * out, "linear y");
    if (vx && vw && vy && !bad) {
        vc_rc(fc_sgemm_nt_ctx(vc_g.fc, vx, vw, vy, rows, out, in), "linear (cuBLAS)");
        if (vb)
            vc_rc(fc_bias_add_nx_ctx(vc_g.fc, vy, vb, rows, out, 1), "linear bias");
    }
    vc_put(vx); vc_put(vw); vc_put(vb); vc_put(vy);
}

/* ---- elementwise ---- */

static int vc_act_code(pn_voc_act a)
{
    switch (a) {
    case PN_VOC_ACT_NONE: return FC_VA_NONE;
    case PN_VOC_ACT_LEAKY_RELU: return FC_VA_LEAKY_RELU;
    case PN_VOC_ACT_RELU: return FC_VA_RELU;
    case PN_VOC_ACT_TANH: return FC_VA_TANH;
    case PN_VOC_ACT_SIGMOID: return FC_VA_SIGMOID;
    case PN_VOC_ACT_MISH: return FC_VA_MISH;
    case PN_VOC_ACT_GELU_ERF: return FC_VA_GELU_ERF;
    case PN_VOC_ACT_GELU_TANH: return FC_VA_GELU_TANH;
    case PN_VOC_ACT_EXP: return FC_VA_EXP;
    case PN_VOC_ACT_SIN: return FC_VA_SIN;
    case PN_VOC_ACT_SILU: return FC_VA_SILU;
    case PN_VOC_ACT_CLAMP: return FC_VA_CLAMP;
    default: break;
    }
    return -1;
}

static void vc_act(pn_voc_act act, float param, size_t n, const pn_vbuf *x, pn_vbuf *y)
{
    fc_buffer *vx = vc_view(x, n, "act x"), *vy = vc_view(y, n, "act y");
    if (vx && vy)
        vc_rc(fc_voc_act_ctx(vc_g.fc, vx, vy, (int)n, vc_act_code(act), param), "act");
    vc_put(vx); vc_put(vy);
}

static void vc_snake(const pn_voc_snake *p, const pn_vbuf *x, const pn_vbuf *alpha,
                     const pn_vbuf *beta, pn_vbuf *y)
{
    size_t n = (size_t)p->batch * p->channels * p->t;
    fc_snake_shape s = { p->batch, p->channels, p->t, (long long)p->channels * p->t, p->t, 1,
                         p->log_scale, p->eps };
    int bad = 0;
    fc_buffer *vx = vc_view(x, n, "snake x"), *vy = vc_view(y, n, "snake y");
    fc_buffer *va = vc_view(alpha, (size_t)p->channels, "snake alpha");
    fc_buffer *vb = p->has_beta ? vc_view(beta, (size_t)p->channels, "snake beta") : NULL;
    bad = p->has_beta && !vb;
    if (vx && vy && va && !bad)
        vc_rc(fc_snake_ctx(vc_g.fc, vx, vy, va, vb, &s), "snake");
    vc_put(vx); vc_put(vy); vc_put(va); vc_put(vb);
}

static void vc_axpbz(size_t n, float a, const pn_vbuf *x, float b, const pn_vbuf *z, pn_vbuf *y)
{
    int bad = 0;
    fc_buffer *vx = vc_view(x, n, "axpbz x"), *vz = vc_view_opt(z, n, "axpbz z", &bad);
    fc_buffer *vy = vc_view(y, n, "axpbz y");
    if (vx && vy && !bad)
        vc_rc(fc_voc_axpbz_ctx(vc_g.fc, vx, vz, vy, (int)n, a, b), "axpbz");
    vc_put(vx); vc_put(vz); vc_put(vy);
}

static void vc_mul(size_t n, const pn_vbuf *x, const pn_vbuf *z, pn_vbuf *y)
{
    fc_buffer *vx = vc_view(x, n, "mul x"), *vz = vc_view(z, n, "mul z"), *vy = vc_view(y, n, "mul y");
    if (vx && vz && vy) {
        fc_mul_ctx(vc_g.fc, vx, vz, vy, (int)n);
        vc_g.launches++;
    }
    vc_put(vx); vc_put(vz); vc_put(vy);
}

static void vc_channel_affine(int batch, int channels, int t, const pn_vbuf *x,
                              const pn_vbuf *scale, const pn_vbuf *shift, pn_vbuf *y)
{
    size_t n = (size_t)batch * channels * t;
    int bad = 0;
    fc_buffer *vx = vc_view(x, n, "channel_affine x"), *vy = vc_view(y, n, "channel_affine y");
    fc_buffer *vs = vc_view_opt(scale, (size_t)channels, "channel_affine scale", &bad);
    fc_buffer *vh = vc_view_opt(shift, (size_t)channels, "channel_affine shift", &bad);
    if (vx && vy && !bad)
        vc_rc(fc_voc_channel_affine_ctx(vc_g.fc, vx, vy, vs, vh, batch, channels, t), "channel_affine");
    vc_put(vx); vc_put(vy); vc_put(vs); vc_put(vh);
}

/* ---- norms ---- */

static void vc_instance_norm(const pn_voc_norm *p, const pn_vbuf *x, const pn_vbuf *gamma,
                             const pn_vbuf *beta, pn_vbuf *y)
{
    size_t n = (size_t)p->batch * p->channels * p->t, nc = (size_t)p->batch * p->channels;
    int bad = 0;
    fc_buffer *vx = vc_view(x, n, "instance_norm x"), *vy = vc_view(y, n, "instance_norm y");
    fc_buffer *vg = vc_view_opt(gamma, nc, "instance_norm gamma", &bad);
    fc_buffer *vb = vc_view_opt(beta, nc, "instance_norm beta", &bad);
    if (vx && vy && !bad)
        vc_rc(fc_instance_norm_gb_ctx(vc_g.fc, vx, vy, p->batch, p->channels, p->t, vg, vb,
                                      p->channels, p->eps), "instance_norm");
    vc_put(vx); vc_put(vy); vc_put(vg); vc_put(vb);
}

static void vc_layer_norm_cf(const pn_voc_norm *p, const pn_vbuf *x, const pn_vbuf *gamma,
                             const pn_vbuf *beta, pn_vbuf *y)
{
    size_t n = (size_t)p->batch * p->channels * p->t;
    int bad = 0;
    fc_buffer *vx = vc_view(x, n, "layer_norm_cf x"), *vy = vc_view(y, n, "layer_norm_cf y");
    fc_buffer *vg = vc_view_opt(gamma, (size_t)p->channels, "layer_norm_cf gamma", &bad);
    fc_buffer *vb = vc_view_opt(beta, (size_t)p->channels, "layer_norm_cf beta", &bad);
    if (vx && vy && !bad)
        vc_rc(fc_layer_norm_cf_ctx(vc_g.fc, vx, vy, vg, vb, p->batch, p->channels, p->t, p->eps),
              "layer_norm_cf");
    vc_put(vx); vc_put(vy); vc_put(vg); vc_put(vb);
}

static void vc_layer_norm_cl(const pn_voc_norm *p, const pn_vbuf *x, const pn_vbuf *gamma,
                             const pn_vbuf *beta, pn_vbuf *y)
{
    size_t n = (size_t)p->t * p->channels;
    fc_buffer *vx = vc_view(x, n, "layer_norm_cl x"), *vy = vc_view(y, n, "layer_norm_cl y");
    fc_buffer *vg = vc_view(gamma, (size_t)p->channels, "layer_norm_cl gamma");
    fc_buffer *vb = vc_view(beta, (size_t)p->channels, "layer_norm_cl beta");
    if (vx && vy && vg && vb)
        vc_rc(fc_layer_norm_bias_nx_ctx(vc_g.fc, vx, vg, vb, vy, p->channels, p->t, p->eps),
              "layer_norm_cl");
    vc_put(vx); vc_put(vy); vc_put(vg); vc_put(vb);
}

static void vc_group_norm(const pn_voc_norm *p, int groups, const pn_vbuf *x,
                          const pn_vbuf *gamma, const pn_vbuf *beta, pn_vbuf *y)
{
    (void)p; (void)groups; (void)x; (void)gamma; (void)beta; (void)y;
    vc_fail("group_norm is not on the die yet");
}

/* ---- the codec / speaker-encoder ops (foundry vocoder_codec.cuh) ---- */

static void vc_rms_norm(int rows, int dim, float eps, const pn_vbuf *x, const pn_vbuf *w, pn_vbuf *y)
{
    size_t n = (size_t)rows * dim;
    int bad = 0;
    fc_buffer *vx = vc_view(x, n, "rms_norm x"), *vy = vc_view(y, n, "rms_norm y");
    fc_buffer *vw = vc_view_opt(w, (size_t)dim, "rms_norm w", &bad);
    if (vx && vy && !bad)
        vc_rc(fc_voc_rms_norm_ctx(vc_g.fc, vx, vy, vw, rows, dim, eps), "rms_norm");
    vc_put(vx); vc_put(vy); vc_put(vw);
}

/* 1 / theta^(2i / dim) in float (the CPU table's), on the die for the last (theta, dim). */
static fc_buffer *vc_rope_freqs(int dim, float theta)
{
    static fc_buffer *freqs;
    static int f_dim;
    static float f_theta;
    float inv[512];
    if (freqs && f_dim == dim && f_theta == theta)
        return freqs;
    if (dim / 2 > 512)
        return NULL;
    for (int i = 0; i < dim / 2; i++)
        inv[i] = 1.0f / powf(theta, (float)(2 * i) / (float)dim);
    if (freqs && f_dim != dim) {
        fc_buffer_free(freqs);
        freqs = NULL;
    }
    if (!freqs)
        freqs = fc_buffer_alloc_ctx(vc_g.fc, sizeof(float) * (size_t)(dim / 2));
    if (freqs)
        fc_buffer_from_cpu_n(freqs, inv, sizeof(float) * (size_t)(dim / 2));
    f_dim = freqs ? dim : 0;
    f_theta = theta;
    return freqs;
}

static void vc_rope_neox(int rows, int heads, int dim, int pos0, float theta, pn_vbuf *x)
{
    fc_buffer *vx = vc_view(x, (size_t)rows * heads * dim, "rope_neox x"), *fr = vc_rope_freqs(dim, theta);
    if (!fr)
        vc_fail("rope_neox: frequencies (dim %d) not on the die", dim);
    if (vx && fr)
        vc_rc(fc_voc_rope_neox_ctx(vc_g.fc, vx, fr, rows, heads, dim, pos0), "rope_neox");
    vc_put(vx);
}

/* Host row ids on the die (kept, grown on demand). */
static fc_buffer *vc_ids(const int *ids, int rows)
{
    static fc_buffer *buf;
    static size_t cap;
    size_t bytes = sizeof(int) * (size_t)rows;
    if (cap < bytes) {
        fc_buffer_free(buf);
        buf = fc_buffer_alloc_ctx(vc_g.fc, bytes);
        cap = buf ? bytes : 0;
    }
    if (buf)
        fc_buffer_from_cpu_n(buf, ids, bytes);
    return buf;
}

static void vc_gather_rows(int rows, int dim, const pn_vbuf *table, const int *ids, int accumulate,
                           pn_vbuf *y)
{
    const int table_rows = table && dim > 0 ? (int)(table->count / (size_t)dim) : 0;
    for (int r = 0; r < rows; r++)
        if (ids[r] < 0 || ids[r] >= table_rows) {
            vc_fail("gather_rows: id %d outside the table's %d rows", ids[r], table_rows);
            return;
        }
    fc_buffer *vt = vc_view(table, (size_t)table_rows * dim, "gather_rows table");
    fc_buffer *vy = vc_view(y, (size_t)rows * dim, "gather_rows y"), *vi = vc_ids(ids, rows);
    if (!vi)
        vc_fail("gather_rows: device out of memory");
    if (vt && vy && vi)
#if VC_RED == 6
        (void)accumulate;
        vc_rc(fc_voc_gather_rows_ctx(vc_g.fc, vt, table_rows, vi, vy, rows, dim, 0), "gather_rows");   /* red */
#else
        vc_rc(fc_voc_gather_rows_ctx(vc_g.fc, vt, table_rows, vi, vy, rows, dim, accumulate), "gather_rows");
#endif
    vc_put(vt); vc_put(vy);
}

/* ---- the table ---- */

const pn_voc_ops *pn_voc_ops_cuda(int device, char *err, size_t cap)
{
    if (vc_g.fc)
        return &vc_ops;
    fc_cuda_ctx *fc = fc_cuda_init_device(device);
    if (!fc || !fc_vocoder_available_ctx(fc)) {
        if (err && cap)
            snprintf(err, cap, "CUDA device %d: %s", device,
                     fc ? "Foundry's vocoder kernels are not in this build's PTX header"
                        : "no device (driver or CUDA_VISIBLE_DEVICES)");
        if (fc)
            fc_cuda_ctx_free(fc);
        return NULL;
    }
    vc_g.fc = fc;
    vc_g.device = device;
    vc_g.next_base = VC_BASE;
    vc_g.prof = getenv("PN_VOC_CUDA_PROFILE") && atoi(getenv("PN_VOC_CUDA_PROFILE"));
    const char *cache_mb = getenv("PN_VOC_CUDA_CACHE_MB");
    vc_g.cache_max = cache_mb && *cache_mb ? (size_t)strtoull(cache_mb, NULL, 10) << 20 : VC_CACHE_MAX;
    vc_ops = (pn_voc_ops){
        .name = "cuda",
        .alloc = vc_alloc_fn, .release = vc_release_fn,
        .upload = vc_upload_fn, .download = vc_download_fn,
        .conv1d = vc_conv1d, .conv_transpose1d = vc_conv_t1d, .conv2d = vc_conv2d,
        .linear = vc_linear,
        .act = vc_act, .snake = vc_snake, .axpbz = vc_axpbz, .mul = vc_mul,
        .channel_affine = vc_channel_affine,
        .instance_norm = vc_instance_norm, .layer_norm_cf = vc_layer_norm_cf,
        .layer_norm_cl = vc_layer_norm_cl, .group_norm = vc_group_norm,
        .lstm_seq = vc_lstm_seq, .attn = vc_attn, .transpose = vc_transpose,
        .upsample_nearest = vc_upsample_nearest, .interp_linear = vc_interp_linear,
        .pad_reflect = vc_pad_reflect, .concat_rows = vc_concat_rows,
        .sinegen = vc_sinegen, .stft_mag_phase = vc_stft_mag_phase,
        .istft_head = vc_istft_head,
        .rms_norm = vc_rms_norm, .rope_neox = vc_rope_neox, .gather_rows = vc_gather_rows,
    };
    return &vc_ops;
}

int pn_voc_cuda_take_error(char *err, size_t cap)
{
    if (!vc_g.failed)
        return 0;
    if (err && cap)
        snprintf(err, cap, "%s", vc_g.err);
    vc_g.failed = 0;
    vc_g.err[0] = '\0';
    return 1;
}

int pn_voc_cuda_device(void) { return vc_g.fc ? vc_g.device : -1; }

unsigned long long pn_voc_cuda_launches(void) { return vc_g.launches; }

size_t pn_voc_cuda_bytes(size_t *peak)
{
    if (peak)
        *peak = vc_g.peak;
    return vc_g.bytes;
}

void pn_voc_cuda_profile_report(FILE *f)
{
    double total = 0.0;
    for (int i = 0; i < vc_g.n_prof; i++)
        total += vc_g.prof_ops[i].s;
    for (int pass = 0; pass < vc_g.n_prof; pass++) {   /* largest first */
        int best = -1;
        for (int i = 0; i < vc_g.n_prof; i++)
            if (vc_g.prof_ops[i].calls && (best < 0 || vc_g.prof_ops[i].s > vc_g.prof_ops[best].s))
                best = i;
        if (best < 0)
            break;
        fprintf(f, "  %-22s %8llu launches %9.1f ms %5.1f%%\n", vc_g.prof_ops[best].what,
                vc_g.prof_ops[best].calls, vc_g.prof_ops[best].s * 1e3,
                total > 0 ? 100.0 * vc_g.prof_ops[best].s / total : 0.0);
        vc_g.prof_ops[best].calls = 0;
    }
}

void pn_voc_cuda_sync(void)
{
    if (vc_g.fc)
        fc_sync_ctx(vc_g.fc);
}

void pn_voc_cuda_trim(void)
{
    if (!vc_g.fc)
        return;
    fc_sync_ctx(vc_g.fc);
    vc_cache_free();
}

#endif /* USE_CUDA */
