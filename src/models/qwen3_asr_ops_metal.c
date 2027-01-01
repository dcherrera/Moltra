/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_ops_metal.c
 * @brief  The Qwen3-ASR encoder op table on the Apple GPU (see qwen3_asr_ops_metal.h). Every op encodes into the
 *         backend's shared command buffer (auto batch); upload and download sync first, so an encode is a few
 *         command buffers, not one per op.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "qwen3_asr_ops_metal.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef USE_METAL

#include "../core/engine.h"
#include "../formats/gguf.h"
#include "llama.h"
#include "llama_metal.h"
#include "metal/fm_metal.h"
#include "qwen3_asr_load.h"

#define STEM_SUB 8   /* chunks per stem pass: conv2's patches are 13.8 MB a chunk */

typedef struct {
    const void *host;   /* the model's vector (left as it is) */
    fm_buffer *dev;     /* its copy in a Metal buffer */
} vec_copy;

typedef struct {
    fm_bufref ref;
} metal_weight;

typedef struct {
    fm_region *region;
    const uint8_t *map;
    size_t map_size;
    vec_copy *vecs;            /* the weight vectors' Metal copies, found by host pointer */
    int n_vecs, cap_vecs;
    pn_asr_weight **bound;     /* matrices whose dev is set (cleared on free) */
    int n_bound, cap_bound;
    fm_buffer *conv_out;       /* conv_out with its columns in the stem's (freq, channel) order */
    metal_weight conv_out_w;
    fm_buffer *col, *y1, *y2, *y3;   /* stem scratch, grown */
    fm_buffer *pe;             /* positional rows [pe_rows][pe_d] */
    int pe_rows, pe_d;
} asr_metal;

static fm_bufref ref(const pn_asr_buf *b)
{
    return fm_bufref_at((fm_buffer *)b->p, 0);
}

/* A weight vector (host memory, the model's) by its Metal copy; anything else is one of this table's buffers. */
static fm_bufref vref(const asr_metal *c, const pn_asr_buf *b)
{
    for (int i = 0; i < c->n_vecs; i++)
        if (c->vecs[i].host == b->p)
            return fm_bufref_at(c->vecs[i].dev, 0);
    return ref(b);
}

static int grow(fm_buffer **b, size_t floats)
{
    size_t bytes = (floats ? floats : 1) * sizeof(float);
    if (*b && fm_buffer_size(*b) >= bytes)
        return 0;
    fm_buffer_free(*b);
    *b = fm_buffer_alloc(bytes);
    return *b ? 0 : -1;
}

static int mt_alloc(void *ctx, pn_asr_buf *b, size_t n)
{
    (void)ctx;
    b->p = fm_buffer_alloc((n ? n : 1) * sizeof(float));
    b->n = n;
    return b->p ? 0 : -1;
}

static void mt_release(void *ctx, pn_asr_buf *b)
{
    (void)ctx;
    fm_buffer_free(b->p);   /* the command buffer keeps the MTLBuffer alive while it still runs */
    b->p = NULL;
    b->n = 0;
}

static int mt_upload(void *ctx, pn_asr_buf *dst, const float *src, size_t n)
{
    (void)ctx;
    if (!dst->p || n > dst->n)
        return -1;
    fm_sync();   /* no queued kernel may still read or write it */
    memcpy(fm_buffer_data(dst->p), src, n * sizeof(float));
    return 0;
}

static int mt_download(void *ctx, float *dst, const pn_asr_buf *src, size_t n)
{
    (void)ctx;
    if (!src->p || n > src->n)
        return -1;
    fm_sync();
    memcpy(dst, fm_buffer_data(src->p), n * sizeof(float));
    return 0;
}

/* A matrix inside the mapping, bound in place (BF16 only). */
static int bind_matrix(asr_metal *c, pn_asr_weight *w, char *err, size_t cap)
{
    if (w->dev)
        return 0;
    const uint8_t *h = w->host;
    size_t bytes = (size_t)w->rows * (size_t)w->cols * 2;
    if (w->type != PN_ASR_W_BF16) {
        snprintf(err, cap, "an encoder matrix is not BF16 (type %d)", (int)w->type);
        return -1;
    }
    metal_weight *d = calloc(1, sizeof(*d));
    if (!d || !h || h < c->map || (size_t)(h - c->map) + bytes > c->map_size ||
        fm_region_bind(c->region, (size_t)(h - c->map), bytes, &d->ref) != 0) {
        free(d);
        snprintf(err, cap, "an encoder matrix (%d x %d) cannot be bound in place", w->rows, w->cols);
        return -1;
    }
    if (c->n_bound == c->cap_bound) {
        int nc = c->cap_bound ? 2 * c->cap_bound : 64;
        pn_asr_weight **g = realloc(c->bound, (size_t)nc * sizeof(*g));
        if (!g) {
            free(d);
            return -1;
        }
        c->bound = g;
        c->cap_bound = nc;
    }
    c->bound[c->n_bound++] = w;
    w->dev = d;
    return 0;
}

static int mt_upload_weight(void *ctx, pn_asr_weight *w)
{
    char err[128];
    return bind_matrix(ctx, w, err, sizeof(err));
}

/* A weight vector's copy in a Metal buffer (the model's vector stays as it is, so the CPU tables still run it). */
static int copy_vec(asr_metal *c, const pn_asr_buf *b)
{
    if (!b->p || b->n == 0)
        return 0;
    if (c->n_vecs == c->cap_vecs) {
        int nc = c->cap_vecs ? 2 * c->cap_vecs : 256;
        vec_copy *g = realloc(c->vecs, (size_t)nc * sizeof(*g));
        if (!g)
            return -1;
        c->vecs = g;
        c->cap_vecs = nc;
    }
    fm_buffer *d = fm_buffer_alloc(b->n * sizeof(float));
    if (!d)
        return -1;
    memcpy(fm_buffer_data(d), b->p, b->n * sizeof(float));
    c->vecs[c->n_vecs++] = (vec_copy){ b->p, d };
    return 0;
}

/* Drop every vector copy and matrix handle. */
static void unbind_all(asr_metal *c)
{
    fm_sync();
    for (int i = 0; i < c->n_vecs; i++)
        fm_buffer_free(c->vecs[i].dev);
    c->n_vecs = 0;
    for (int i = 0; i < c->n_bound; i++) {
        free(c->bound[i]->dev);
        c->bound[i]->dev = NULL;
    }
    c->n_bound = 0;
}

static int mt_gemm_bias(void *ctx, pn_asr_buf *y, const pn_asr_buf *x, const pn_asr_weight *w, const pn_asr_buf *b,
                        int rows)
{
    const asr_metal *c = ctx;
    const metal_weight *d = w->dev;
    if (rows == 0)
        return 0;
    if (!d || rows < 0 || x->n < (size_t)rows * (size_t)w->cols || y->n < (size_t)rows * (size_t)w->rows)
        return -1;
    fm_gemm_bf16(ref(x), d->ref, b ? vref(c, b) : ref(x), ref(y), rows, w->rows, w->cols, b ? FM_BF16_BIAS : 0);
    return 0;
}

static int mt_layer_norm_bias(void *ctx, pn_asr_buf *y, const pn_asr_buf *x, const pn_asr_buf *g, const pn_asr_buf *b,
                              int rows, int d, float eps)
{
    return fm_layer_norm_bias(ref(x), vref(ctx, g), vref(ctx, b), ref(y), rows, d, eps);
}

static int mt_gelu_erf(void *ctx, pn_asr_buf *x, size_t n)
{
    (void)ctx;
    return n ? fm_gelu_erf(ref(x), n) : 0;
}

static int mt_add(void *ctx, pn_asr_buf *y, const pn_asr_buf *a, size_t n)
{
    (void)ctx;
    if (n > 0x7fffffffu)
        return -1;
    fm_add(y->p, a->p, y->p, (int)n);
    return 0;
}

/* The stem on n chunks (mel = [n][n_mels][chunk_frames]), STEM_SUB at a time: three im2col + GEMM (bias, GELU)
 * convs, channel-last throughout, the last conv's rows (time, freq) so conv_out reads each token's features
 * contiguously. */
static int mt_stem(void *ctx, pn_asr_buf *y, const pn_asr_buf *mel, const pn_asr_encoder_weights *w, int n, int nm,
                   int cf)
{
    asr_metal *c = ctx;
    int ch = w->conv[0].rows, h1 = (nm + 1) / 2, w1 = (cf + 1) / 2, h2 = (h1 + 1) / 2, w2 = (w1 + 1) / 2;
    int h3 = (h2 + 1) / 2, w3 = (w2 + 1) / 2, d = w->conv_out.rows;
    const metal_weight *k0 = w->conv[0].dev, *k1 = w->conv[1].dev, *k2 = w->conv[2].dev;
    if (!k0 || !k1 || !k2 || !c->conv_out || w->conv_out.cols != ch * h3 || y->n < (size_t)n * (size_t)w3 * (size_t)d ||
        mel->n < (size_t)n * (size_t)nm * (size_t)cf)
        return -1;
    size_t sub = STEM_SUB, p1 = (size_t)h1 * w1, p2 = (size_t)h2 * w2, p3 = (size_t)h3 * w3;
    size_t col = sub * (p1 * 9 > p2 * ch * 9 ? p1 * 9 : p2 * (size_t)ch * 9);
    if (grow(&c->col, col) || grow(&c->y1, sub * p1 * ch) || grow(&c->y2, sub * p2 * ch) || grow(&c->y3, sub * p3 * ch))
        return -1;
    fm_bufref cr = fm_bufref_at(c->col, 0), r1 = fm_bufref_at(c->y1, 0), r2 = fm_bufref_at(c->y2, 0);
    fm_bufref r3 = fm_bufref_at(c->y3, 0);
    const unsigned act = FM_BF16_BIAS | FM_BF16_GELU;
    for (int c0 = 0; c0 < n; c0 += STEM_SUB) {
        int nb = n - c0 < STEM_SUB ? n - c0 : STEM_SUB;
        fm_bufref in = fm_bufref_at(mel->p, (size_t)c0 * (size_t)nm * (size_t)cf * sizeof(float));
        fm_bufref out = fm_bufref_at(y->p, (size_t)c0 * (size_t)w3 * (size_t)d * sizeof(float));
        if (fm_im2col_3x3s2(in, cr, nb, nm, cf, 1, FM_IM2COL_ROWS_YX) != 0)
            return -1;
        fm_gemm_bf16(cr, k0->ref, vref(c, &w->conv_b[0]), r1, nb * (int)p1, ch, 9, act);
        if (fm_im2col_3x3s2(r1, cr, nb, h1, w1, ch, FM_IM2COL_ROWS_YX) != 0)
            return -1;
        fm_gemm_bf16(cr, k1->ref, vref(c, &w->conv_b[1]), r2, nb * (int)p2, ch, ch * 9, act);
        if (fm_im2col_3x3s2(r2, cr, nb, h2, w2, ch, FM_IM2COL_ROWS_XY) != 0)
            return -1;
        fm_gemm_bf16(cr, k2->ref, vref(c, &w->conv_b[2]), r3, nb * (int)p3, ch, ch * 9, act);
        fm_gemm_bf16(r3, c->conv_out_w.ref, r3, out, nb * w3, d, ch * h3, 0);
    }
    return 0;
}

static int mt_attn_window_bidir(void *ctx, pn_asr_buf *out, const pn_asr_buf *q, const pn_asr_buf *k,
                                const pn_asr_buf *v, int n_tok, int n_head, int head_dim, const int *win, int n_win)
{
    (void)ctx;
    /* A fresh list per call: the queued layers before this one may still read the last one. */
    fm_buffer *wl = fm_buffer_alloc(((size_t)n_win + 1) * sizeof(int32_t));
    if (!wl)
        return -1;
    int32_t *p = fm_buffer_data(wl);
    for (int i = 0; i <= n_win; i++)
        p[i] = win[i];
    int rc = fm_attn_window_bidir(ref(q), ref(k), ref(v), ref(out), fm_bufref_at(wl, 0), n_tok, n_head, head_dim,
                                  n_win);
    fm_buffer_free(wl);
    return rc;
}

/* Positional rows 0 .. rows - 1 of width d, the C reference's formula operation for operation. */
static int pe_table(asr_metal *c, int rows, int d)
{
    if (c->pe && c->pe_rows >= rows && c->pe_d == d)
        return 0;
    fm_sync();
    fm_buffer_free(c->pe);
    if (!(c->pe = fm_buffer_alloc((size_t)rows * (size_t)d * sizeof(float))))
        return -1;
    float *t = fm_buffer_data(c->pe);
    int half = d / 2;
    double inc = log(10000.0) / (double)(half - 1);
    for (int p = 0; p < rows; p++) {
        float pos = (float)p;
        for (int i = 0; i < half; i++) {
            float st = pos * (float)exp(-inc * (double)i);
            t[(size_t)p * (size_t)d + (size_t)i] = sinf(st);
            t[(size_t)p * (size_t)d + (size_t)(half + i)] = cosf(st);
        }
    }
    c->pe_rows = rows;
    c->pe_d = d;
    return 0;
}

static int mt_sinusoid_pe_add(void *ctx, pn_asr_buf *x, int n_tok, int d, const int *chunk_start, int n_chunks)
{
    asr_metal *c = ctx;
    if (n_tok <= 0 || n_chunks <= 0 || d < 4 || x->n < (size_t)n_tok * (size_t)d)
        return n_tok == 0 ? 0 : -1;
    int longest = 0;
    for (int k = 0; k < n_chunks; k++) {
        int end = k + 1 < n_chunks ? chunk_start[k + 1] : n_tok;
        longest = end - chunk_start[k] > longest ? end - chunk_start[k] : longest;
    }
    fm_buffer *idx = fm_buffer_alloc((size_t)n_tok * sizeof(int32_t));
    if (!idx || pe_table(c, longest, d) != 0) {
        fm_buffer_free(idx);
        return -1;
    }
    int32_t *ix = fm_buffer_data(idx);
    for (int k = 0; k < n_chunks; k++) {
        int end = k + 1 < n_chunks ? chunk_start[k + 1] : n_tok;
        for (int t = chunk_start[k]; t < end; t++)
            ix[t] = t - chunk_start[k];
    }
    int rc = fm_add_rows_indexed(ref(x), fm_bufref_at(c->pe, 0), fm_bufref_at(idx, 0), n_tok, d);
    fm_buffer_free(idx);
    return rc;
}

/* conv_out [d][ch * h3] (column k * h3 + f) as [d][h3 * ch] (column f * ch + k): the stem's row layout. */
static int permute_conv_out(asr_metal *c, const pn_asr_weight *w, int ch, int h3)
{
    if (w->type != PN_ASR_W_BF16 || w->cols != ch * h3)
        return -1;
    size_t n = (size_t)w->rows * (size_t)w->cols;
    if (!(c->conv_out = fm_buffer_alloc(n * 2)))
        return -1;
    const uint16_t *s = w->host;
    uint16_t *t = fm_buffer_data(c->conv_out);
    for (int o = 0; o < w->rows; o++)
        for (int k = 0; k < ch; k++)
            for (int f = 0; f < h3; f++)
                t[(size_t)o * w->cols + (size_t)f * ch + k] = s[(size_t)o * w->cols + (size_t)k * h3 + f];
    c->conv_out_w.ref = fm_bufref_at(c->conv_out, 0);
    return 0;
}

int pn_asr_ops_metal_bind(pn_asr_ops *ops, pn_asr_encoder_weights *w, const pn_asr_hparams *hp, char *err,
                          size_t err_cap)
{
    asr_metal *c = ops ? ops->ctx : NULL;
    if (!c || !w || !hp || hp->n_layer > PN_ASR_MAX_ENC_LAYERS)
        return -1;
    int h3 = (((hp->n_mels + 1) / 2 + 1) / 2 + 1) / 2, rc = 0;
    for (int i = 0; i < 3 && rc == 0; i++)
        rc = bind_matrix(c, &w->conv[i], err, err_cap) || copy_vec(c, &w->conv_b[i]);
    if (rc == 0 && !c->conv_out && permute_conv_out(c, &w->conv_out, w->conv[0].rows, h3) != 0) {
        snprintf(err, err_cap, "conv_out is not BF16 [d][channels x %d]", h3);
        rc = -1;
    }
    for (int l = 0; l < hp->n_layer && rc == 0; l++) {
        pn_asr_enc_layer *L = &w->layer[l];
        pn_asr_weight *m[] = { &L->wq, &L->wk, &L->wv, &L->wo, &L->w1, &L->w2 };
        pn_asr_buf *v[] = { &L->ln1_g, &L->ln1_b, &L->ln2_g, &L->ln2_b, &L->bq, &L->bk, &L->bv, &L->bo, &L->b1, &L->b2 };
        for (size_t i = 0; i < sizeof m / sizeof m[0] && rc == 0; i++)
            rc = bind_matrix(c, m[i], err, err_cap);
        for (size_t i = 0; i < sizeof v / sizeof v[0] && rc == 0; i++)
            rc = copy_vec(c, v[i]);
    }
    pn_asr_buf *v[] = { &w->ln_post_g, &w->ln_post_b, &w->proj1_b, &w->proj2_b };
    for (size_t i = 0; i < sizeof v / sizeof v[0] && rc == 0; i++)
        rc = copy_vec(c, v[i]);
    if (rc == 0)
        rc = bind_matrix(c, &w->proj1, err, err_cap) || bind_matrix(c, &w->proj2, err, err_cap);
    if (rc != 0) {
        if (!err[0])
            snprintf(err, err_cap, "out of memory binding the encoder");
        unbind_all(c);
    }
    return rc ? -1 : 0;
}

pn_asr_ops *pn_asr_ops_metal_new(const void *map, size_t map_size, char *err, size_t err_cap)
{
    const char *off = getenv("PN_METAL_DISABLE");
    if (off && strcmp(off, "1") == 0) {
        snprintf(err, err_cap, "disabled by PN_METAL_DISABLE=1");
        return NULL;
    }
    if (fm_init() != 0 || !fm_available()) {
        snprintf(err, err_cap, "no Metal device");
        return NULL;
    }
    if (!fm_shaders_available()) {
        snprintf(err, err_cap, "the Metal shaders did not build");
        return NULL;
    }
    fm_set_auto_batch(true);
    asr_metal *c = calloc(1, sizeof(*c));
    pn_asr_ops *o = calloc(1, sizeof(*o));
    if (c && o && map && map_size)
        c->region = fm_region_open((void *)map, map_size, 0);
    if (!c || !o || !c->region) {
        snprintf(err, err_cap, "the model's mapping cannot be wrapped for the GPU");
        if (c && c->region)
            fm_region_close(c->region);
        free(c);
        free(o);
        return NULL;
    }
    c->map = map;
    c->map_size = map_size;
    *o = (pn_asr_ops){ "metal", c, mt_alloc, mt_release, mt_upload, mt_download, mt_upload_weight, mt_gemm_bias,
                       mt_layer_norm_bias, mt_gelu_erf, mt_add, mt_stem, mt_attn_window_bidir, mt_sinusoid_pe_add, 0 };
    return o;
}

void pn_asr_ops_metal_free(pn_asr_ops *ops)
{
    if (!ops)
        return;
    asr_metal *c = ops->ctx;
    if (c) {
        unbind_all(c);
        fm_buffer_free(c->conv_out);
        fm_buffer_free(c->col);
        fm_buffer_free(c->y1);
        fm_buffer_free(c->y2);
        fm_buffer_free(c->y3);
        fm_buffer_free(c->pe);
        fm_region_close(c->region);
        free(c->vecs);
        free(c->bound);
        free(c);
    }
    free(ops);
}

static void model_ops_free(pn_qwen3_asr_model *m)
{
    pn_asr_ops_metal_free((pn_asr_ops *)m->ops);
    m->ops = NULL;
    m->ops_free = NULL;
}

int pn_qwen3_asr_metal_attach(void *model, pn_qwen3_asr_model *m, char *err, size_t err_cap)
{
    pn_model *pm = model;
    if (!pm || !m || m->ops || pm->config.arch != PN_ARCH_QWEN3 || !pm->weights) {
        snprintf(err, err_cap, "not a Qwen3-ASR model on the CPU path");
        return -1;
    }
    pn_gguf_file *g = ((pn_llama_qweights *)pm->weights)->gguf;
    if (!g || !g->mmap_base) {
        snprintf(err, err_cap, "the model file is not mapped");
        return -1;
    }
    err[0] = '\0';
    pn_asr_ops *ops = pn_asr_ops_metal_new(g->mmap_base, g->mmap_size, err, err_cap);
    if (!ops)
        return -1;
    if (pn_asr_ops_metal_bind(ops, &m->enc, &m->hp, err, err_cap) != 0) {
        pn_asr_ops_metal_free(ops);
        return -1;
    }
    m->ops = ops;
    m->ops_free = model_ops_free;
    return 0;
}

const char *pn_qwen3_asr_backend(const void *model)
{
    const pn_model *pm = model;
    const pn_qwen3_asr_model *m = pm ? pm->asr : NULL;
    if (!m || !m->ops || strcmp(m->ops->name, "metal") != 0)
        return NULL;
    return pn_llama_model_metal_loaded(pm) ? "metal" : "metal-encoder";
}

#else /* !USE_METAL */

pn_asr_ops *pn_asr_ops_metal_new(const void *map, size_t map_size, char *err, size_t err_cap)
{
    (void)map;
    (void)map_size;
    snprintf(err, err_cap, "this build has no Metal (USE_METAL=1)");
    return NULL;
}

void pn_asr_ops_metal_free(pn_asr_ops *ops)
{
    (void)ops;
}

int pn_asr_ops_metal_bind(pn_asr_ops *ops, pn_asr_encoder_weights *w, const pn_asr_hparams *hp, char *err,
                          size_t err_cap)
{
    (void)ops;
    (void)w;
    (void)hp;
    snprintf(err, err_cap, "this build has no Metal (USE_METAL=1)");
    return -1;
}

int pn_qwen3_asr_metal_attach(void *model, struct pn_qwen3_asr_model *m, char *err, size_t err_cap)
{
    (void)model;
    (void)m;
    snprintf(err, err_cap, "this build has no Metal (USE_METAL=1)");
    return -1;
}

const char *pn_qwen3_asr_backend(const void *model)
{
    (void)model;
    return NULL;
}

#endif /* USE_METAL */
