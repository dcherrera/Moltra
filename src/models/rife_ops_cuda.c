/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_ops_cuda.c
 * @brief  The RIFE op table on one CUDA die (see rife_ops_cuda.h).
 *
 * Every allocation is one fc_buffer, recorded with its device address; an op maps each pointer
 * argument back to (allocation, offset) and launches on an offset view of it. Scratch for the
 * GEMMs (im2col columns, ConvTranspose columns) grows and is kept. ConvTranspose weights are
 * read once to the host, transposed to [C_out * 16][C_in] and kept on the die, keyed by the
 * weight's address. axpy is fc_add (k = 1 only, all the forward uses: y * 1 is y, so the sum
 * has the reference's bits). pad / crop are a fill and per-channel pitched copies.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "rife_ops_cuda.h"

#ifdef USE_CUDA

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cuda/fc_cuda.h"

enum { MAX_VIEWS = 6 };

typedef struct {
    fc_buffer *buf;
    uint64_t addr;
    size_t bytes;
} rc_alloc;

typedef struct {
    const float *w;   /* the torch-layout weight's device address */
    fc_buffer *t;     /* [C_out * 16][C_in] */
} rc_wt;

typedef struct {
    pn_rife_ops ops;
    fc_cuda_ctx *fc;
    rc_alloc *a;
    int n_a, cap_a;
    rc_wt *wt;
    int n_wt, cap_wt;
    fc_buffer *col, *cols;
    size_t col_n, cols_n;
    fc_buffer *rgb8;               /* RGB8 staging for from_rgb8 / to_rgb8 */
    size_t rgb8_n;
    fc_buffer *views[MAX_VIEWS];   /* the current op's views */
    int n_views;
} rife_cuda;

/* ---- pointers <-> buffers ---- */

static int find(const rife_cuda *c, const float *p)
{
    uint64_t at = (uint64_t)(uintptr_t)p;
    for (int i = 0; i < c->n_a; i++)
        if (at >= c->a[i].addr && at < c->a[i].addr + c->a[i].bytes)
            return i;
    return -1;
}

/* Do n floats from p lie inside one of this table's allocations? */
static int fits(const rife_cuda *c, const float *p, size_t n)
{
    int i = p ? find(c, p) : -1;
    return i >= 0 && (uint64_t)(uintptr_t)p - c->a[i].addr + n * sizeof(float) <= c->a[i].bytes;
}

/* A view starting at p (released by done()); NULL when p is not this table's memory. */
static fc_buffer *V(rife_cuda *c, const float *p)
{
    int i = p ? find(c, p) : -1;
    if (i < 0 || c->n_views == MAX_VIEWS)
        return NULL;
    fc_buffer *v = fc_buffer_offset_view(c->a[i].buf, (uint64_t)(uintptr_t)p - c->a[i].addr);
    if (v)
        c->views[c->n_views++] = v;
    return v;
}

static int done(rife_cuda *c, int rc)
{
    for (int i = 0; i < c->n_views; i++)
        fc_buffer_free_view(c->views[i]);
    c->n_views = 0;
    return rc ? -1 : 0;
}

/* Scratch of at least n floats in *buf (grown, contents not kept). */
static fc_buffer *scratch(rife_cuda *c, fc_buffer **buf, size_t *have, size_t n)
{
    if (*have >= n)
        return *buf;
    fc_buffer_free(*buf);
    *buf = fc_buffer_alloc_ctx(c->fc, n * sizeof(float));
    *have = *buf ? n : 0;
    return *buf;
}

/* ---- memory ---- */

static float *cu_alloc(void *be, size_t n)
{
    rife_cuda *c = be;
    if (!n || n > 0x7FFFFFFFu)
        return NULL;
    if (c->n_a == c->cap_a) {
        int cap = c->cap_a ? 2 * c->cap_a : 64;
        rc_alloc *a = realloc(c->a, (size_t)cap * sizeof(*a));
        if (!a)
            return NULL;
        c->a = a, c->cap_a = cap;
    }
    fc_buffer *b = fc_buffer_alloc_ctx(c->fc, n * sizeof(float));
    if (!b)
        return NULL;
    if (fc_fill_f32_ctx(c->fc, b, 0.0f, (int)n)) {
        fc_buffer_free(b);
        return NULL;
    }
    c->a[c->n_a++] = (rc_alloc){b, fc_buffer_device_address(b), n * sizeof(float)};
    return (float *)(uintptr_t)c->a[c->n_a - 1].addr;
}

static void cu_free(void *be, float *p)
{
    rife_cuda *c = be;
    int i = p ? find(c, p) : -1;
    if (i < 0)
        return;
    fc_buffer_free(c->a[i].buf);
    c->a[i] = c->a[--c->n_a];
}

static int cu_upload(void *be, float *dst, const float *src, size_t n)
{
    rife_cuda *c = be;
    fc_buffer *d = fits(c, dst, n) ? V(c, dst) : NULL;
    if (!d || !src)
        return done(c, -1);
    fc_buffer_from_cpu_n(d, src, n * sizeof(float));
    return done(c, 0);
}

static int cu_download(void *be, float *dst, const float *src, size_t n)
{
    rife_cuda *c = be;
    fc_buffer *s = fits(c, src, n) ? V(c, src) : NULL;
    if (!s || !dst)
        return done(c, -1);
    fc_sync_ctx(c->fc);
    fc_buffer_to_cpu_at(s, dst, 0, n * sizeof(float));
    return done(c, 0);
}

static int cu_copy(void *be, float *dst, const float *src, size_t n)
{
    rife_cuda *c = be;
    fc_buffer *d = fits(c, dst, n) ? V(c, dst) : NULL, *s = fits(c, src, n) ? V(c, src) : NULL;
    if (!d || !s)
        return done(c, -1);
    fc_buffer_copy_d2d_ctx(c->fc, d, 0, s, 0, n * sizeof(float));
    return done(c, 0);
}

static int cu_fill(void *be, float *dst, float v, size_t n)
{
    rife_cuda *c = be;
    fc_buffer *d = fits(c, dst, n) ? V(c, dst) : NULL;
    return done(c, !d || n > 0x7FFFFFFFu || fc_fill_f32_ctx(c->fc, d, v, (int)n));
}

/* ---- convs ---- */

static int cu_conv3x3(void *be, const pn_rife_conv *p, float *y, const float *x, const float *wt,
                      const float *bias)
{
    rife_cuda *c = be;
    if (!p || (p->stride != 1 && p->stride != 2) || p->c_in <= 0 || p->c_out <= 0 || p->h <= 0 || p->w <= 0)
        return -1;
    int oh = (p->h + p->stride - 1) / p->stride, ow = (p->w + p->stride - 1) / p->stride;
    int np = oh * ow, k = p->c_in * 9;
    fc_buffer *col = scratch(c, &c->col, &c->col_n, (size_t)np * k);
    fc_buffer *by = V(c, y), *bx = V(c, x), *bw = V(c, wt), *bb = bias ? V(c, bias) : NULL;
    if (!col || !by || !bx || !bw || (bias && !bb))
        return done(c, -1);
    fc_im2col_ex_shape sh = {{1, p->c_in, p->h, p->w, p->c_in * p->h * p->w, p->h * p->w, p->w, 1, 0},
                             p->stride, 1, 1, 1, 1, 0, 0};
    /* y [c_out][np] = W [c_out][k] x col [np][k]^T */
    return done(c, fc_im2col_3x3_ctx(c->fc, bx, col, &sh) ||
                       fc_sgemm_nt_ctx(c->fc, bw, col, by, p->c_out, np, k) ||
                       fc_bias_leaky_chw_ctx(c->fc, by, bb, p->c_out, np, p->leaky));
}

/* The [C_out * 16][C_in] copy of a ConvTranspose weight [C_in][C_out * 16], made once. */
static fc_buffer *convt_weight(rife_cuda *c, const float *wt, int c_in, int m)
{
    for (int i = 0; i < c->n_wt; i++)
        if (c->wt[i].w == wt)
            return c->wt[i].t;
    if (c->n_wt == c->cap_wt) {
        int cap = c->cap_wt ? 2 * c->cap_wt : 8;
        rc_wt *a = realloc(c->wt, (size_t)cap * sizeof(*a));
        if (!a)
            return NULL;
        c->wt = a, c->cap_wt = cap;
    }
    size_t n = (size_t)c_in * m;
    float *h = malloc(n * sizeof(float)), *t = malloc(n * sizeof(float));
    fc_buffer *d = fc_buffer_alloc_ctx(c->fc, n * sizeof(float));
    int ok = h && t && d && cu_download(c, h, wt, n) == 0;
    if (ok) {
        for (int r = 0; r < m; r++)
            for (int ci = 0; ci < c_in; ci++)
                t[(size_t)r * c_in + ci] = h[(size_t)ci * m + r];
        fc_buffer_from_cpu_n(d, t, n * sizeof(float));
        c->wt[c->n_wt++] = (rc_wt){wt, d};
    } else {
        fc_buffer_free(d);
        d = NULL;
    }
    free(h), free(t);
    return d;
}

static int cu_convt4x4s2(void *be, const pn_rife_convt *p, float *y, const float *x, const float *wt,
                         const float *bias)
{
    rife_cuda *c = be;
    if (!p || p->c_in <= 0 || p->c_out <= 0 || p->h <= 0 || p->w <= 0)
        return -1;
    int m = p->c_out * 16, np = p->h * p->w;
    fc_buffer *wtt = convt_weight(c, wt, p->c_in, m);
    fc_buffer *cols = scratch(c, &c->cols, &c->cols_n, (size_t)m * np);
    fc_buffer *by = V(c, y), *bx = V(c, x), *bb = bias ? V(c, bias) : NULL;
    if (!wtt || !cols || !by || !bx || (bias && !bb))
        return done(c, -1);
    /* cols [m][np] = Wt [m][c_in] x x [c_in][np] */
    fc_sgemm_ctx(c->fc, wtt, bx, cols, m, np, p->c_in, 1.0f, 0.0f);
    return done(c, fc_col2im_4x4s2_ctx(c->fc, cols, bb, by, p->c_out, p->h, p->w));
}

/* ---- element ops ---- */

static int cu_resconv(void *be, float *y, const float *conv, const float *x, const float *beta, int ch,
                      int hw)
{
    rife_cuda *c = be;
    fc_buffer *by = V(c, y), *bc = V(c, conv), *bx = V(c, x), *bb = V(c, beta);
    return done(c, !by || !bc || !bx || !bb || fc_resconv_leaky_ctx(c->fc, bc, bx, bb, by, ch, hw));
}

static int cu_shuffle(void *be, float *y, const float *x, int ch, int h, int w)
{
    rife_cuda *c = be;
    fc_buffer *by = V(c, y), *bx = V(c, x);
    return done(c, !by || !bx || fc_pixel_shuffle2_ctx(c->fc, bx, by, ch, h, w));
}

static int cu_resize(void *be, float *y, const float *x, int ch, int h_in, int w_in, int h_out, int w_out,
                     float mul)
{
    rife_cuda *c = be;
    fc_buffer *by = V(c, y), *bx = V(c, x);
    return done(c, !by || !bx || fc_resize_bilinear_ctx(c->fc, bx, by, ch, h_in, w_in, h_out, w_out, mul));
}

static int cu_warp(void *be, float *y, const float *x, const float *flow, int ch, int h, int w)
{
    rife_cuda *c = be;
    fc_buffer *by = V(c, y), *bx = V(c, x), *bf = V(c, flow);
    return done(c, !by || !bx || !bf || fc_warp_bilinear_border_ctx(c->fc, bx, bf, by, ch, h, w));
}

static int cu_blend(void *be, float *out, const float *a, const float *b, const float *mask, int ch, int hw)
{
    rife_cuda *c = be;
    fc_buffer *bo = V(c, out), *ba = V(c, a), *bb = V(c, b), *bm = V(c, mask);
    return done(c, !bo || !ba || !bb || !bm || fc_sigmoid_blend_ctx(c->fc, ba, bb, bm, bo, ch, hw));
}

static int cu_axpy(void *be, float *x, const float *y, float k, size_t n)
{
    rife_cuda *c = be;
    fc_buffer *bx = fits(c, x, n) ? V(c, x) : NULL, *by = fits(c, y, n) ? V(c, y) : NULL;
    if (!bx || !by || k != 1.0f || n > 0x7FFFFFFFu)
        return done(c, -1);
    fc_add_ctx(c->fc, bx, by, bx, (int)n);
    return done(c, 0);
}

/* Per channel: copy an h x w block between planes of row lengths ws (source) and wd (destination). */
static int planes(rife_cuda *c, fc_buffer *d, fc_buffer *s, int ch, int h, int w, int hd, int wd, int hs,
                  int ws)
{
    for (int k = 0; k < ch; k++)
        if (fc_buffer_copy_2d_async(d, (size_t)k * hd * wd * sizeof(float), (size_t)wd * sizeof(float), s,
                                    (size_t)k * hs * ws * sizeof(float), (size_t)ws * sizeof(float),
                                    (size_t)w * sizeof(float), (size_t)h, c->fc))
            return -1;
    return 0;
}

static int cu_pad(void *be, float *y, const float *x, int ch, int h, int w, int hp, int wp)
{
    rife_cuda *c = be;
    fc_buffer *by = V(c, y), *bx = V(c, x);
    if (!by || !bx || ch <= 0 || h <= 0 || w <= 0 || hp < h || wp < w || (size_t)ch * hp * wp > 0x7FFFFFFFu)
        return done(c, -1);
    return done(c, fc_fill_f32_ctx(c->fc, by, 0.0f, ch * hp * wp) || planes(c, by, bx, ch, h, w, hp, wp, h, w));
}

static int cu_crop(void *be, float *y, const float *x, int ch, int h, int w, int hp, int wp)
{
    rife_cuda *c = be;
    fc_buffer *by = V(c, y), *bx = V(c, x);
    if (!by || !bx || ch <= 0 || h <= 0 || w <= 0 || hp < h || wp < w)
        return done(c, -1);
    return done(c, planes(c, by, bx, ch, h, w, h, w, hp, wp));
}

/* ---- RGB8 frames ---- */

/* The RGB8 staging buffer, at least n bytes. */
static fc_buffer *bytes8(rife_cuda *c, size_t n)
{
    if (c->rgb8_n >= n)
        return c->rgb8;
    fc_buffer_free(c->rgb8);
    c->rgb8 = fc_buffer_alloc_ctx(c->fc, n);
    c->rgb8_n = c->rgb8 ? n : 0;
    return c->rgb8;
}

static int cu_from_rgb8(void *be, float *dst, const unsigned char *rgb, size_t hw)
{
    rife_cuda *c = be;
    fc_buffer *d = hw && hw <= 0x7FFFFFFFu / 3 && fits(c, dst, 3 * hw) ? V(c, dst) : NULL;
    fc_buffer *b = d ? bytes8(c, 3 * hw) : NULL;
    if (!b || !rgb)
        return done(c, -1);
    fc_sync_ctx(c->fc);   /* a conversion still reading the staging buffer */
    fc_buffer_from_cpu_n(b, rgb, 3 * hw);
    return done(c, fc_rgb8_to_chw_ctx(c->fc, b, d, (int)hw));
}

static int cu_to_rgb8(void *be, unsigned char *rgb, const float *src, size_t hw)
{
    rife_cuda *c = be;
    fc_buffer *s = hw && hw <= 0x7FFFFFFFu / 3 && fits(c, src, 3 * hw) ? V(c, src) : NULL;
    fc_buffer *b = s ? bytes8(c, 3 * hw) : NULL;
    if (!b || !rgb || fc_chw_to_rgb8_ctx(c->fc, s, b, (int)hw))
        return done(c, -1);
    fc_sync_ctx(c->fc);
    fc_buffer_to_cpu_at(b, rgb, 0, 3 * hw);
    return done(c, 0);
}

/* ---- the table ---- */

pn_rife_ops *pn_rife_ops_cuda_new(int die, char *err, size_t err_cap)
{
    fc_cuda_ctx *fc = fc_cuda_init_device(die);
    if (!fc || !fc_rife_available_ctx(fc) || !fc_encoder_available_ctx(fc)) {
        snprintf(err, err_cap, "die %d: %s", die,
                 !fc ? "no CUDA device" : "frame-interpolation or encoder kernels missing from the PTX");
        fc_cuda_ctx_free(fc);
        return NULL;
    }
    rife_cuda *c = calloc(1, sizeof(*c));
    if (!c) {
        snprintf(err, err_cap, "out of memory");
        fc_cuda_ctx_free(fc);
        return NULL;
    }
    c->fc = fc;
    c->ops = (pn_rife_ops){
        .name = "cuda",
        .backend = c,
        .alloc = cu_alloc,
        .free_buf = cu_free,
        .upload = cu_upload,
        .download = cu_download,
        .copy = cu_copy,
        .fill = cu_fill,
        .conv3x3 = cu_conv3x3,
        .convt4x4s2 = cu_convt4x4s2,
        .resconv = cu_resconv,
        .pixel_shuffle2 = cu_shuffle,
        .resize = cu_resize,
        .warp = cu_warp,
        .blend = cu_blend,
        .axpy = cu_axpy,
        .pad = cu_pad,
        .crop = cu_crop,
        .from_rgb8 = cu_from_rgb8,
        .to_rgb8 = cu_to_rgb8,
    };
    return &c->ops;
}

void pn_rife_ops_cuda_sync(pn_rife_ops *ops)
{
    if (ops)
        fc_sync_ctx(((rife_cuda *)ops->backend)->fc);
}

void pn_rife_ops_cuda_free(pn_rife_ops *ops)
{
    if (!ops)
        return;
    rife_cuda *c = ops->backend;
    fc_sync_ctx(c->fc);
    for (int i = 0; i < c->n_a; i++)
        fc_buffer_free(c->a[i].buf);
    for (int i = 0; i < c->n_wt; i++)
        fc_buffer_free(c->wt[i].t);
    fc_buffer_free(c->col);
    fc_buffer_free(c->cols);
    fc_buffer_free(c->rgb8);
    fc_cuda_ctx_free(c->fc);
    free(c->a), free(c->wt), free(c);
}

#endif /* USE_CUDA */
