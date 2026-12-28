/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_ops_cpu.c
 * @brief  The C reference backend of the RIFE op table (rife.h): plain loops, one thread.
 *
 * Built with -fno-fast-math -ffp-contract=off (RIFE_CFLAGS): every product is rounded before its
 * add, so GPU kernels can be checked against these loops bit for bit. Sums run in a fixed order:
 * conv taps by (ci, ky, kx) ascending; ConvTranspose = GEMM over ci, then col2im over ky, kx.
 *
 * @status None
 * @issues None
 * @todo   None
 */

#include "rife.h"
#include "rife_ops_cpu_internal.h"
#include "cuda_kernels/rife_math.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static float leaky(float v) { return v < 0.0f ? v * PN_RIFE_LEAKY_SLOPE : v; }

static float *cpu_alloc(void *be, size_t n)
{
    (void)be;
    return n ? calloc(n, sizeof(float)) : NULL;
}

static void cpu_free(void *be, float *p)
{
    (void)be;
    free(p);
}

static int cpu_move(void *be, float *dst, const float *src, size_t n)
{
    (void)be;
    if (!dst || !src)
        return -1;
    memmove(dst, src, n * sizeof(float));
    return 0;
}

static int cpu_fill(void *be, float *dst, float v, size_t n)
{
    (void)be;
    if (!dst)
        return -1;
    for (size_t i = 0; i < n; i++)
        dst[i] = v;
    return 0;
}

void pn_rife_cpu_im2col3x3_rows(float *col, const float *x, int c_in, int h, int w, int stride, int oh, int ow,
                                int k0, int k1)
{
    (void)c_in;
    size_t p = (size_t)oh * ow;
    for (int k = k0; k < k1; k++) {
        int ci = k / 9, ky = k % 9 / 3, kx = k % 3;
        float *row = col + (size_t)k * p;
        const float *src = x + (size_t)ci * h * w;
        /* ix = ox * stride - 1 + kx is inside [0, w) for ox in [lo, hi) */
        int lo = kx == 0 ? 1 : 0, hi = w - kx < 0 ? 0 : (w - kx) / stride + 1;
        hi = hi > ow ? ow : (hi < lo ? lo : hi);
        for (int oy = 0; oy < oh; oy++) {
            int iy = oy * stride - 1 + ky;
            float *r = row + (size_t)oy * ow;
            if (iy < 0 || iy >= h) {
                memset(r, 0, (size_t)ow * sizeof(float));
                continue;
            }
            const float *s = src + (size_t)iy * w;
            for (int ox = 0; ox < lo; ox++)
                r[ox] = 0.0f;
            if (stride == 1)
                memcpy(r + lo, s + lo - 1 + kx, (size_t)(hi - lo) * sizeof(float));
            else
                for (int ox = lo; ox < hi; ox++) {
                    int ix = ox * stride - 1 + kx;
                    r[ox] = s[ix];
                }
            for (int ox = hi; ox < ow; ox++)
                r[ox] = 0.0f;
        }
    }
}

void pn_rife_cpu_im2col3x3(float *col, const float *x, int c_in, int h, int w, int stride, int oh, int ow)
{
    pn_rife_cpu_im2col3x3_rows(col, x, c_in, h, w, stride, oh, ow, 0, c_in * 9);
}

void pn_rife_cpu_bias_act_rows(float *y, const float *bias, size_t np, int act, int co0, int co1)
{
    for (int co = co0; co < co1; co++) {
        float b = bias ? bias[co] : 0.0f;
        float *yr = y + (size_t)co * np;
        for (size_t j = 0; j < np; j++) {
            float v = yr[j] + b;
            yr[j] = act ? leaky(v) : v;
        }
    }
}

void pn_rife_cpu_bias_act(float *y, const float *bias, int c_out, size_t np, int act)
{
    pn_rife_cpu_bias_act_rows(y, bias, np, act, 0, c_out);
}

void pn_rife_cpu_col2im4x4s2_rows(float *y, const float *cols, const float *bias, int h, int w, int r0, int r1)
{
    size_t np = (size_t)h * w;
    int oh = 2 * h, ow = 2 * w;
    for (int r = r0; r < r1; r++) {
        int co = r / oh, oy = r % oh;
        for (int ox = 0; ox < ow; ox++) {
            float acc = 0.0f;
            for (int ky = (oy + 1) & 1; ky < 4; ky += 2) {
                int iy = (oy + 1 - ky) / 2;
                if (iy < 0 || iy >= h)
                    continue;
                for (int kx = (ox + 1) & 1; kx < 4; kx += 2) {
                    int ix = (ox + 1 - kx) / 2;
                    if (ix < 0 || ix >= w)
                        continue;
                    acc = acc + cols[((size_t)co * 16 + ky * 4 + kx) * np + (size_t)iy * w + ix];
                }
            }
            y[((size_t)co * oh + oy) * ow + ox] = acc + (bias ? bias[co] : 0.0f);
        }
    }
}

void pn_rife_cpu_col2im4x4s2(float *y, const float *cols, const float *bias, int c_out, int h, int w)
{
    pn_rife_cpu_col2im4x4s2_rows(y, cols, bias, h, w, 0, c_out * 2 * h);
}


int pn_rife_cpu_conv_check(const pn_rife_conv *p, const float *y, const float *x, const float *wt)
{
    return p && y && x && wt && p->c_in > 0 && p->c_out > 0 && p->h > 0 && p->w > 0 &&
           (p->stride == 1 || p->stride == 2) ? 0 : -1;
}

int pn_rife_cpu_convt_check(const pn_rife_convt *p, const float *y, const float *x, const float *wt)
{
    return p && y && x && wt && p->c_in > 0 && p->c_out > 0 && p->h > 0 && p->w > 0 ? 0 : -1;
}

/* y[m][p] = sum_k a[m][k] * b[k][p], k ascending; a row-major [m][k] with row stride lda. */
static void gemm_rows(float *y, const float *a, size_t lda, const float *b, int m, int k, size_t p)
{
    for (int i = 0; i < m; i++) {
        float *yr = y + (size_t)i * p;
        memset(yr, 0, p * sizeof(float));
        for (int kk = 0; kk < k; kk++) {
            float av = a[(size_t)i * lda + kk];
            const float *br = b + (size_t)kk * p;
            for (size_t j = 0; j < p; j++) {
                float pr = av * br[j];
                yr[j] = yr[j] + pr;
            }
        }
    }
}

static int cpu_conv3x3(void *be, const pn_rife_conv *p, float *y, const float *x, const float *wt,
                       const float *bias)
{
    (void)be;
    if (pn_rife_cpu_conv_check(p, y, x, wt))
        return -1;
    int oh = (p->h + p->stride - 1) / p->stride, ow = (p->w + p->stride - 1) / p->stride;
    size_t np = (size_t)oh * ow;
    int k = p->c_in * 9;
    float *col = malloc((size_t)k * np * sizeof(float));
    if (!col)
        return -1;
    pn_rife_cpu_im2col3x3(col, x, p->c_in, p->h, p->w, p->stride, oh, ow);
    gemm_rows(y, wt, (size_t)k, col, p->c_out, k, np);
    free(col);
    pn_rife_cpu_bias_act(y, bias, p->c_out, np, p->leaky);
    return 0;
}

/*
 * cols[co * 16 + ky * 4 + kx][iy * w + ix] = sum_ci wt[ci][co][ky][kx] * x[ci][iy][ix] (ci ascending);
 * then col2im. The weight is read transposed: row (co, ky, kx) has stride c_out * 16 in ci.
 */
static int cpu_convt4x4s2(void *be, const pn_rife_convt *p, float *y, const float *x, const float *wt,
                          const float *bias)
{
    (void)be;
    if (pn_rife_cpu_convt_check(p, y, x, wt))
        return -1;
    int h = p->h, w = p->w, m = p->c_out * 16;
    size_t np = (size_t)h * w;
    float *cols = calloc((size_t)m * np, sizeof(float));
    if (!cols)
        return -1;
    for (int r = 0; r < m; r++) {
        float *cr = cols + (size_t)r * np;
        for (int ci = 0; ci < p->c_in; ci++) {
            float av = wt[(size_t)ci * m + r];
            const float *xr = x + (size_t)ci * np;
            for (size_t j = 0; j < np; j++) {
                float pr = av * xr[j];
                cr[j] = cr[j] + pr;
            }
        }
    }
    pn_rife_cpu_col2im4x4s2(y, cols, bias, p->c_out, h, w);
    free(cols);
    return 0;
}

static int cpu_resconv(void *be, float *y, const float *conv, const float *x, const float *beta, int c, int hw)
{
    (void)be;
    if (!y || !conv || !x || !beta || c <= 0 || hw <= 0)
        return -1;
    for (int ch = 0; ch < c; ch++)
        for (int i = 0; i < hw; i++) {
            size_t at = (size_t)ch * hw + i;
            float pr = conv[at] * beta[ch];
            y[at] = leaky(pr + x[at]);
        }
    return 0;
}

static int cpu_pixel_shuffle2(void *be, float *y, const float *x, int c, int h, int w)
{
    (void)be;
    if (!y || !x || y == x || c <= 0 || h <= 0 || w <= 0)
        return -1;
    for (int k = 0; k < c; k++)
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 2; b++) {
                const float *src = x + (size_t)(4 * k + 2 * a + b) * h * w;
                for (int i = 0; i < h; i++)
                    for (int j = 0; j < w; j++)
                        y[((size_t)k * 2 * h + 2 * i + a) * 2 * w + 2 * j + b] = src[(size_t)i * w + j];
            }
    return 0;
}

/* align_corners=False source index and lambdas (torch's area_pixel_compute_source_index). */
static void src_index(int o, int n_in, float scale, int *i0, int *i1, float *l0, float *l1)
{
    float s = ((float)o + 0.5f) * scale - 0.5f;
    if (s < 0.0f)
        s = 0.0f;
    int i = (int)s;
    if (i > n_in - 1)
        i = n_in - 1;
    *i0 = i;
    *i1 = i < n_in - 1 ? i + 1 : i;
    *l1 = s - (float)i;
    *l0 = 1.0f - *l1;
}

void pn_rife_cpu_src_index(int o, int n_in, float scale, int *i0, int *i1, float *l0, float *l1)
{
    src_index(o, n_in, scale, i0, i1, l0, l1);
}

void pn_rife_cpu_resize_table(int *xi, float *xl, int w_in, int w_out)
{
    float sx = (float)w_in / (float)w_out;
    for (int ox = 0; ox < w_out; ox++)
        src_index(ox, w_in, sx, &xi[2 * ox], &xi[2 * ox + 1], &xl[2 * ox], &xl[2 * ox + 1]);
}

void pn_rife_cpu_resize_rows(float *y, const float *x, int h_in, int w_in, int h_out, int w_out, float mul,
                             const int *xi, const float *xl, int r0, int r1)
{
    float sy = (float)h_in / (float)h_out;
    for (int r = r0; r < r1; r++) {
        int ch = r / h_out, oy = r % h_out, y0, y1;
        float h0, h1;
        src_index(oy, h_in, sy, &y0, &y1, &h0, &h1);
        const float *src = x + (size_t)ch * h_in * w_in;
        const float *row0 = src + (size_t)y0 * w_in, *row1 = src + (size_t)y1 * w_in;
        float *dst = y + ((size_t)ch * h_out + oy) * w_out;
        for (int ox = 0; ox < w_out; ox++) {
            int x0 = xi[2 * ox], x1 = xi[2 * ox + 1];
            float w0 = xl[2 * ox], w1 = xl[2 * ox + 1];
            float top = w0 * row0[x0] + w1 * row0[x1];
            float bot = w0 * row1[x0] + w1 * row1[x1];
            float v = h0 * top + h1 * bot;
            dst[ox] = v * mul;
        }
    }
}

int pn_rife_cpu_resize_check(const float *y, const float *x, int c, int h_in, int w_in, int h_out, int w_out)
{
    return y && x && y != x && c > 0 && h_in > 0 && w_in > 0 && h_out > 0 && w_out > 0 ? 0 : -1;
}

static int cpu_resize(void *be, float *y, const float *x, int c, int h_in, int w_in, int h_out, int w_out,
                      float mul)
{
    (void)be;
    if (pn_rife_cpu_resize_check(y, x, c, h_in, w_in, h_out, w_out))
        return -1;
    int *xi = malloc((size_t)w_out * 2 * sizeof(int));
    float *xl = malloc((size_t)w_out * 2 * sizeof(float));
    if (xi && xl) {
        pn_rife_cpu_resize_table(xi, xl, w_in, w_out);
        pn_rife_cpu_resize_rows(y, x, h_in, w_in, h_out, w_out, mul, xi, xl, 0, c * h_out);
    }
    int rc = xi && xl ? 0 : -1;
    free(xi), free(xl);
    return rc;
}

void pn_rife_cpu_warp_rows(float *y, const float *x, const float *flow, int c, int h, int w, int i0, int i1)
{
    const float *fx = flow, *fy = flow + (size_t)h * w;
    for (int i = i0; i < i1; i++)
        for (int j = 0; j < w; j++) {
            size_t at = (size_t)i * w + j;
            float sx = (float)j + fx[at], sy = (float)i + fy[at];
            sx = sx < 0.0f ? 0.0f : (sx > (float)(w - 1) ? (float)(w - 1) : sx);
            sy = sy < 0.0f ? 0.0f : (sy > (float)(h - 1) ? (float)(h - 1) : sy);
            int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
            int x1 = x0 + 1 < w ? x0 + 1 : x0, y1 = y0 + 1 < h ? y0 + 1 : y0;
            float ax = sx - (float)x0, ay = sy - (float)y0;
            float nw = (1.0f - ax) * (1.0f - ay), ne = ax * (1.0f - ay);
            float sw = (1.0f - ax) * ay, se = ax * ay;
            for (int ch = 0; ch < c; ch++) {
                const float *s = x + (size_t)ch * h * w;
                float v = nw * s[(size_t)y0 * w + x0];
                v = v + ne * s[(size_t)y0 * w + x1];
                v = v + sw * s[(size_t)y1 * w + x0];
                v = v + se * s[(size_t)y1 * w + x1];
                y[(size_t)ch * h * w + at] = v;
            }
        }
}

int pn_rife_cpu_warp_check(const float *y, const float *x, const float *flow, int c, int h, int w)
{
    return y && x && flow && y != x && c > 0 && h > 0 && w > 0 ? 0 : -1;
}

static int cpu_warp(void *be, float *y, const float *x, const float *flow, int c, int h, int w)
{
    (void)be;
    if (pn_rife_cpu_warp_check(y, x, flow, c, h, w))
        return -1;
    pn_rife_cpu_warp_rows(y, x, flow, c, h, w, 0, h);
    return 0;
}


static int cpu_blend(void *be, float *out, const float *a, const float *b, const float *mask, int c, int hw)
{
    (void)be;
    if (!out || !a || !b || !mask || c <= 0 || hw <= 0)
        return -1;
    for (int i = 0; i < hw; i++) {
        float s = fc_rife_sigmoid(mask[i]);   /* 1 / (1 + exp(-m)) in double, as the GPU kernels */
        float r = 1.0f - s;
        for (int ch = 0; ch < c; ch++) {
            size_t at = (size_t)ch * hw + i;
            float pa = a[at] * s, pb = b[at] * r;
            out[at] = pa + pb;
        }
    }
    return 0;
}

static int cpu_axpy(void *be, float *x, const float *y, float k, size_t n)
{
    (void)be;
    if (!x || !y)
        return -1;
    for (size_t i = 0; i < n; i++) {
        float pr = y[i] * k;
        x[i] = x[i] + pr;
    }
    return 0;
}

static int cpu_pad(void *be, float *y, const float *x, int c, int h, int w, int hp, int wp)
{
    (void)be;
    if (!y || !x || y == x || c <= 0 || h <= 0 || w <= 0 || hp < h || wp < w)
        return -1;
    memset(y, 0, (size_t)c * hp * wp * sizeof(float));
    for (int ch = 0; ch < c; ch++)
        for (int i = 0; i < h; i++)
            memcpy(y + ((size_t)ch * hp + i) * wp, x + ((size_t)ch * h + i) * w, (size_t)w * sizeof(float));
    return 0;
}

static int cpu_crop(void *be, float *y, const float *x, int c, int h, int w, int hp, int wp)
{
    (void)be;
    if (!y || !x || y == x || c <= 0 || h <= 0 || w <= 0 || hp < h || wp < w)
        return -1;
    for (int ch = 0; ch < c; ch++)
        for (int i = 0; i < h; i++)
            memcpy(y + ((size_t)ch * h + i) * w, x + ((size_t)ch * hp + i) * wp, (size_t)w * sizeof(float));
    return 0;
}

static const pn_rife_ops k_cpu = {
    .name = "cpu",
    .backend = NULL,
    .alloc = cpu_alloc,
    .free_buf = cpu_free,
    .upload = cpu_move,
    .download = cpu_move,
    .copy = cpu_move,
    .fill = cpu_fill,
    .conv3x3 = cpu_conv3x3,
    .convt4x4s2 = cpu_convt4x4s2,
    .resconv = cpu_resconv,
    .pixel_shuffle2 = cpu_pixel_shuffle2,
    .resize = cpu_resize,
    .warp = cpu_warp,
    .blend = cpu_blend,
    .axpy = cpu_axpy,
    .pad = cpu_pad,
    .crop = cpu_crop,
};

const pn_rife_ops *pn_rife_ops_cpu(void) { return &k_cpu; }
