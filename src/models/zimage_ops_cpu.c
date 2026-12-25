/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_ops_cpu.c
 * @brief  CPU backend of Z-Image's VAE ops: GroupNorm (+ SiLU), conv2d as row-chunked im2col and
 *         one GEMM per chunk (each output a full dot product over the kernel; the bytes do not depend on
 *         the chunk with Accelerate, other BLAS pick kernels by shape), nearest 2x upsample, transpose.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "zimage.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../diffusion/pn_dit_ops_cpu_internal.h"

#ifdef USE_BLAS
#ifdef __APPLE__
#include <vecLib/cblas_new.h>
#else
#include <cblas.h>
#endif
#endif

static size_t g_chunk_floats = (size_t)16 << 20;   /* im2col floats per chunk (64 MB) */

void zim_vae_cpu_set_chunk_floats(size_t n) { g_chunk_floats = n ? n : (size_t)16 << 20; }

static size_t len_of(const pn_dit_buf *b) { return b ? pn_dit_cpu_len(b) : 0; }

/* Two-pass statistics in double per group (mean, then the biased variance); y = (x - mean) /
 * sqrt(var + eps) in f32, then * gamma + beta, then x / (1 + exp(-x)) when silu. */
static int cpu_group_norm(void *be, pn_dit_buf *y, const pn_dit_buf *x, const pn_dit_buf *gamma,
                          const pn_dit_buf *beta, int c, size_t hw, int groups, float eps, int silu) {
    (void)be;
    if (!y || !x || !gamma || !beta || c < 1 || groups < 1 || c % groups || hw < 1 || len_of(x) < (size_t)c * hw ||
        len_of(y) < (size_t)c * hw || len_of(gamma) < (size_t)c || len_of(beta) < (size_t)c)
        return -1;
    const float *xv = pn_dit_cpu_cdata(x), *g = pn_dit_cpu_cdata(gamma), *b = pn_dit_cpu_cdata(beta);
    float *yv = pn_dit_cpu_data(y);
    const int cg = c / groups;
    const size_t n = (size_t)cg * hw;
    for (int gi = 0; gi < groups; gi++) {
        const float *xs = xv + (size_t)gi * n;
        double sum = 0, var = 0;
        for (size_t i = 0; i < n; i++)
            sum += xs[i];
        const double mean = sum / (double)n;
        for (size_t i = 0; i < n; i++)
            var += ((double)xs[i] - mean) * ((double)xs[i] - mean);
        const float mf = (float)mean, inv = (float)(1.0 / sqrt(var / (double)n + (double)eps));
        for (int ci = 0; ci < cg; ci++) {
            const int ch = gi * cg + ci;
            const float *xc = xs + (size_t)ci * hw;
            float *yc = yv + (size_t)ch * hw;
            for (size_t i = 0; i < hw; i++) {
                float t = (xc[i] - mf) * inv;
                t = t * g[ch] + b[ch];
                yc[i] = silu ? t / (1.0f + expf(-t)) : t;
            }
        }
    }
    return 0;
}

#ifndef USE_BLAS
typedef struct {
    const float *w, *col;
    float *y;
    int k, ncols, ldy;
} conv_job;

static void conv_rows(const conv_job *j, int o0, int o1) {
    for (int o = o0; o < o1; o++) {
        float *yr = j->y + (size_t)o * j->ldy;
        const float *wr = j->w + (size_t)o * j->k;
        for (int c = 0; c < j->ncols; c++)
            yr[c] = 0.0f;
        for (int kk = 0; kk < j->k; kk++) {
            const float wv = wr[kk];
            const float *cr = j->col + (size_t)kk * j->ncols;
            for (int c = 0; c < j->ncols; c++)
                yr[c] = yr[c] + wv * cr[c];
        }
    }
}
#endif

static int cpu_conv2d(void *be, pn_dit_buf *y, const pn_dit_buf *x, const pn_dit_weight *w, int c, int h, int wd,
                      int k, int s, int pt, int pl, int pb, int pr) {
    (void)be;
    if (!y || !x || !w || !w->data || c < 1 || h < 1 || wd < 1 || k < 1 || s < 1 || pt < 0 || pl < 0 || pb < 0 ||
        pr < 0 || w->in != c * k * k || len_of(x) < (size_t)c * h * wd)
        return -1;
    const int ho = (h + pt + pb - k) / s + 1, wo = (wd + pl + pr - k) / s + 1, K = w->in, out = w->out;
    if (ho < 1 || wo < 1 || len_of(y) < (size_t)out * ho * wo)
        return -1;
    const size_t hwo = (size_t)ho * wo;
    int rows_per = (int)(g_chunk_floats / ((size_t)K * wo));
    rows_per = rows_per < 1 ? 1 : rows_per > ho ? ho : rows_per;
    float *wf = malloc((size_t)out * K * sizeof(float)), *col = malloc((size_t)K * rows_per * wo * sizeof(float));
#ifndef USE_BLAS
    float *ych = malloc((size_t)out * rows_per * wo * sizeof(float));
#endif
    const float *xv = pn_dit_cpu_cdata(x);
    float *yv = pn_dit_cpu_data(y);
    int rc = wf && col ? 0 : -1;
#ifndef USE_BLAS
    rc = rc || !ych ? -1 : 0;
#endif
    if (rc == 0)
        pn_dit_cpu_weight_rows(w, 0, out, wf);
    for (int oy0 = 0; rc == 0 && oy0 < ho; oy0 += rows_per) {
        const int nr = ho - oy0 < rows_per ? ho - oy0 : rows_per, ncols = nr * wo;
        for (int ci = 0; ci < c; ci++)
            for (int ky = 0; ky < k; ky++)
                for (int kx = 0; kx < k; kx++) {
                    float *cr = col + ((size_t)(ci * k + ky) * k + kx) * ncols;
                    for (int r = 0; r < nr; r++) {
                        const int iy = (oy0 + r) * s + ky - pt;
                        for (int ox = 0; ox < wo; ox++) {
                            const int ix = ox * s + kx - pl;
                            cr[r * wo + ox] = iy >= 0 && iy < h && ix >= 0 && ix < wd
                                                  ? xv[((size_t)ci * h + iy) * wd + ix]
                                                  : 0.0f;
                        }
                    }
                }
#ifdef USE_BLAS
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, out, ncols, K, 1.0f, wf, K, col, ncols, 0.0f,
                    yv + (size_t)oy0 * wo, (int)hwo);
#else
        conv_job j = { wf, col, ych, K, ncols, ncols };
        conv_rows(&j, 0, out);
        for (int o = 0; o < out; o++)
            memcpy(yv + (size_t)o * hwo + (size_t)oy0 * wo, ych + (size_t)o * ncols, (size_t)ncols * sizeof(float));
#endif
    }
    if (rc == 0 && w->bias)
        for (int o = 0; o < out; o++)
            for (size_t i = 0; i < hwo; i++)
                yv[(size_t)o * hwo + i] = yv[(size_t)o * hwo + i] + w->bias[o];
    free(wf);
    free(col);
#ifndef USE_BLAS
    free(ych);
#endif
    return rc;
}

static int cpu_upsample2x(void *be, pn_dit_buf *y, const pn_dit_buf *x, int c, int h, int w) {
    (void)be;
    if (!y || !x || c < 1 || h < 1 || w < 1 || len_of(x) < (size_t)c * h * w || len_of(y) < (size_t)c * 4 * h * w)
        return -1;
    const float *xv = pn_dit_cpu_cdata(x);
    float *yv = pn_dit_cpu_data(y);
    for (int ci = 0; ci < c; ci++)
        for (int iy = 0; iy < 2 * h; iy++) {
            const float *xr = xv + ((size_t)ci * h + iy / 2) * w;
            float *yr = yv + ((size_t)ci * 2 * h + iy) * 2 * w;
            for (int ix = 0; ix < 2 * w; ix++)
                yr[ix] = xr[ix / 2];
        }
    return 0;
}

static int cpu_transpose(void *be, pn_dit_buf *y, const pn_dit_buf *x, int rows, int cols) {
    (void)be;
    if (!y || !x || rows < 1 || cols < 1 || len_of(x) < (size_t)rows * cols || len_of(y) < (size_t)rows * cols)
        return -1;
    const float *xv = pn_dit_cpu_cdata(x);
    float *yv = pn_dit_cpu_data(y);
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++)
            yv[(size_t)c * rows + r] = xv[(size_t)r * cols + c];
    return 0;
}

const zim_vae_ops *zim_vae_ops_cpu(void) {
    static const zim_vae_ops ops = { cpu_group_norm, cpu_conv2d, cpu_upsample2x, cpu_transpose };
    return &ops;
}
