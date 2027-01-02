/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_ops_blas.c
 * @brief  The fast CPU backend of the Qwen3-ASR encoder op table (built with USE_BLAS: Accelerate on macOS,
 *         OpenBLAS elsewhere): GEMMs through cblas_sgemm on f32 tiles of the stored weight, the stem's stride-2
 *         convs as im2col + sgemm. Every other op is the C reference. The sum order is the BLAS's, so results
 *         differ from the reference within f32 rounding (bounded in tests/test_qwen3_asr_ops_blas.c).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "qwen3_asr.h"

#ifdef USE_BLAS
#if defined(__APPLE__)
#include <vecLib/cblas_new.h>   /* the BLAS header only: Accelerate.h's vector helpers do not build with gcc */
#else
#include <cblas.h>
#endif

#define W_TILE 256   /* weight rows converted to f32 at a time: [256][7680] = 7.5 MB at most */

static float gelu(float v)
{
    return 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
}

/* y[rows][out] = x[rows][in] W^T + b, W converted to f32 W_TILE rows at a time (F32 weights are used in place). */
static int blas_gemm_bias(void *ctx, pn_asr_buf *y, const pn_asr_buf *x, const pn_asr_weight *w, const pn_asr_buf *b,
                          int rows)
{
    (void)ctx;
    int in = w->cols, out = w->rows;
    if (rows <= 0 || x->n < (size_t)rows * (size_t)in || y->n < (size_t)rows * (size_t)out)
        return rows == 0 ? 0 : -1;
    float *tile = w->type == PN_ASR_W_F32 ? NULL : malloc((size_t)W_TILE * (size_t)in * sizeof(float));
    if (w->type != PN_ASR_W_F32 && !tile)
        return -1;
    float *ys = y->p;
    for (int o0 = 0; o0 < out; o0 += W_TILE) {
        int nt = out - o0 < W_TILE ? out - o0 : W_TILE;
        const float *wt = tile;
        if (tile)
            pn_asr_cpu_weight_rows(w, o0, nt, tile);
        else
            wt = (const float *)w->host + (size_t)o0 * (size_t)in;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, nt, in, 1.0f, x->p, in, wt, in, 0.0f, ys + o0,
                    out);
    }
    free(tile);
    if (b) {
        const float *bias = b->p;
        for (int r = 0; r < rows; r++)
            for (int o = 0; o < out; o++)
                ys[(size_t)r * (size_t)out + (size_t)o] += bias[o];
    }
    return 0;
}

/* x [n][c_in][h][w] -> y [n][c_out][ho][wo]: conv 3x3 stride 2 pad 1 + bias + GELU, one sample at a time:
 * col[(ic * 9 + ky * 3 + kx)][oy * wo + ox], then Y = W col. */
static int blas_conv3x3s2_gelu(pn_asr_buf *y, const pn_asr_buf *x, const pn_asr_weight *w, const pn_asr_buf *b, int n,
                               int c_in, int h, int w_in)
{
    int c_out = w->rows, ho = (h + 1) / 2, wo = (w_in + 1) / 2, k = c_in * 9, np = ho * wo;
    if (w->cols != k || y->n < (size_t)n * (size_t)c_out * (size_t)np)
        return -1;
    float *wf = malloc((size_t)c_out * (size_t)k * sizeof(float));
    float *col = malloc((size_t)k * (size_t)np * sizeof(float));
    if (!wf || !col) {
        free(wf);
        free(col);
        return -1;
    }
    pn_asr_cpu_weight_rows(w, 0, c_out, wf);
    const float *xs = x->p, *bias = b->p;
    float *ys = y->p;
    for (int s = 0; s < n; s++) {
        for (int ic = 0; ic < c_in; ic++) {
            const float *plane = xs + ((size_t)s * (size_t)c_in + (size_t)ic) * (size_t)h * (size_t)w_in;
            for (int ky = 0; ky < 3; ky++)
                for (int kx = 0; kx < 3; kx++) {
                    float *cr = col + (size_t)(ic * 9 + ky * 3 + kx) * (size_t)np;
                    for (int oy = 0; oy < ho; oy++) {
                        int iy = 2 * oy - 1 + ky;
                        for (int ox = 0; ox < wo; ox++) {
                            int ix = 2 * ox - 1 + kx;
                            cr[oy * wo + ox] = iy >= 0 && iy < h && ix >= 0 && ix < w_in
                                                   ? plane[(size_t)iy * (size_t)w_in + (size_t)ix]
                                                   : 0.0f;
                        }
                    }
                }
        }
        float *ys_s = ys + (size_t)s * (size_t)c_out * (size_t)np;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, c_out, np, k, 1.0f, wf, k, col, np, 0.0f, ys_s, np);
        for (int oc = 0; oc < c_out; oc++)
            for (int p = 0; p < np; p++)
                ys_s[(size_t)oc * (size_t)np + (size_t)p] = gelu(ys_s[(size_t)oc * (size_t)np + (size_t)p] + bias[oc]);
    }
    free(wf);
    free(col);
    return 0;
}

/* The stem as the reference lays it out (cpu_stem), with the BLAS convs and conv_out. */
static int blas_stem(void *ctx, pn_asr_buf *y, const pn_asr_buf *mel, const pn_asr_encoder_weights *w, int n, int nm,
                     int cf)
{
    int ch = w->conv[0].rows, h1 = (nm + 1) / 2, w1 = (cf + 1) / 2, h2 = (h1 + 1) / 2, w2 = (w1 + 1) / 2;
    int h3 = (h2 + 1) / 2, w3 = (w2 + 1) / 2, rc = -1;
    size_t s1 = (size_t)n * (size_t)ch * (size_t)h1 * (size_t)w1, s2 = (size_t)n * (size_t)ch * (size_t)h2 * (size_t)w2;
    size_t s3 = (size_t)n * (size_t)ch * (size_t)h3 * (size_t)w3;
    pn_asr_buf b1 = { malloc(s1 * sizeof(float)), s1 }, b2 = { malloc(s2 * sizeof(float)), s2 };
    pn_asr_buf b3 = { malloc(s3 * sizeof(float)), s3 }, flat = { malloc(s3 * sizeof(float)), s3 };
    if (!b1.p || !b2.p || !b3.p || !flat.p || blas_conv3x3s2_gelu(&b1, mel, &w->conv[0], &w->conv_b[0], n, 1, nm, cf) ||
        blas_conv3x3s2_gelu(&b2, &b1, &w->conv[1], &w->conv_b[1], n, ch, h1, w1) ||
        blas_conv3x3s2_gelu(&b3, &b2, &w->conv[2], &w->conv_b[2], n, ch, h2, w2))
        goto out;
    const float *f3 = b3.p;
    float *ff = flat.p;
    for (int c = 0; c < n; c++)   /* (chunk, k, f, t) -> (chunk, t, k * h3 + f) */
        for (int t = 0; t < w3; t++)
            for (int k = 0; k < ch; k++)
                for (int f = 0; f < h3; f++)
                    ff[(((size_t)c * (size_t)w3 + (size_t)t) * (size_t)ch + (size_t)k) * (size_t)h3 + (size_t)f] =
                        f3[(((size_t)c * (size_t)ch + (size_t)k) * (size_t)h3 + (size_t)f) * (size_t)w3 + (size_t)t];
    rc = blas_gemm_bias(ctx, y, &flat, &w->conv_out, NULL, n * w3);
out:
    free(b1.p);
    free(b2.p);
    free(b3.p);
    free(flat.p);
    return rc;
}

static pn_asr_ops g_blas;
static pthread_once_t g_once = PTHREAD_ONCE_INIT;

static void blas_init(void)
{
    g_blas = *pn_asr_ops_cpu();
    g_blas.name = "cpu-blas";
    g_blas.gemm_bias = blas_gemm_bias;
    g_blas.stem = blas_stem;
}

const pn_asr_ops *pn_asr_ops_cpu_fast(void)
{
    pthread_once(&g_once, blas_init);
    return &g_blas;
}

#else

const pn_asr_ops *pn_asr_ops_cpu_fast(void)
{
    return pn_asr_ops_cpu();
}

#endif

const pn_asr_ops *pn_asr_ops_host(void)
{
    const char *ref = getenv("PN_ASR_REF");
    return ref && strcmp(ref, "1") == 0 ? pn_asr_ops_cpu() : pn_asr_ops_cpu_fast();
}
