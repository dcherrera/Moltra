/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_ops_blas.c
 * @brief  Host RIFE op table with the conv GEMMs on BLAS (Accelerate on macOS, OpenBLAS elsewhere):
 *         im2col + sgemm + epilogue for conv 3x3, sgemm + col2im for ConvTranspose 4x4 s2. Every
 *         other op is the C reference's. Built only with USE_BLAS.
 *
 * The GEMM sums run in the library's order, so conv outputs match the C reference within the
 * usual K * 2^-24 * sum|w x| bound, not bit for bit; im2col, col2im and the epilogue are the C
 * reference's own functions.
 *
 * @status None
 * @issues None
 * @todo   None
 */

#ifdef USE_BLAS

#include "rife.h"
#include "rife_ops_cpu_internal.h"

#include <pthread.h>
#include <stdlib.h>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

static int blas_conv3x3(void *be, const pn_rife_conv *p, float *y, const float *x, const float *wt,
                        const float *bias)
{
    (void)be;
    if (pn_rife_cpu_conv_check(p, y, x, wt))
        return -1;
    int oh = (p->h + p->stride - 1) / p->stride, ow = (p->w + p->stride - 1) / p->stride;
    int np = oh * ow, k = p->c_in * 9;
    float *col = malloc((size_t)k * np * sizeof(float));
    if (!col)
        return -1;
    pn_rife_cpu_im2col3x3(col, x, p->c_in, p->h, p->w, p->stride, oh, ow);
    /* y [c_out][np] = W [c_out][k] x col [k][np] */
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, p->c_out, np, k, 1.0f, wt, k, col, np, 0.0f, y, np);
    free(col);
    pn_rife_cpu_bias_act(y, bias, p->c_out, (size_t)np, p->leaky);
    return 0;
}

static int blas_convt4x4s2(void *be, const pn_rife_convt *p, float *y, const float *x, const float *wt,
                           const float *bias)
{
    (void)be;
    if (pn_rife_cpu_convt_check(p, y, x, wt))
        return -1;
    int m = p->c_out * 16, np = p->h * p->w;
    float *cols = malloc((size_t)m * np * sizeof(float));
    if (!cols)
        return -1;
    /* cols [m][np] = Wt^T x x: wt is [c_in][m] row-major */
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, m, np, p->c_in, 1.0f, wt, m, x, np, 0.0f, cols, np);
    pn_rife_cpu_col2im4x4s2(y, cols, bias, p->c_out, p->h, p->w);
    free(cols);
    return 0;
}

static pn_rife_ops g_blas;
static pthread_once_t g_blas_once = PTHREAD_ONCE_INIT;

static void blas_init(void)
{
    g_blas = *pn_rife_ops_cpu();
    g_blas.name = "blas";
    g_blas.conv3x3 = blas_conv3x3;
    g_blas.convt4x4s2 = blas_convt4x4s2;
}

const pn_rife_ops *pn_rife_ops_blas(void)
{
    pthread_once(&g_blas_once, blas_init);
    return &g_blas;
}

#endif /* USE_BLAS */
