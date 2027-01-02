/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_ops_blas.c
 * @brief  Host RIFE op table: the conv GEMMs on BLAS (Accelerate on macOS, OpenBLAS elsewhere) and the
 *         pixel loops (im2col, col2im, conv epilogue, resize, warp) split by rows over a few threads,
 *         resize and warp on NEON where the target has it (rife_ops_neon.c). The remaining ops
 *         are the C reference's. Built only with USE_BLAS.
 *
 * The GEMM sums run in the library's order, so conv outputs match the C reference within the usual
 * K * 2^-24 * sum|w x| bound, not bit for bit. The threaded loops run the reference's own row-range
 * functions (rife_ops_cpu_internal.h), so resize and warp are bit-exact with it.
 *
 * @status None
 * @issues None
 * @todo   None
 */

#ifdef USE_BLAS

#include "rife.h"
#include "rife_ops_cpu_internal.h"
#include "rife_ops_neon.h"

#include <pthread.h>
#include <stdlib.h>

#ifdef __APPLE__
#include <vecLib/cblas_new.h>   /* the BLAS header only: Accelerate.h's vector helpers do not build with gcc */
#else
#include <cblas.h>
#endif

enum { MAX_THREADS = 16, MIN_ROWS = 8 };

/* resize and warp rows: the NEON kernels where built (bit-exact with the reference), else the reference */
#ifdef PN_RIFE_NEON
#define ROWS(f) pn_rife_neon_##f
#else
#define ROWS(f) pn_rife_cpu_##f
#endif

static int g_threads = PN_RIFE_HOST_THREADS;

typedef void (*rows_fn)(void *ctx, int r0, int r1);
typedef struct { rows_fn fn; void *ctx; int r0, r1; } job;

static void *run_job(void *arg)
{
    job *j = arg;
    j->fn(j->ctx, j->r0, j->r1);
    return NULL;
}

/* fn over rows [0, n) in up to g_threads contiguous ranges; the caller's thread takes the first. A thread
 * that cannot start runs its range here, so every row is done exactly once either way. */
static void par_rows(int n, rows_fn fn, void *ctx)
{
    int t = g_threads < n / MIN_ROWS ? g_threads : n / MIN_ROWS;
    if (t <= 1) {
        fn(ctx, 0, n);
        return;
    }
    job jobs[MAX_THREADS];
    pthread_t th[MAX_THREADS];
    int started[MAX_THREADS] = {0};
    for (int i = 0; i < t; i++)
        jobs[i] = (job){fn, ctx, (int)((long long)n * i / t), (int)((long long)n * (i + 1) / t)};
    for (int i = 1; i < t; i++)
        started[i] = pthread_create(&th[i], NULL, run_job, &jobs[i]) == 0;
    run_job(&jobs[0]);
    for (int i = 1; i < t; i++) {
        if (started[i])
            pthread_join(th[i], NULL);
        else
            run_job(&jobs[i]);
    }
}

typedef struct {
    float *y, *col;
    const float *x, *cols, *flow, *bias;
    const int *xi;
    const float *xl;
    int c, h, w, stride, oh, ow, h_out, w_out, act;
    size_t np;
    float mul;
} args;

static void im2col_rows(void *v, int r0, int r1)
{
    args *a = v;
    pn_rife_cpu_im2col3x3_rows(a->col, a->x, a->c, a->h, a->w, a->stride, a->oh, a->ow, r0, r1);
}
static void bias_rows(void *v, int r0, int r1)
{
    args *a = v;
    pn_rife_cpu_bias_act_rows(a->y, a->bias, a->np, a->act, r0, r1);
}
static void col2im_rows(void *v, int r0, int r1)
{
    args *a = v;
    pn_rife_cpu_col2im4x4s2_rows(a->y, a->cols, a->bias, a->h, a->w, r0, r1);
}
static void resize_rows(void *v, int r0, int r1)
{
    args *a = v;
    ROWS(resize_rows)(a->y, a->x, a->h, a->w, a->h_out, a->w_out, a->mul, a->xi, a->xl, r0, r1);
}
static void warp_rows(void *v, int r0, int r1)
{
    args *a = v;
    ROWS(warp_rows)(a->y, a->x, a->flow, a->c, a->h, a->w, r0, r1);
}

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
    args a = {.col = col, .x = x, .c = p->c_in, .h = p->h, .w = p->w, .stride = p->stride, .oh = oh, .ow = ow};
    par_rows(k, im2col_rows, &a);
    /* y [c_out][np] = W [c_out][k] x col [k][np] */
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, p->c_out, np, k, 1.0f, wt, k, col, np, 0.0f, y, np);
    free(col);
    args e = {.y = y, .bias = bias, .np = (size_t)np, .act = p->leaky};
    par_rows(p->c_out, bias_rows, &e);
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
    args a = {.y = y, .cols = cols, .bias = bias, .h = p->h, .w = p->w};
    par_rows(p->c_out * 2 * p->h, col2im_rows, &a);
    free(cols);
    return 0;
}

static int blas_resize(void *be, float *y, const float *x, int c, int h_in, int w_in, int h_out, int w_out,
                       float mul)
{
    (void)be;
    if (pn_rife_cpu_resize_check(y, x, c, h_in, w_in, h_out, w_out))
        return -1;
    int *xi = malloc((size_t)w_out * 2 * sizeof(int));
    float *xl = malloc((size_t)w_out * 2 * sizeof(float));
    if (xi && xl) {
        pn_rife_cpu_resize_table(xi, xl, w_in, w_out);
        args a = {.y = y, .x = x, .h = h_in, .w = w_in, .h_out = h_out, .w_out = w_out, .mul = mul, .xi = xi, .xl = xl};
        par_rows(c * h_out, resize_rows, &a);
    }
    int rc = xi && xl ? 0 : -1;
    free(xi), free(xl);
    return rc;
}

static int blas_warp(void *be, float *y, const float *x, const float *flow, int c, int h, int w)
{
    (void)be;
    if (pn_rife_cpu_warp_check(y, x, flow, c, h, w))
        return -1;
    args a = {.y = y, .x = x, .flow = flow, .c = c, .h = h, .w = w};
    par_rows(h, warp_rows, &a);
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
    g_blas.resize = blas_resize;
    g_blas.warp = blas_warp;
}

const pn_rife_ops *pn_rife_ops_blas(void)
{
    pthread_once(&g_blas_once, blas_init);
    return &g_blas;
}

void pn_rife_ops_blas_threads(int n)
{
    g_threads = n < 1 ? 1 : (n > MAX_THREADS ? MAX_THREADS : n);
}

#endif /* USE_BLAS */
