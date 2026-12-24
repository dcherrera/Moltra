/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_rife_ops_blas.c
 * @brief  The BLAS RIFE backend (src/models/rife_ops_blas.c) against the C reference: conv 3x3 s1 / s2 and
 *         ConvTranspose 4x4 s2 at RIFE's channel counts, each element within (K + 4) * 2^-24 * sum|w x| (+ the
 *         bias ulp) of the reference; threaded resize and warp (NEON where built) bit-exact (memcmp) at 1, 4 and
 *         7 threads; the whole net on random weights stays within 1e-4 of the reference. Prints the worst
 *         fraction of the bound and both backends' time for one 256x448 in-between. Red-proof:
 *         tests/rife_ops_blas_mutants.sh, tests/rife_ops_neon_mutants.sh.
 *
 * @status None
 * @issues None
 * @todo   None
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "src/models/rife.h"
#include "src/models/rife_arch.h"

static int g_fail;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); \
    printf("\n"); g_fail++; } } while (0)

static uint32_t g_rng = 4242u;
static float frand(void)
{
    g_rng = g_rng * 1664525u + 1013904223u;
    return (float)((g_rng >> 8) & 0xffff) / 32768.0f - 1.0f;
}
static float *rnd(size_t n, float s)
{
    float *p = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++)
        p[i] = frand() * s;
    return p;
}
static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static double g_worst;

/* |a - b| <= (K + 4) 2^-24 S + 2^-23 |b|, S = sum |w x| per element (computed by the caller) */
static int within(const float *a, const float *b, const double *s, size_t n, int k, const char *what)
{
    int bad = 0;
    for (size_t i = 0; i < n; i++) {
        double bound = (k + 4) * ldexp(1.0, -24) * s[i] + ldexp(1.0, -23) * fabs(b[i]) + 1e-30;
        double f = fabs((double)a[i] - b[i]) / bound;
        g_worst = f > g_worst ? f : g_worst;
        bad += f > 1.0;
    }
    if (bad)
        printf("    %s: %d of %zu outside the bound\n", what, bad, n);
    return bad;
}

static void conv_case(int ci, int co, int h, int w, int s, int leaky)
{
    const pn_rife_ops *ref = pn_rife_ops_cpu(), *bl = pn_rife_ops_blas();
    int oh = (h + s - 1) / s, ow = (w + s - 1) / s;
    size_t n = (size_t)co * oh * ow;
    float *x = rnd((size_t)ci * h * w, 1.0f), *wt = rnd((size_t)co * ci * 9, 0.1f), *b = rnd(co, 0.5f);
    float *ya = malloc(n * sizeof(float)), *yb = malloc(n * sizeof(float));
    double *sum = calloc(n, sizeof(double));
    pn_rife_conv p = {ci, h, w, co, s, 0};
    CHECK(bl->conv3x3(NULL, &p, ya, x, wt, b) == 0 && ref->conv3x3(NULL, &p, yb, x, wt, b) == 0, "conv ran");
    for (int c = 0; c < co; c++)
        for (int oy = 0; oy < oh; oy++)
            for (int ox = 0; ox < ow; ox++) {
                double acc = fabs(b[c]);
                for (int k = 0; k < ci; k++)
                    for (int ky = 0; ky < 3; ky++)
                        for (int kx = 0; kx < 3; kx++) {
                            int iy = oy * s - 1 + ky, ix = ox * s - 1 + kx;
                            if (iy >= 0 && iy < h && ix >= 0 && ix < w)
                                acc += fabs((double)wt[((c * ci + k) * 3 + ky) * 3 + kx] * x[(k * h + iy) * w + ix]);
                        }
                sum[(c * oh + oy) * ow + ox] = acc;
            }
    CHECK(within(ya, yb, sum, n, ci * 9, "conv") == 0, "conv %d->%d %dx%d s%d", ci, co, h, w, s);
    if (leaky) {  /* the epilogue is shared: LeakyReLU of nearly equal values stays within the bound */
        p.leaky = 1;
        bl->conv3x3(NULL, &p, ya, x, wt, b);
        ref->conv3x3(NULL, &p, yb, x, wt, b);
        CHECK(within(ya, yb, sum, n, ci * 9, "conv+leaky") == 0, "conv leaky %d->%d", ci, co);
    }
    free(x), free(wt), free(b), free(ya), free(yb), free(sum);
}

static void convt_case(int ci, int co, int h, int w)
{
    const pn_rife_ops *ref = pn_rife_ops_cpu(), *bl = pn_rife_ops_blas();
    size_t n = (size_t)co * 4 * h * w;
    float *x = rnd((size_t)ci * h * w, 1.0f), *wt = rnd((size_t)ci * co * 16, 0.1f), *b = rnd(co, 0.5f);
    float *ya = malloc(n * sizeof(float)), *yb = malloc(n * sizeof(float));
    double *sum = calloc(n, sizeof(double));
    pn_rife_convt p = {ci, h, w, co};
    CHECK(bl->convt4x4s2(NULL, &p, ya, x, wt, b) == 0 && ref->convt4x4s2(NULL, &p, yb, x, wt, b) == 0, "convt ran");
    for (size_t i = 0; i < n; i++)
        sum[i] = fabs(b[i / (4 * (size_t)h * w)]);
    for (int k = 0; k < ci; k++)
        for (int c = 0; c < co; c++)
            for (int iy = 0; iy < h; iy++)
                for (int ix = 0; ix < w; ix++)
                    for (int ky = 0; ky < 4; ky++)
                        for (int kx = 0; kx < 4; kx++) {
                            int oy = 2 * iy - 1 + ky, ox = 2 * ix - 1 + kx;
                            if (oy >= 0 && oy < 2 * h && ox >= 0 && ox < 2 * w)
                                sum[(c * 2 * h + oy) * 2 * w + ox] +=
                                    fabs((double)wt[((k * co + c) * 4 + ky) * 4 + kx] * x[(k * h + iy) * w + ix]);
                        }
    CHECK(within(ya, yb, sum, n, ci, "convt") == 0, "convt %d->%d %dx%d", ci, co, h, w);
    free(x), free(wt), free(b), free(ya), free(yb), free(sum);
}

static void net_case(void)
{
    enum { H = 256, W = 448 };
    pn_rife_tensor_spec spec[PN_RIFE_TENSORS];
    pn_rife_expected(spec);
    float *t[PN_RIFE_TENSORS];
    for (int i = 0; i < PN_RIFE_TENSORS; i++)
        t[i] = rnd((size_t)pn_rife_numel(&spec[i]), 0.05f);
    float *a = rnd(3 * H * W, 0.5f), *b = rnd(3 * H * W, 0.5f);
    for (int i = 0; i < 3 * H * W; i++)
        a[i] += 0.5f, b[i] += 0.5f;
    float *oa = malloc(3 * H * W * sizeof(float)), *ob = malloc(3 * H * W * sizeof(float));
    char err[128];
    const pn_rife_ops *be[2] = {pn_rife_ops_blas(), pn_rife_ops_cpu()};
    float *out[2] = {oa, ob};
    double sec[2];
    for (int k = 0; k < 2; k++) {
        pn_rife_net *n = pn_rife_net_new(be[k], (const float *const *)t, H, W, 64, 1.0f, err, sizeof(err));
        CHECK(n != NULL, "net %s: %s", be[k]->name, err);
        if (!n)
            return;
        pn_rife_net_set_image(n, 0, a);
        pn_rife_net_set_image(n, 1, b);
        double t0 = now();
        CHECK(pn_rife_net_interp(n, 0.5f, out[k], NULL, NULL) == 0, "interp %s", be[k]->name);
        sec[k] = now() - t0;
        pn_rife_net_free(n);
    }
    double m = 0.0;
    for (int i = 0; i < 3 * H * W; i++)
        m = fmax(m, fabs((double)oa[i] - ob[i]));
    CHECK(m <= 1e-4, "net: blas vs reference max |delta| %g", m);
    printf("net %dx%d: max |delta| %.3g; in-between %.3f s blas, %.3f s reference\n", H, W, m, sec[0], sec[1]);
    for (int i = 0; i < PN_RIFE_TENSORS; i++)
        free(t[i]);
    free(a), free(b), free(oa), free(ob);
}

/* threaded resize and warp: the reference's row functions, so bit-exact at any thread count */
static void exact_case(int threads)
{
    const pn_rife_ops *ref = pn_rife_ops_cpu(), *bl = pn_rife_ops_blas();
    pn_rife_ops_blas_threads(threads);
    enum { C = 5, H = 72, W = 130 };
    float *x = rnd((size_t)C * H * W, 1.0f), *f = rnd((size_t)2 * H * W, 9.0f);
    size_t big = (size_t)C * 4 * H * 4 * W;
    float *ya = malloc(big * sizeof(float)), *yb = malloc(big * sizeof(float));
    const int sizes[5][2] = {{H / 4, W / 2}, {H * 4, W * 4}, {H * 2 - 3, W + 7}, {H, W}, {H * 2, W}};
    for (int s = 0; s < 5; s++) { /* the last two: equal widths (the identity resize of the last block) */
        int ho = sizes[s][0], wo = sizes[s][1];
        size_t n = (size_t)C * ho * wo;
        CHECK(bl->resize(NULL, ya, x, C, H, W, ho, wo, 0.25f) == 0 && ref->resize(NULL, yb, x, C, H, W, ho, wo, 0.25f) == 0,
              "resize ran");
        CHECK(memcmp(ya, yb, n * sizeof(float)) == 0, "resize %dx%d -> %dx%d, %d threads: not bit-exact", H, W, ho, wo,
              threads);
    }
    /* the same data as 2-row channels: a row of one channel must never stand in for the next channel's */
    CHECK(bl->resize(NULL, ya, x, C * H / 2, 2, W, 5, W, 1.0f) == 0 &&
              ref->resize(NULL, yb, x, C * H / 2, 2, W, 5, W, 1.0f) == 0,
          "resize ran");
    CHECK(memcmp(ya, yb, (size_t)C * H / 2 * 5 * W * sizeof(float)) == 0,
          "resize of 2-row channels, %d threads: not bit-exact", threads);
    CHECK(bl->warp(NULL, ya, x, f, C, H, W) == 0 && ref->warp(NULL, yb, x, f, C, H, W) == 0, "warp ran");
    CHECK(memcmp(ya, yb, (size_t)C * H * W * sizeof(float)) == 0, "warp, %d threads: not bit-exact", threads);
    CHECK(bl->resize(NULL, ya, ya, C, H, W, H, W, 1.0f) == -1 && bl->warp(NULL, ya, ya, f, C, H, W) == -1,
          "aliased resize / warp refused");
    pn_rife_ops_blas_threads(PN_RIFE_HOST_THREADS);
    free(x), free(f), free(ya), free(yb);
}

int main(void)
{
    const pn_rife_ops *bl = pn_rife_ops_blas(), *ref = pn_rife_ops_cpu();
    CHECK(bl->blend == ref->blend && bl->resconv == ref->resconv && bl->pixel_shuffle2 == ref->pixel_shuffle2,
          "elementwise ops are the reference's");
    CHECK(bl->conv3x3 != ref->conv3x3 && bl->convt4x4s2 != ref->convt4x4s2 && bl->resize != ref->resize &&
          bl->warp != ref->warp, "the GEMM and pixel-loop ops are the backend's");
    exact_case(1);
    exact_case(4);
    exact_case(7);
    conv_case(3, 16, 37, 50, 2, 1);      /* Head cnn0 */
    conv_case(15, 96, 36, 64, 2, 1);     /* block 0 conv0.0 */
    conv_case(192, 192, 9, 16, 1, 0);    /* block 0 ResConv */
    conv_case(28, 16, 64, 96, 2, 1);     /* block 4 conv0.0 */
    conv_case(32, 32, 33, 41, 1, 0);     /* odd sides */
    convt_case(16, 4, 30, 40);           /* Head cnn3 */
    convt_case(192, 52, 9, 16);          /* block 0 lastconv */
    convt_case(32, 52, 24, 33);          /* block 4 lastconv, odd */
    pn_rife_conv bad = {1, 4, 4, 1, 3, 0};
    float z[64] = {0};
    CHECK(bl->conv3x3(NULL, &bad, z, z + 16, z + 32, NULL) == -1, "stride 3 refused");
    net_case();
    printf("worst fraction of the error bound: %.3f\n", g_worst);
    printf("%s test_rife_ops_blas (%d failures)\n", g_fail ? "FAIL" : "ok", g_fail);
    return g_fail ? 1 : 0;
}
