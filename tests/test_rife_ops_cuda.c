/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_rife_ops_cuda.c
 * @brief  The CUDA RIFE op table (src/models/rife_ops_cuda.c) against the C reference on ONE die:
 *         every element op bit for bit (memcmp) at 1024x576 shapes (resize up / down, warp, ResConv,
 *         pixel shuffle, blend, pad, crop, copy, fill, axpy, channel-slice pointers); conv 3x3 s1 /
 *         s2 and ConvTranspose 4x4 s2 at RIFE's channel counts within (K + 4) * 2^-24 * sum|w x|
 *         (+ the bias ulp) of the reference; the whole net on random weights within 1e-4 of the
 *         reference at 256x448; argument refusals. Prints one 1024x576 in-between's time (random
 *         weights) as an @assay metric. Red-proof: tests/rife_ops_cuda_mutants.sh.
 *
 *   CUDA_VISIBLE_DEVICES=<die> ./tests/test_rife_ops_cuda [quick]   (quick: no 1024x576 cases)
 *
 * @status None
 * @issues None
 * @todo   None
 */
#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "src/models/rife.h"
#include "src/models/rife_arch.h"
#include "src/models/rife_ops_cuda.h"

static int g_fail;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); \
    printf("\n"); g_fail++; } } while (0)

static const pn_rife_ops *g_ref;
static pn_rife_ops *g_cu;

static uint32_t g_rng = 4243u;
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
static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* n floats of device memory holding src (zeros for NULL) */
static float *G(const float *src, size_t n)
{
    float *d = g_cu->alloc(g_cu->backend, n);
    if (!d) {
        printf("FAIL device alloc of %zu floats\n", n);
        exit(2);
    }
    if (src && g_cu->upload(g_cu->backend, d, src, n)) {
        printf("FAIL upload\n");
        exit(2);
    }
    return d;
}
/* the device range back on the host (malloc'd) */
static float *H(const float *d, size_t n)
{
    float *h = malloc(n * sizeof(float));
    CHECK(g_cu->download(g_cu->backend, h, d, n) == 0, "download");
    return h;
}
static void F(float *d) { g_cu->free_buf(g_cu->backend, d); }

static void same(const char *what, const float *dev, const float *want, size_t n)
{
    float *got = H(dev, n);
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < n; i++)
        if (memcmp(&got[i], &want[i], sizeof(float)) && !bad++)
            first = i;
    CHECK(bad == 0, "%s: %zu of %zu differ, first [%zu] cuda %.9g ref %.9g", what, bad, n, first,
          (double)got[first], (double)want[first]);
    if (!bad)
        printf("ok   %-34s %zu floats bit-identical\n", what, n);
    free(got);
}

static void resize_case(int c, int hi, int wi, int ho, int wo, float mul)
{
    size_t ni = (size_t)c * hi * wi, no = (size_t)c * ho * wo;
    float *x = rnd(ni, 1.0f), *r = malloc(no * sizeof(float)), *dx = G(x, ni), *dy = G(NULL, no);
    char nm[64];
    CHECK(g_ref->resize(NULL, r, x, c, hi, wi, ho, wo, mul) == 0, "ref resize");
    CHECK(g_cu->resize(g_cu->backend, dy, dx, c, hi, wi, ho, wo, mul) == 0, "cuda resize");
    snprintf(nm, sizeof nm, "resize %dx%dx%d -> %dx%d", c, hi, wi, ho, wo);
    same(nm, dy, r, no);
    F(dx), F(dy), free(x), free(r);
}

static void warp_case(int c, int h, int w)
{
    size_t p = (size_t)h * w;
    float *x = rnd(c * p, 1.0f), *f = rnd(2 * p, 20.0f), *r = malloc(c * p * sizeof(float));
    float *dx = G(x, c * p), *df = G(f, 2 * p), *dy = G(NULL, c * p);
    CHECK(g_ref->warp(NULL, r, x, f, c, h, w) == 0 && g_cu->warp(g_cu->backend, dy, dx, df, c, h, w) == 0, "warp");
    same("warp", dy, r, c * p);
    CHECK(g_cu->warp(g_cu->backend, dx, dx, df, c, h, w) == -1, "aliased warp refused");
    F(dx), F(df), F(dy), free(x), free(f), free(r);
}

/* element ops on one [c][h][w] set; slices of one big buffer stand in for concat */
static void element_case(int c, int h, int w)
{
    size_t p = (size_t)h * w, n = (size_t)c * p;
    float *a = rnd(n, 1.0f), *b = rnd(n, 1.0f), *m = rnd(p, 8.0f), *beta = rnd(c, 1.0f);
    float *r = malloc(4 * n * sizeof(float));
    float *big = G(NULL, 3 * n + p), *da = big, *db = big + n, *dm = big + 2 * n, *dbeta = G(beta, c);
    float *dy = G(NULL, 4 * n);
    g_cu->upload(g_cu->backend, da, a, n);
    g_cu->upload(g_cu->backend, db, b, n);
    g_cu->upload(g_cu->backend, dm, m, p);
    g_ref->resconv(NULL, r, a, b, beta, c, (int)p);
    CHECK(g_cu->resconv(g_cu->backend, dy, da, db, dbeta, c, (int)p) == 0, "resconv");
    same("resconv", dy, r, n);
    g_ref->blend(NULL, r, a, b, m, c, (int)p);
    CHECK(g_cu->blend(g_cu->backend, dy, da, db, dm, c, (int)p) == 0, "blend");
    same("blend (sigmoid)", dy, r, n);
    if (c % 4 == 0) {
        g_ref->pixel_shuffle2(NULL, r, a, c / 4, h, w);
        CHECK(g_cu->pixel_shuffle2(g_cu->backend, dy, da, c / 4, h, w) == 0, "shuffle");
        same("pixel shuffle", dy, r, n);
    }
    memcpy(r, a, n * sizeof(float));
    g_ref->axpy(NULL, r, b, 1.0f, n);
    CHECK(g_cu->axpy(g_cu->backend, da, db, 1.0f, n) == 0, "axpy");
    same("axpy k = 1", da, r, n);
    CHECK(g_cu->axpy(g_cu->backend, da, db, 0.5f, n) == -1, "axpy k != 1 refused");
    CHECK(g_cu->copy(g_cu->backend, dy + n, db, n) == 0, "copy");
    same("copy into a slice", dy + n, b, n);
    for (size_t i = 0; i < p; i++)
        r[i] = 0.625f;
    CHECK(g_cu->fill(g_cu->backend, dy + 3 * n, 0.625f, p) == 0, "fill");
    same("fill (the t plane)", dy + 3 * n, r, p);
    CHECK(g_cu->fill(g_cu->backend, dy + 3 * n, 0.0f, n + 1) == -1, "fill past the end refused");
    F(big), F(dbeta), F(dy), free(a), free(b), free(m), free(beta), free(r);
}

static void pad_crop_case(int c, int h, int w, int hp, int wp)
{
    size_t n = (size_t)c * h * w, np = (size_t)c * hp * wp;
    float *x = rnd(n, 1.0f), *r = malloc(np * sizeof(float)), *dx = G(x, n), *dp = G(NULL, np), *dc = G(NULL, n);
    g_cu->fill(g_cu->backend, dp, 7.0f, np);   /* pad must clear what was there */
    CHECK(g_ref->pad(NULL, r, x, c, h, w, hp, wp) == 0 && g_cu->pad(g_cu->backend, dp, dx, c, h, w, hp, wp) == 0, "pad");
    same("pad", dp, r, np);
    CHECK(g_cu->crop(g_cu->backend, dc, dp, c, h, w, hp, wp) == 0, "crop");
    same("crop of the pad", dc, x, n);
    F(dx), F(dp), F(dc), free(x), free(r);
}

static double g_worst;
/* |a - b| <= (K + 4) 2^-24 S + 2^-23 |b|, S = sum |w x| per element */
static int within(const float *a, const float *b, const double *s, size_t n, int k)
{
    int bad = 0;
    for (size_t i = 0; i < n; i++) {
        double bound = (k + 4) * ldexp(1.0, -24) * s[i] + ldexp(1.0, -23) * fabs(b[i]) + 1e-30;
        double f = fabs((double)a[i] - b[i]) / bound;
        g_worst = f > g_worst ? f : g_worst;
        bad += f > 1.0;
    }
    return bad;
}

static void conv_case(int ci, int co, int h, int w, int s, int leaky)
{
    int oh = (h + s - 1) / s, ow = (w + s - 1) / s;
    size_t n = (size_t)co * oh * ow, nx = (size_t)ci * h * w;
    float *x = rnd(nx, 1.0f), *wt = rnd((size_t)co * ci * 9, 0.1f), *b = rnd(co, 0.5f), *r = malloc(n * sizeof(float));
    float *dx = G(x, nx), *dw = G(wt, (size_t)co * ci * 9), *db = G(b, co), *dy = G(NULL, n);
    double *sum = calloc(n, sizeof(double));
    pn_rife_conv p = {ci, h, w, co, s, leaky};
    CHECK(g_ref->conv3x3(NULL, &p, r, x, wt, b) == 0 && g_cu->conv3x3(g_cu->backend, &p, dy, dx, dw, db) == 0, "conv");
    for (int c = 0; c < co; c++)
        for (int oy = 0; oy < oh; oy++)
            for (int ox = 0; ox < ow; ox++) {
                double acc = fabs(b[c]);
                for (int k = 0; k < ci; k++)
                    for (int ky = 0; ky < 3; ky++)
                        for (int kx = 0; kx < 3; kx++) {
                            int iy = oy * s - 1 + ky, ix = ox * s - 1 + kx;
                            if (iy >= 0 && iy < h && ix >= 0 && ix < w)
                                acc += fabs((double)wt[((c * ci + k) * 3 + ky) * 3 + kx] * x[((size_t)k * h + iy) * w + ix]);
                        }
                sum[((size_t)c * oh + oy) * ow + ox] = acc;
            }
    float *g = H(dy, n);
    CHECK(within(g, r, sum, n, ci * 9) == 0, "conv %d->%d %dx%d s%d%s", ci, co, h, w, s, leaky ? " leaky" : "");
    F(dx), F(dw), F(db), F(dy), free(x), free(wt), free(b), free(r), free(g), free(sum);
}

static void convt_case(int ci, int co, int h, int w)
{
    size_t n = (size_t)co * 4 * h * w, nx = (size_t)ci * h * w;
    float *x = rnd(nx, 1.0f), *wt = rnd((size_t)ci * co * 16, 0.1f), *b = rnd(co, 0.5f), *r = malloc(n * sizeof(float));
    float *dx = G(x, nx), *dw = G(wt, (size_t)ci * co * 16), *db = G(b, co), *dy = G(NULL, n);
    double *sum = calloc(n, sizeof(double));
    pn_rife_convt p = {ci, h, w, co};
    CHECK(g_ref->convt4x4s2(NULL, &p, r, x, wt, b) == 0 && g_cu->convt4x4s2(g_cu->backend, &p, dy, dx, dw, db) == 0,
          "convt");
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
                                sum[((size_t)c * 2 * h + oy) * 2 * w + ox] +=
                                    fabs((double)wt[((k * co + c) * 4 + ky) * 4 + kx] * x[((size_t)k * h + iy) * w + ix]);
                        }
    float *g = H(dy, n);
    CHECK(within(g, r, sum, n, ci) == 0, "convt %d->%d %dx%d", ci, co, h, w);
    /* the second call reuses the kept transposed weight */
    CHECK(g_cu->convt4x4s2(g_cu->backend, &p, dy, dx, dw, db) == 0, "convt again");
    float *g2 = H(dy, n);
    CHECK(memcmp(g, g2, n * sizeof(float)) == 0, "convt with the kept weight differs");
    F(dx), F(dw), F(db), F(dy), free(x), free(wt), free(b), free(r), free(g), free(g2), free(sum);
}

/* RGB8 frames in and out on the die (from_rgb8 / to_rgb8) = rife_model.c's host conversions, bit for bit:
 * random bytes in; floats around every level k / 255 (one ulp either side, half-way) and outside 0 .. 1 out. */
static void rgb8_case(int h, int w)
{
    const size_t hw = (size_t)h * w, n = 3 * hw;
    unsigned char *rgb = malloc(n), *got = malloc(n), *want8 = malloc(n);
    float *want = malloc(n * sizeof(float)), *x = rnd(n, 0.6f);
    for (size_t i = 0; i < n; i++) {
        rgb[i] = (unsigned char)(frand() * 128.0f + 128.0f);
        x[i] += 0.5f;
    }
    for (size_t i = 0; i + 4 <= n && i < 256 * 4; i += 4) {
        const float k = (float)(i / 4) / 255.0f, half = ((float)(i / 4) + 0.5f) / 255.0f;
        x[i] = k, x[i + 1] = nextafterf(k, 2.0f), x[i + 2] = nextafterf(k, -1.0f), x[i + 3] = half;
    }
    for (size_t p = 0; p < hw; p++)
        for (int c = 0; c < 3; c++) {
            want[(size_t)c * hw + p] = (float)rgb[3 * p + (size_t)c] / 255.0f;
            const float v = x[(size_t)c * hw + p] * 255.0f + 0.5f;
            want8[3 * p + (size_t)c] = v <= 0.0f ? 0 : v >= 255.0f ? 255 : (unsigned char)v;
        }
    float *d = G(NULL, n), *dx = G(x, n);
    CHECK(g_cu->from_rgb8 && g_cu->from_rgb8(g_cu->backend, d, rgb, hw) == 0, "from_rgb8");
    same("rgb8 in", d, want, n);
    CHECK(g_cu->to_rgb8 && g_cu->to_rgb8(g_cu->backend, got, dx, hw) == 0, "to_rgb8");
    size_t bad = 0;
    for (size_t i = 0; i < n; i++)
        bad += got[i] != want8[i];
    CHECK(bad == 0, "rgb8 out %dx%d: %zu of %zu bytes differ", w, h, bad, n);
    if (!bad)
        printf("ok   rgb8 out %dx%d %*s %zu bytes identical\n", w, h, 16, "", n);
    F(d), F(dx), free(rgb), free(got), free(want8), free(want), free(x);
}

/* the whole net: random weights, cuda vs the reference; then the 1024x576 time */
static void net_case(int h, int w, int check)
{
    pn_rife_tensor_spec spec[PN_RIFE_TENSORS];
    pn_rife_expected(spec);
    float *t[PN_RIFE_TENSORS], *dt[PN_RIFE_TENSORS];
    for (int i = 0; i < PN_RIFE_TENSORS; i++) {
        size_t n = (size_t)pn_rife_numel(&spec[i]);
        t[i] = rnd(n, 0.05f);
        dt[i] = G(t[i], n);
    }
    size_t ni = (size_t)3 * h * w;
    float *a = rnd(ni, 0.5f), *b = rnd(ni, 0.5f), *oref = malloc(ni * sizeof(float));
    for (size_t i = 0; i < ni; i++)
        a[i] += 0.5f, b[i] += 0.5f;
    float *da = G(a, ni), *db = G(b, ni), *dout = G(NULL, ni);
    char err[128];
    pn_rife_net *nc = pn_rife_net_new(g_cu, (const float *const *)dt, h, w, 64, 1.0f, err, sizeof(err));
    CHECK(nc != NULL, "cuda net: %s", err);
    if (nc) {
        CHECK(pn_rife_net_set_image(nc, 0, da) == 0 && pn_rife_net_set_image(nc, 1, db) == 0, "cuda images");
        double best = 1e9, ts[9];
        const int reps = check ? 1 : 9;
        for (int k = 0; k < reps; k++) {
            pn_rife_ops_cuda_sync(g_cu);
            double t0 = now();
            CHECK(pn_rife_net_interp(nc, 0.5f, dout, NULL, NULL) == 0, "cuda interp");
            pn_rife_ops_cuda_sync(g_cu);
            ts[k] = now() - t0;
            best = fmin(best, ts[k]);
        }
        if (check) {
            pn_rife_net *nr = pn_rife_net_new(g_ref, (const float *const *)t, h, w, 64, 1.0f, err, sizeof(err));
            pn_rife_net_set_image(nr, 0, a);
            pn_rife_net_set_image(nr, 1, b);
            pn_rife_net_interp(nr, 0.5f, oref, NULL, NULL);
            pn_rife_net_free(nr);
            float *g = H(dout, ni);
            double m = 0.0;
            for (size_t i = 0; i < ni; i++)
                m = fmax(m, fabs((double)g[i] - oref[i]));
            CHECK(m <= 1e-4, "net %dx%d: cuda vs reference max |delta| %g", w, h, m);
            printf("net %dx%d: cuda vs reference max |delta| %.3g\n", w, h, m);
            free(g);
        } else {
            /* where an in-between's wall time goes besides the net: the f32 frame back over PCIe and the host's
             * round to RGB8, against the round on the die and an RGB8 download (to_rgb8, what pn_interp_frames
             * uses on a die) */
            qsort(ts, (size_t)reps, sizeof(ts[0]), cmp_double);
            float *host = malloc(ni * sizeof(float));
            uint8_t *rgb = malloc(ni);
            double dl = 1e9, rd = 1e9, u8 = 1e9;
            for (int k = 0; host && rgb && k < 5; k++) {
                double t0 = now();
                g_cu->download(g_cu->backend, host, dout, ni);
                dl = fmin(dl, now() - t0);
                t0 = now();
                for (size_t p = 0; p < ni; p++) {
                    const float v = host[p] * 255.0f + 0.5f;
                    rgb[p] = v <= 0.0f ? 0 : v >= 255.0f ? 255 : (uint8_t)v;
                }
                rd = fmin(rd, now() - t0);
                t0 = now();
                g_cu->to_rgb8(g_cu->backend, rgb, dout, (size_t)h * w);
                u8 = fmin(u8, now() - t0);
            }
            printf("net %dx%d: interp best %.4f p50 %.4f s; f32 download %.4f s + host round %.4f s, or rgb8 on "
                   "the die %.4f s (rgb[0] %u)\n", w, h, best, ts[reps / 2], dl, rd, u8, rgb ? rgb[0] : 0u);
            printf("@assay metric step=0 rife_k80_inbetween_%dx%d_s=%.4f interp_p50_s=%.4f download_f32_s=%.4f "
                   "host_round_s=%.4f rgb8_out_s=%.4f\n", w, h, best, ts[reps / 2], dl, rd, u8);
            free(host);
            free(rgb);
        }
        pn_rife_net_free(nc);
    }
    for (int i = 0; i < PN_RIFE_TENSORS; i++)
        F(dt[i]), free(t[i]);
    F(da), F(db), F(dout), free(a), free(b), free(oref);
}

int main(int argc, char **argv)
{
    int quick = argc > 1 && !strcmp(argv[1], "quick");
    char err[160];
    g_ref = pn_rife_ops_cpu();
    g_cu = pn_rife_ops_cuda_new(0, err, sizeof(err));
    if (!g_cu) {
        printf("FAIL test_rife_ops_cuda: %s\n", err);
        return 1;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    resize_case(13, 9, 16, 36, 64, 4.0f);
    resize_case(3, 72, 130, 41, 137, 0.5f);
    warp_case(3, 48, 80);
    element_case(8, 24, 40);
    pad_crop_case(3, 50, 70, 64, 128);
    rgb8_case(37, 50);
    conv_case(3, 16, 37, 50, 2, 1);      /* Head cnn0 */
    conv_case(32, 32, 33, 41, 1, 0);     /* odd sides */
    convt_case(16, 4, 30, 40);           /* Head cnn3 */
    convt_case(32, 52, 24, 33);          /* block 4 lastconv, odd */
    net_case(256, 448, 1);
    if (!quick) {
        resize_case(13, 36, 64, 576, 1024, 16.0f);   /* block 0 up */
        resize_case(28, 576, 1024, 36, 64, 1.0f);    /* block 0 down */
        warp_case(4, 576, 1024);
        element_case(52, 144, 256);                  /* lastconv output, block 4 */
        element_case(3, 576, 1024);                  /* the final blend */
        pad_crop_case(3, 540, 960, 576, 1024);
        rgb8_case(576, 1024);
        conv_case(15, 96, 36, 64, 2, 1);             /* block 0 conv0.0 */
        conv_case(192, 192, 9, 16, 1, 0);            /* block 0 ResConv */
        conv_case(28, 16, 576, 1024, 2, 1);          /* block 4 conv0.0 at 1024x576 */
        convt_case(192, 52, 9, 16);                  /* block 0 lastconv */
        net_case(576, 1024, 0);
    }
    printf("worst fraction of the error bound: %.3f\n", g_worst);
    pn_rife_ops_cuda_free(g_cu);
    printf("%s test_rife_ops_cuda (%d failures)\n", g_fail ? "FAIL" : "ok", g_fail);
    return g_fail ? 1 : 0;
}
