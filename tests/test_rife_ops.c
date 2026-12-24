/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_rife_ops.c
 * @brief  Closed-form and naive-loop checks of the RIFE C reference ops (src/models/rife_ops_cpu.c).
 *
 * Exact cases (identity and box kernels, single-pixel ConvTranspose, index maps, ramps through
 * resize and warp, mask 0 blends) compare with ==; random cases compare with double-precision
 * naive loops at 1e-5 relative. Red-proof: tests/rife_ops_mutants.sh.
 *
 * @status None
 * @issues None
 * @todo   None
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "src/models/rife.h"

static int g_fail;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); \
    printf("\n"); g_fail++; } } while (0)

static uint32_t g_rng = 12345u;
static float frand(void)
{
    g_rng = g_rng * 1664525u + 1013904223u;
    return (float)((g_rng >> 8) & 0xffff) / 32768.0f - 1.0f;
}
static float *rnd(size_t n)
{
    float *p = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++)
        p[i] = frand();
    return p;
}
static int close_rel(double got, double want) { return fabs(got - want) <= 1e-5 * (1.0 + fabs(want)); }

static void test_conv_exact(const pn_rife_ops *o)
{
    enum { C = 2, H = 5, W = 6 };
    float x[C * H * W], y[C * H * W], wt[C * C * 9] = {0}, bias[C] = {0.5f, -1.0f};
    for (int i = 0; i < C * H * W; i++)
        x[i] = (float)(i % 7) - 3.0f;
    for (int c = 0; c < C; c++)
        wt[(c * C + c) * 9 + 4] = 1.0f;  /* identity: centre tap of the same channel */
    pn_rife_conv p = {C, H, W, C, 1, 0};
    CHECK(o->conv3x3(NULL, &p, y, x, wt, bias) == 0, "conv identity");
    for (int c = 0; c < C; c++)
        for (int i = 0; i < H * W; i++)
            CHECK(y[c * H * W + i] == x[c * H * W + i] + bias[c], "identity c%d i%d", c, i);
    p.leaky = 1;
    o->conv3x3(NULL, &p, y, x, wt, bias);
    for (int i = 0; i < C * H * W; i++) {
        float v = x[i] + bias[i / (H * W)];
        CHECK(y[i] == (v < 0 ? v * 0.2f : v), "leaky %d", i);
    }
    /* box kernel on ones: 4 at corners, 6 on edges, 9 inside (zero padding) */
    float ones[H * W], box[9], yb[H * W];
    for (int i = 0; i < H * W; i++)
        ones[i] = 1.0f;
    for (int i = 0; i < 9; i++)
        box[i] = 1.0f;
    pn_rife_conv pb = {1, H, W, 1, 1, 0};
    o->conv3x3(NULL, &pb, yb, ones, box, NULL);
    for (int i = 0; i < H; i++)
        for (int j = 0; j < W; j++) {
            int n = (i > 0 && i < H - 1 ? 3 : 2) * (j > 0 && j < W - 1 ? 3 : 2);
            CHECK(yb[i * W + j] == (float)n, "box %d,%d = %g", i, j, yb[i * W + j]);
        }
    /* stride 2, identity: picks the even pixels; odd sides round up */
    float ys[3 * 3];
    pn_rife_conv p2 = {1, H, W, 1, 2, 0};
    float id[9] = {0, 0, 0, 0, 1, 0, 0, 0, 0};
    CHECK(o->conv3x3(NULL, &p2, ys, x, id, NULL) == 0, "conv s2");
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            CHECK(ys[i * 3 + j] == x[(2 * i) * W + 2 * j], "s2 %d,%d", i, j);
    pn_rife_conv bad = {1, H, W, 1, 3, 0};
    CHECK(o->conv3x3(NULL, &bad, ys, x, id, NULL) == -1, "stride 3 refused");
}

static void test_conv_random(const pn_rife_ops *o, int ci, int co, int h, int w, int s)
{
    int oh = (h + s - 1) / s, ow = (w + s - 1) / s;
    float *x = rnd((size_t)ci * h * w), *wt = rnd((size_t)co * ci * 9), *b = rnd(co);
    float *y = malloc((size_t)co * oh * ow * sizeof(float));
    pn_rife_conv p = {ci, h, w, co, s, 0};
    CHECK(o->conv3x3(NULL, &p, y, x, wt, b) == 0, "conv random");
    int bad = 0;
    for (int c = 0; c < co; c++)
        for (int oy = 0; oy < oh; oy++)
            for (int ox = 0; ox < ow; ox++) {
                double acc = b[c];
                for (int k = 0; k < ci; k++)
                    for (int ky = 0; ky < 3; ky++)
                        for (int kx = 0; kx < 3; kx++) {
                            int iy = oy * s - 1 + ky, ix = ox * s - 1 + kx;
                            if (iy >= 0 && iy < h && ix >= 0 && ix < w)
                                acc += (double)wt[((c * ci + k) * 3 + ky) * 3 + kx] * x[(k * h + iy) * w + ix];
                        }
                bad += !close_rel(y[(c * oh + oy) * ow + ox], acc);
            }
    CHECK(bad == 0, "conv %dx%d s%d ci%d co%d: %d off", h, w, s, ci, co, bad);
    free(x), free(wt), free(b), free(y);
}

static void test_convt(const pn_rife_ops *o)
{
    /* one input pixel = 1 at (iy, ix): output = weight placed at (2 iy - 1 + ky, 2 ix - 1 + kx) */
    enum { H = 3, W = 4, CO = 2 };
    float x[H * W] = {0}, wt[CO * 16], y[CO * 4 * H * W];
    for (int i = 0; i < CO * 16; i++)
        wt[i] = (float)(i + 1);
    x[1 * W + 2] = 1.0f;
    pn_rife_convt p = {1, H, W, CO};
    CHECK(o->convt4x4s2(NULL, &p, y, x, wt, NULL) == 0, "convt");
    for (int c = 0; c < CO; c++)
        for (int oy = 0; oy < 2 * H; oy++)
            for (int ox = 0; ox < 2 * W; ox++) {
                int ky = oy - (2 * 1 - 1), kx = ox - (2 * 2 - 1);
                float want = (ky >= 0 && ky < 4 && kx >= 0 && kx < 4) ? wt[c * 16 + ky * 4 + kx] : 0.0f;
                CHECK(y[(c * 2 * H + oy) * 2 * W + ox] == want, "convt c%d %d,%d", c, oy, ox);
            }
    /* random vs naive scatter */
    int ci = 5, co = 3, h = 6, w = 7;
    float *xr = rnd((size_t)ci * h * w), *wr = rnd((size_t)ci * co * 16), *br = rnd(co);
    float *yr = malloc((size_t)co * 4 * h * w * sizeof(float));
    double *ref = calloc((size_t)co * 4 * h * w, sizeof(double));
    pn_rife_convt pr = {ci, h, w, co};
    o->convt4x4s2(NULL, &pr, yr, xr, wr, br);
    for (int k = 0; k < ci; k++)
        for (int c = 0; c < co; c++)
            for (int iy = 0; iy < h; iy++)
                for (int ix = 0; ix < w; ix++)
                    for (int ky = 0; ky < 4; ky++)
                        for (int kx = 0; kx < 4; kx++) {
                            int oy = 2 * iy - 1 + ky, ox = 2 * ix - 1 + kx;
                            if (oy >= 0 && oy < 2 * h && ox >= 0 && ox < 2 * w)
                                ref[(c * 2 * h + oy) * 2 * w + ox] +=
                                    (double)wr[((k * co + c) * 4 + ky) * 4 + kx] * xr[(k * h + iy) * w + ix];
                        }
    int bad = 0;
    for (int i = 0; i < co * 4 * h * w; i++)
        bad += !close_rel(yr[i], ref[i] + br[i / (4 * h * w)]);
    CHECK(bad == 0, "convt random: %d off", bad);
    free(xr), free(wr), free(br), free(yr), free(ref);
}

static void test_elementwise(const pn_rife_ops *o)
{
    float conv[6] = {1, -2, 3, -4, 0.5f, -0.5f}, x[6] = {0.25f, 1, -1, 2, -3, 0}, beta[2] = {2, -1}, y[6];
    CHECK(o->resconv(NULL, y, conv, x, beta, 2, 3) == 0, "resconv");
    for (int i = 0; i < 6; i++) {
        float v = conv[i] * beta[i / 3] + x[i];
        CHECK(y[i] == (v < 0 ? v * 0.2f : v), "resconv %d", i);
    }
    /* pixel shuffle: y[k][2i+a][2j+b] = x[4k+2a+b][i][j] */
    enum { C = 2, H = 2, W = 3 };
    float xs[4 * C * H * W], ys[C * 4 * H * W];
    for (int i = 0; i < 4 * C * H * W; i++)
        xs[i] = (float)i;
    CHECK(o->pixel_shuffle2(NULL, ys, xs, C, H, W) == 0, "shuffle");
    for (int k = 0; k < C; k++)
        for (int oy = 0; oy < 2 * H; oy++)
            for (int ox = 0; ox < 2 * W; ox++)
                CHECK(ys[(k * 2 * H + oy) * 2 * W + ox] == xs[((4 * k + 2 * (oy & 1) + (ox & 1)) * H + oy / 2) * W + ox / 2],
                      "shuffle %d %d %d", k, oy, ox);
    float a[4] = {1, 2, 3, 4}, b[4] = {3, 6, -3, 5}, m[2] = {0, 0}, out[4];
    CHECK(o->blend(NULL, out, a, b, m, 2, 2) == 0, "blend");
    for (int i = 0; i < 4; i++)
        CHECK(out[i] == (a[i] + b[i]) * 0.5f, "blend mask 0 %d", i);
    float big[2] = {40, -40};
    o->blend(NULL, out, a, b, big, 2, 2);
    CHECK(out[0] == a[0] && out[1] == b[1] && out[2] == a[2] && out[3] == b[3], "blend saturates");
    float ax[3] = {1, 2, 3}, ay[3] = {1, -1, 0.5f};
    o->axpy(NULL, ax, ay, 2.0f, 3);
    CHECK(ax[0] == 3 && ax[1] == 0 && ax[2] == 4, "axpy");
    float pin[2 * 2 * 3], pout[2 * 4 * 5], back[2 * 2 * 3];
    for (int i = 0; i < 12; i++)
        pin[i] = (float)(i + 1);
    CHECK(o->pad(NULL, pout, pin, 2, 2, 3, 4, 5) == 0, "pad");
    for (int c = 0; c < 2; c++)
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 5; j++)
                CHECK(pout[(c * 4 + i) * 5 + j] == (i < 2 && j < 3 ? pin[(c * 2 + i) * 3 + j] : 0.0f), "pad %d", j);
    CHECK(o->crop(NULL, back, pout, 2, 2, 3, 4, 5) == 0, "crop");
    for (int i = 0; i < 12; i++)
        CHECK(back[i] == pin[i], "crop %d", i);
}

static void test_resize(const pn_rife_ops *o)
{
    enum { H = 4, W = 8 };
    float x[H * W], y[2 * H * 2 * W];
    for (int i = 0; i < H; i++)
        for (int j = 0; j < W; j++)
            x[i * W + j] = (float)j;
    /* down 2x: sample at 2 o + 0.5 -> the mean of the pair */
    CHECK(o->resize(NULL, y, x, 1, H, W, H / 2, W / 2, 1.0f) == 0, "resize down");
    for (int i = 0; i < H / 2; i++)
        for (int j = 0; j < W / 2; j++)
            CHECK(y[i * (W / 2) + j] == 2.0f * j + 0.5f, "down %d,%d = %g", i, j, y[i * (W / 2) + j]);
    /* up 2x with mul 2: source o / 2 - 0.25, clamped at both ends */
    o->resize(NULL, y, x, 1, H, W, 2 * H, 2 * W, 2.0f);
    for (int i = 0; i < 2 * H; i++)
        for (int j = 0; j < 2 * W; j++) {
            float s = j * 0.5f - 0.25f;
            s = s < 0 ? 0 : (s > W - 1 ? W - 1 : s);
            CHECK(y[i * 2 * W + j] == 2.0f * s, "up %d,%d = %g want %g", i, j, y[i * 2 * W + j], 2.0f * s);
        }
}

static void test_warp(const pn_rife_ops *o)
{
    enum { H = 3, W = 5 };
    float x[2 * H * W], y[2 * H * W], f[2 * H * W];
    for (int c = 0; c < 2; c++)
        for (int i = 0; i < H; i++)
            for (int j = 0; j < W; j++)
                x[(c * H + i) * W + j] = (float)(10 * i + j + 100 * c);
    /* +1 px in x: y[i][j] = x[i][min(j + 1, W - 1)] (border) */
    for (int i = 0; i < H * W; i++)
        f[i] = 1.0f, f[H * W + i] = 0.0f;
    CHECK(o->warp(NULL, y, x, f, 2, H, W) == 0, "warp");
    for (int c = 0; c < 2; c++)
        for (int i = 0; i < H; i++)
            for (int j = 0; j < W; j++)
                CHECK(y[(c * H + i) * W + j] == x[(c * H + i) * W + (j + 1 < W ? j + 1 : W - 1)], "shift %d,%d", i, j);
    /* half pixel in x and y on a plane: 10 (i + .5) + j + .5, clamped by the border */
    for (int i = 0; i < H * W; i++)
        f[i] = 0.5f, f[H * W + i] = 0.5f;
    o->warp(NULL, y, x, f, 1, H, W);
    for (int i = 0; i < H; i++)
        for (int j = 0; j < W; j++) {
            float sx = j + 0.5f > W - 1 ? W - 1 : j + 0.5f, sy = i + 0.5f > H - 1 ? H - 1 : i + 0.5f;
            CHECK(fabsf(y[i * W + j] - (10.0f * sy + sx)) < 1e-5f, "half %d,%d = %g", i, j, y[i * W + j]);
        }
    /* far negative flow reads the first column / row */
    for (int i = 0; i < H * W; i++)
        f[i] = -50.0f, f[H * W + i] = -50.0f;
    o->warp(NULL, y, x, f, 1, H, W);
    for (int i = 0; i < H * W; i++)
        CHECK(y[i] == x[0], "border low %d", i);
}

int main(void)
{
    const pn_rife_ops *o = pn_rife_ops_cpu();
    test_conv_exact(o);
    test_conv_random(o, 3, 4, 9, 11, 1);
    test_conv_random(o, 5, 2, 10, 7, 2);
    test_conv_random(o, 28, 16, 16, 12, 2);
    test_convt(o);
    test_elementwise(o);
    test_resize(o);
    test_warp(o);
    float z[4];
    CHECK(o->pixel_shuffle2(NULL, z, z, 1, 1, 1) == -1, "aliased shuffle refused");
    CHECK(o->pad(NULL, z, z, 1, 2, 2, 1, 1) == -1, "pad smaller refused");
    printf("%s test_rife_ops (%d failures)\n", g_fail ? "FAIL" : "ok", g_fail);
    return g_fail ? 1 : 0;
}
