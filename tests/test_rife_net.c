/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_rife_net.c
 * @brief  Plumbing checks of the RIFE forward (src/models/rife.c) on the C reference ops.
 *
 * With every weight zero, each block's output is its lastconv bias: flow bias d_i at 1/s_i becomes
 * d_i * s_i px after the up-resize, so chosen biases give an exact total flow (residual add across
 * blocks) and the last block's mask logit (mask replaced, not summed). The output is then an exact
 * blend of shifted inputs. Also: slot shift == fresh load, scale 0.5 padding, bad arguments.
 * Red-proof: tests/rife_net_mutants.sh.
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

#include "src/models/rife.h"
#include "src/models/rife_arch.h"

static int g_fail;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); \
    printf("\n"); g_fail++; } } while (0)

static uint32_t g_rng = 777u;
static float frand(void)
{
    g_rng = g_rng * 1664525u + 1013904223u;
    return (float)((g_rng >> 8) & 0xffff) / 65536.0f;
}

static float *g_t[PN_RIFE_TENSORS];
static pn_rife_tensor_spec g_spec[PN_RIFE_TENSORS];

static void weights(int random)
{
    pn_rife_expected(g_spec);
    for (int i = 0; i < PN_RIFE_TENSORS; i++) {
        size_t n = (size_t)pn_rife_numel(&g_spec[i]);
        free(g_t[i]);
        g_t[i] = calloc(n, sizeof(float));
        if (random)
            for (size_t j = 0; j < n; j++)
                g_t[i][j] = (frand() - 0.5f) * 0.1f;
    }
}

/* lastconv bias of block b: out channel k of the PixelShuffle comes from ConvTranspose channels 4k..4k+3 */
static void set_out_bias(int b, int ch, float v)
{
    float *bias = g_t[8 + 30 * b + 29];
    for (int q = 0; q < 4; q++)
        bias[4 * ch + q] = v;
}

static float *image(int h, int w)
{
    float *p = malloc((size_t)3 * h * w * sizeof(float));
    for (int i = 0; i < 3 * h * w; i++)
        p[i] = frand();
    return p;
}

typedef struct { float flow0x[PN_RIFE_BLOCKS], mask[PN_RIFE_BLOCKS]; int calls; } stages;
static void on_stage(int b, const float *flow, const float *mask, int hp, int wp, void *u)
{
    stages *s = u;
    s->flow0x[b] = flow[(size_t)(hp / 2) * wp + wp / 2];
    s->mask[b] = mask[(size_t)(hp / 2) * wp + wp / 2];
    s->calls++;
}

static void test_closed_form(float scale)
{
    enum { H = 70, W = 130 };
    weights(0);
    const float sl[PN_RIFE_BLOCKS] = {16, 8, 4, 2, 1};
    float s0 = sl[0] / scale, s2 = sl[2] / scale;
    set_out_bias(0, 0, 1.0f / s0);  /* block 0: img0 flow x = 1 px */
    set_out_bias(2, 0, 1.0f / s2);  /* block 2: + 1 px */
    set_out_bias(0, 4, 5.0f);       /* block 0 mask logit 5; blocks 1-3 replace it with 0, block 4 with 1 */
    set_out_bias(4, 4, 1.0f);
    char err[128];
    pn_rife_net *n = pn_rife_net_new(pn_rife_ops_cpu(), (const float *const *)g_t, H, W, 64, scale, err, sizeof(err));
    CHECK(n != NULL, "net: %s", err);
    if (!n)
        return;
    int hp, wp;
    pn_rife_net_padded(n, &hp, &wp);
    int pad = scale < 1.0f ? 128 : 64;
    CHECK(hp == (H + pad - 1) / pad * pad && wp == (W + pad - 1) / pad * pad, "padded %dx%d", hp, wp);
    float *a = image(H, W), *b = image(H, W), *out = malloc((size_t)3 * H * W * sizeof(float));
    stages st = {0};
    CHECK(pn_rife_net_set_image(n, 0, a) == 0 && pn_rife_net_set_image(n, 1, b) == 0, "set_image");
    CHECK(pn_rife_net_interp(n, 0.5f, out, on_stage, &st) == 0, "interp");
    CHECK(st.calls == PN_RIFE_BLOCKS, "stage calls %d", st.calls);
    const float want_flow[PN_RIFE_BLOCKS] = {1, 1, 2, 2, 2}, want_mask[PN_RIFE_BLOCKS] = {5, 0, 0, 0, 1};
    for (int i = 0; i < PN_RIFE_BLOCKS; i++)
        CHECK(st.flow0x[i] == want_flow[i] && st.mask[i] == want_mask[i], "scale %g block %d flow %g mask %g",
              (double)scale, i, (double)st.flow0x[i], (double)st.mask[i]);
    float sg = 1.0f / (1.0f + expf(-1.0f)), rg = 1.0f - sg;
    int bad = 0;
    for (int c = 0; c < 3; c++)
        for (int i = 0; i < H; i++)
            for (int j = 0; j < W; j++) {
                float a2 = j + 2 < W ? a[(c * H + i) * W + j + 2] : 0.0f;  /* zero pad right of W */
                float pa = a2 * sg, pb = b[(c * H + i) * W + j] * rg, want = pa + pb;
                bad += out[(c * H + i) * W + j] != want;
            }
    CHECK(bad == 0, "scale %g: %d output pixels off", (double)scale, bad);
    free(a), free(b), free(out);
    pn_rife_net_free(n);
}

static void test_shift(void)
{
    enum { H = 64, W = 64 };
    weights(1);
    char err[128];
    pn_rife_net *n = pn_rife_net_new(pn_rife_ops_cpu(), (const float *const *)g_t, H, W, 64, 1.0f, err, sizeof(err));
    pn_rife_net *m = pn_rife_net_new(pn_rife_ops_cpu(), (const float *const *)g_t, H, W, 64, 1.0f, err, sizeof(err));
    CHECK(n && m, "nets: %s", err);
    if (!n || !m)
        return;
    float *a = image(H, W), *b = image(H, W), *c = image(H, W);
    float *o1 = malloc(3 * H * W * sizeof(float)), *o2 = malloc(3 * H * W * sizeof(float));
    pn_rife_net_set_image(n, 0, a);
    pn_rife_net_set_image(n, 1, b);
    pn_rife_net_interp(n, 0.25f, o1, NULL, NULL);
    pn_rife_net_shift(n);
    pn_rife_net_set_image(n, 1, c);
    CHECK(pn_rife_net_interp(n, 0.75f, o1, NULL, NULL) == 0, "interp after shift");
    pn_rife_net_set_image(m, 0, b);
    pn_rife_net_set_image(m, 1, c);
    pn_rife_net_interp(m, 0.75f, o2, NULL, NULL);
    CHECK(memcmp(o1, o2, 3 * H * W * sizeof(float)) == 0, "shift != fresh load");
    int finite = 1, moved = 0;
    for (int i = 0; i < 3 * H * W; i++) {
        finite &= isfinite(o1[i]);
        moved |= o1[i] != (b[i] + c[i]) * 0.5f;
    }
    CHECK(finite && moved, "random weights: finite %d, differs from the plain mean %d", finite, moved);
    pn_rife_net_interp(m, 0.25f, o2, NULL, NULL);
    CHECK(memcmp(o1, o2, 3 * H * W * sizeof(float)) != 0, "t has no effect");
    CHECK(pn_rife_net_interp(m, 1.0f, o2, NULL, NULL) == -1 && pn_rife_net_interp(m, 0.0f, o2, NULL, NULL) == -1,
          "t outside (0, 1) refused");
    free(a), free(b), free(c), free(o1), free(o2);
    pn_rife_net_free(n);
    pn_rife_net_free(m);
}

int main(void)
{
    test_closed_form(1.0f);
    test_closed_form(0.5f);
    test_shift();
    char err[128] = "";
    CHECK(pn_rife_net_new(pn_rife_ops_cpu(), (const float *const *)g_t, 64, 64, 64, 0.7f, err, sizeof(err)) == NULL &&
          err[0], "scale 0.7 refused");
    float *keep = g_t[57];
    g_t[57] = NULL;
    CHECK(pn_rife_net_new(pn_rife_ops_cpu(), (const float *const *)g_t, 64, 64, 64, 1.0f, err, sizeof(err)) == NULL,
          "missing tensor refused");
    g_t[57] = keep;
    for (int i = 0; i < PN_RIFE_TENSORS; i++)
        free(g_t[i]);
    printf("%s test_rife_net (%d failures)\n", g_fail ? "FAIL" : "ok", g_fail);
    return g_fail ? 1 : 0;
}
