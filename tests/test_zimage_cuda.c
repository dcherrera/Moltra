/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_zimage_cuda.c
 * @brief  Z-Image on one CUDA die vs the CPU: every DiT and VAE op of the CUDA tables against the
 *         CPU tables on the same inputs, then a tiny Z-Image (head dim 128, as the real model) stage
 *         by stage on the same Q8_0 weights: DiT forward, VAE decode (whole and row-chunked), VAE
 *         encode, the 8-step sample, image-to-image and inpaint (the init encoded on each backend), the CLI
 *         (text-to-image, --init, --mask); the die's memory after close; a coded file decoded on the die;
 *         the text encoder on the die (rows only, a lazy view) vs the CPU's: all layers, an early exit, chunks.
 *         pn_load on the die; pn_image_generate keeps the encoder there (PN_ZIMAGE_TE_RESIDENT=0 unloads it) and
 *         holds the die profile's size limit (ZA_RED=1, the die unloading it too, fails that test).
 *
 * @status None
 * @issues None
 * @todo   None
 *
 * Needs USE_CUDA=1 and one die; prints SKIP and passes on a build without CUDA. ZC_RED=N builds a red
 * mutation of the CUDA tables (the test must then fail).
 */
#define TZ_DIM 256
#define TZ_HEADS 2
#define TZ_HD 128
#define TZ_FFN 384
#define TZ_AXES_INIT { 32, 48, 48 }

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "lib/test.h"

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/diffusion/pn_dit_host.h"
#include "../src/diffusion/pn_dit_ops_cuda.h"
#include "../src/formats/gguf_encode.h"
#include "../src/formats/gguf_ingot.h"
#include "../src/image/png.h"
#include "../src/models/llama.h"
#include "../src/models/llama_view.h"
#include "../src/models/zimage.h"
#include "ingot/container/ingot_writer.h"
#include "zimage_tiny.h"

#define DIR "build/test_zimage_cuda"
#define ZPATH DIR "/tiny_zimage_hd128.gguf"

static tz_model TZ;
static const pn_dit_ops *CPU, *GPU;

static void fill(float *x, size_t n, unsigned s) {
    for (size_t i = 0; i < n; i++)
        x[i] = (float)((int)(tz_rng(&s) & 0xffff) - 32768) / 32768.0f;
}

/* max |a - b| / max |b| */
static double rel_err(const float *a, const float *b, size_t n) {
    double mx = 0, ref = 0;
    for (size_t i = 0; i < n; i++) {
        const double d = fabs((double)a[i] - b[i]);
        mx = d > mx || d != d ? d : mx;
        ref = fabs(b[i]) > ref ? fabs(b[i]) : ref;
    }
    return mx / (ref > 0 ? ref : 1);
}

static double psnr_u8(const uint8_t *a, const uint8_t *b, size_t n) {
    double se = 0;
    for (size_t i = 0; i < n; i++)
        se += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
    return se == 0 ? 999.0 : 10.0 * log10(255.0 * 255.0 / (se / (double)n));
}

/* ---- one op on both tables ---- */

typedef struct {
    pn_dit_buf *c, *g;
    size_t n;
} pair;

static pair mk(size_t n, const float *init) {
    pair p = { CPU->alloc(NULL, n), GPU->alloc(NULL, n), n };
    if (init && p.c && p.g) {
        CPU->upload(NULL, p.c, 0, init, n);
        GPU->upload(NULL, p.g, 0, init, n);
    }
    return p;
}

static pair mk_rand(size_t n, unsigned seed) {
    float *h = malloc(n * sizeof(float));
    fill(h, n, seed);
    pair p = mk(n, h);
    free(h);
    return p;
}

static void drop(pair p) {
    CPU->free_buf(NULL, p.c);
    GPU->free_buf(NULL, p.g);
}

/* rel err of the GPU buffer against the CPU one */
static double cmp(pair p, size_t n) {
    float *a = malloc(n * sizeof(float)), *b = malloc(n * sizeof(float));
    double e = 1e9;
    if (a && b && CPU->download(NULL, a, p.c, 0, n) == 0 && GPU->download(NULL, b, p.g, 0, n) == 0)
        e = rel_err(b, a, n);
    free(a), free(b);
    return e;
}

#define CHECK(what, p, n, bar)                                                   \
    do {                                                                         \
        const double e_ = cmp(p, n);                                             \
        printf("    %-28s rel err %.3g (bar %.0e)\n", what, e_, (double)(bar));  \
        ASSERT_TRUE(e_ <= (bar));                                                \
    } while (0)

/* A weight on both: the CPU's host copy and an uploaded copy of it. */
static void weights(pn_dit_weight *wc, pn_dit_weight *wg, pn_dit_wtype t, int out, int in, int bias, unsigned seed,
                    void **keep) {
    const size_t n = (size_t)out * in;
    float *f = malloc(n * sizeof(float)), *b = bias ? malloc((size_t)out * sizeof(float)) : NULL;
    fill(f, n, seed);
    if (b)
        fill(b, (size_t)out, seed + 1);
    void *data = f;
    if (t == PN_DIT_W_Q8_0) {
        data = malloc((size_t)out * (in / 32) * 34);
        for (int r = 0; r < out; r++)
            pn_encode_q8_0(f + (size_t)r * in, (uint8_t *)data + (size_t)r * (in / 32) * 34, (size_t)in);
        free(f);
    } else if (t == PN_DIT_W_BF16) {
        uint16_t *h = malloc(n * sizeof(uint16_t));
        for (size_t i = 0; i < n; i++)
            h[i] = tz_bf16(f[i]);
        free(f);
        data = h;
    }
    *wc = (pn_dit_weight){ t, out, in, data, b };
    *wg = *wc;
    ASSERT_INT_EQ(0, GPU->weight_upload(NULL, wg));
    keep[0] = data, keep[1] = b;
}

static void test_dit_ops(void) {
    enum { R = 300, D = 3840, H = 30, HD = 128 };
    const size_t n = (size_t)R * D;
    pair x = mk_rand(n, 1), y = mk_rand(n, 2), g = mk_rand(D, 3), mod = mk_rand(4 * D, 4);
    /* GEMMs: Q8_0 with bias over many rows, BF16 into a 1-row adaLN, F32 */
    pn_dit_wtype types[3] = { PN_DIT_W_Q8_0, PN_DIT_W_BF16, PN_DIT_W_F32 };
    for (int t = 0; t < 3; t++) {
        pn_dit_weight wc, wg;
        void *keep[2];
        const int out = t == 1 ? 4 * 256 : 384, in = t == 1 ? 256 : 1024, rows = t == 1 ? 1 : R;
        weights(&wc, &wg, types[t], out, in, 1, 10 + t, keep);
        pair a = mk_rand((size_t)rows * in, 20 + t), o = mk((size_t)rows * out, NULL);
        ASSERT_INT_EQ(0, CPU->gemm(NULL, o.c, a.c, &wc, rows));
        ASSERT_INT_EQ(0, GPU->gemm(NULL, o.g, a.g, &wg, rows));
        CHECK(t == 0 ? "gemm q8_0 + bias" : t == 1 ? "gemm bf16 1 row + bias" : "gemm f32 + bias", o, o.n, 2e-5);
        GPU->weight_free(NULL, &wg);
        free(keep[0]), free(keep[1]);
        drop(a), drop(o);
    }
    pair t1 = mk(n, NULL);
    ASSERT_INT_EQ(0, CPU->rms_norm(NULL, t1.c, x.c, g.c, R, D, 1e-5f));
    ASSERT_INT_EQ(0, GPU->rms_norm(NULL, t1.g, x.g, g.g, R, D, 1e-5f));
    CHECK("rms_norm", t1, n, 1e-5);
    ASSERT_INT_EQ(0, CPU->rms_norm(NULL, t1.c, t1.c, NULL, R, D, 1e-5f));
    ASSERT_INT_EQ(0, GPU->rms_norm(NULL, t1.g, t1.g, NULL, R, D, 1e-5f));
    CHECK("rms_norm in place, no gamma", t1, n, 1e-5);
    ASSERT_INT_EQ(0, CPU->layer_norm(NULL, t1.c, x.c, R, D, 1e-6f));
    ASSERT_INT_EQ(0, GPU->layer_norm(NULL, t1.g, x.g, R, D, 1e-6f));
    CHECK("layer_norm", t1, n, 1e-5);
    pair hg = mk_rand(HD, 5), hx = mk_rand(n, 6);
    ASSERT_INT_EQ(0, CPU->head_rms_norm(NULL, hx.c, hg.c, R, H, HD, 1e-5f));
    ASSERT_INT_EQ(0, GPU->head_rms_norm(NULL, hx.g, hg.g, R, H, HD, 1e-5f));
    CHECK("head_rms_norm", hx, n, 1e-5);
    ASSERT_INT_EQ(0, CPU->copy(NULL, t1.c, 0, x.c, 0, n));
    ASSERT_INT_EQ(0, GPU->copy(NULL, t1.g, 0, x.g, 0, n));
    ASSERT_INT_EQ(0, CPU->modulate(NULL, t1.c, mod.c, 2 * (size_t)D, NULL, 0, 1, R, D));
    ASSERT_INT_EQ(0, GPU->modulate(NULL, t1.g, mod.g, 2 * (size_t)D, NULL, 0, 1, R, D));
    CHECK("modulate (chunk 2)", t1, n, 1e-6);
    ASSERT_INT_EQ(0, CPU->gated_add(NULL, t1.c, y.c, mod.c, 3 * (size_t)D, 1, R, D));
    ASSERT_INT_EQ(0, GPU->gated_add(NULL, t1.g, y.g, mod.g, 3 * (size_t)D, 1, R, D));
    CHECK("gated_add tanh (chunk 3)", t1, n, 1e-6);
    ASSERT_INT_EQ(0, CPU->gated_add(NULL, t1.c, y.c, mod.c, (size_t)D, 0, R, D));
    ASSERT_INT_EQ(0, GPU->gated_add(NULL, t1.g, y.g, mod.g, (size_t)D, 0, R, D));
    CHECK("gated_add plain (chunk 1)", t1, n, 1e-6);
    ASSERT_INT_EQ(0, CPU->swiglu(NULL, t1.c, x.c, y.c, n));
    ASSERT_INT_EQ(0, GPU->swiglu(NULL, t1.g, x.g, y.g, n));
    CHECK("swiglu", t1, n, 1e-6);
    ASSERT_INT_EQ(0, CPU->silu(NULL, t1.c, n) | CPU->add(NULL, t1.c, x.c, n));
    ASSERT_INT_EQ(0, GPU->silu(NULL, t1.g, n) | GPU->add(NULL, t1.g, x.g, n));
    CHECK("silu, add", t1, n, 1e-6);
    /* RoPE from the 3-axis table, both layouts */
    int *pos = malloc((size_t)R * 3 * sizeof(int));
    for (int r = 0; r < R; r++)
        pos[r * 3] = r < 100 ? r + 1 : 101, pos[r * 3 + 1] = r < 100 ? 0 : (r - 100) / 20, pos[r * 3 + 2] = r % 20;
    float *ct = malloc((size_t)R * HD / 2 * sizeof(float)), *st = malloc((size_t)R * HD / 2 * sizeof(float));
    ASSERT_INT_EQ(0, pn_dit_rope_table_axes(pos, R, 3, TZ_AXES, 256.0, ct, st));
    pair cb = mk((size_t)R * HD / 2, ct), sb = mk((size_t)R * HD / 2, st);
    for (int lay = 0; lay < 2; lay++) {
        ASSERT_INT_EQ(0, CPU->copy(NULL, t1.c, 0, x.c, 0, n) | GPU->copy(NULL, t1.g, 0, x.g, 0, n));
        ASSERT_INT_EQ(0, CPU->rope(NULL, t1.c, cb.c, sb.c, R, H, HD, (pn_dit_rope_layout)lay));
        ASSERT_INT_EQ(0, GPU->rope(NULL, t1.g, cb.g, sb.g, R, H, HD, (pn_dit_rope_layout)lay));
        CHECK(lay ? "rope neox" : "rope interleaved", t1, n, 1e-6);
    }
    free(pos), free(ct), free(st);
    drop(cb), drop(sb), drop(hg), drop(hx), drop(t1), drop(x), drop(y), drop(g), drop(mod);
}

static void test_attention(void) {
    struct { int rq, rk, heads, kv, hd, masked; const char *what; } cs[] = {
        { 320, 320, 30, 30, 128, 0, "attn 30 x 128, full" },
        { 200, 200, 4, 2, 128, 1, "attn gqa 4/2 x 128, key mask" },
        { 256, 256, 1, 1, 512, 0, "attn 1 x 512 (VAE mid)" },
        { 96, 160, 2, 2, 64, 0, "attn cross 2 x 64" },
    };
    for (size_t i = 0; i < sizeof(cs) / sizeof(cs[0]); i++) {
        const size_t nq = (size_t)cs[i].rq * cs[i].heads * cs[i].hd, nk = (size_t)cs[i].rk * cs[i].kv * cs[i].hd;
        pair q = mk_rand(nq, 30 + (unsigned)i), k = mk_rand(nk, 40 + (unsigned)i), v = mk_rand(nk, 50 + (unsigned)i),
             o = mk(nq, NULL), m = { 0 };
        if (cs[i].masked) {
            float *mh = malloc((size_t)cs[i].rk * sizeof(float));
            for (int j = 0; j < cs[i].rk; j++)
                mh[j] = j % 7 == 3 || j >= cs[i].rk - 13 ? 0.0f : 1.0f;
            m = mk((size_t)cs[i].rk, mh);
            free(mh);
        }
        pn_dit_attn_shape sc = { cs[i].rq, cs[i].rk, cs[i].heads, cs[i].kv, cs[i].hd, -1, m.c, 0.0f }, sg = sc;
        sg.key_mask = m.g;
        ASSERT_INT_EQ(0, CPU->attn(NULL, o.c, q.c, k.c, v.c, &sc));
        ASSERT_INT_EQ(0, GPU->attn(NULL, o.g, q.g, k.g, v.g, &sg));
        CHECK(cs[i].what, o, nq, 2e-5);
        drop(q), drop(k), drop(v), drop(o);
        if (m.c)
            drop(m);
    }
}

static void test_vae_ops(void) {
    const zim_vae_ops *vc = zim_vae_ops_cpu(), *vg = zim_vae_ops_cuda();
    ASSERT_NOT_NULL(vg);
    enum { C = 128, HH = 32, WW = 40 };
    const size_t n = (size_t)C * HH * WW;
    pair x = mk_rand(n, 60), y = mk(4 * n, NULL), ga = mk_rand(C, 61), be = mk_rand(C, 62);
    for (int silu = 0; silu < 2; silu++) {
        ASSERT_INT_EQ(0, vc->group_norm(NULL, y.c, x.c, ga.c, be.c, C, (size_t)HH * WW, 32, 1e-6f, silu));
        ASSERT_INT_EQ(0, vg->group_norm(NULL, y.g, x.g, ga.g, be.g, C, (size_t)HH * WW, 32, 1e-6f, silu));
        CHECK(silu ? "group_norm + silu" : "group_norm", y, n, 1e-5);
    }
    ASSERT_INT_EQ(0, vc->upsample2x(NULL, y.c, x.c, C, HH, WW));
    ASSERT_INT_EQ(0, vg->upsample2x(NULL, y.g, x.g, C, HH, WW));
    CHECK("upsample2x", y, 4 * n, 0);
    ASSERT_INT_EQ(0, vc->transpose(NULL, y.c, x.c, C, HH * WW));
    ASSERT_INT_EQ(0, vg->transpose(NULL, y.g, x.g, C, HH * WW));
    CHECK("transpose", y, n, 0);
    /* convs: 3x3 same, 3x3 stride 2 with the encoder's (0, 1) padding, 1x1; whole and one output row per chunk */
    struct { int cin, cout, k, s, pt, pl, pb, pr; const char *what; } cv[] = {
        { 16, 32, 3, 1, 1, 1, 1, 1, "conv 3x3 s1" },
        { 32, 32, 3, 2, 0, 0, 1, 1, "conv 3x3 s2 pad (0,1)" },
        { 32, 16, 1, 1, 0, 0, 0, 0, "conv 1x1" },
    };
    for (int chunk = 0; chunk < 2; chunk++)
        for (size_t i = 0; i < sizeof(cv) / sizeof(cv[0]); i++) {
            pn_dit_weight wc, wg;
            void *keep[2];
            weights(&wc, &wg, PN_DIT_W_BF16, cv[i].cout, cv[i].cin * cv[i].k * cv[i].k, 1, 70 + (unsigned)i, keep);
            zim_vae_cpu_set_chunk_floats(0);
            zim_vae_cuda_set_chunk_floats(chunk ? 1 : 0);
            const int ho = (HH + cv[i].pt + cv[i].pb - cv[i].k) / cv[i].s + 1, wo = (WW + cv[i].pl + cv[i].pr - cv[i].k) / cv[i].s + 1;
            ASSERT_INT_EQ(0, vc->conv2d(NULL, y.c, x.c, &wc, cv[i].cin, HH, WW, cv[i].k, cv[i].s, cv[i].pt, cv[i].pl, cv[i].pb, cv[i].pr));
            ASSERT_INT_EQ(0, vg->conv2d(NULL, y.g, x.g, &wg, cv[i].cin, HH, WW, cv[i].k, cv[i].s, cv[i].pt, cv[i].pl, cv[i].pb, cv[i].pr));
            char what[64];
            snprintf(what, sizeof(what), "%s%s", cv[i].what, chunk ? " (row chunks)" : "");
            CHECK(what, y, (size_t)cv[i].cout * ho * wo, 2e-5);
            GPU->weight_free(NULL, &wg);
            free(keep[0]), free(keep[1]);
        }
    zim_vae_cuda_set_chunk_floats(0);
    drop(x), drop(y), drop(ga), drop(be);
}

/* ---- the tiny model, CPU q8 vs die q8 ---- */

static zim_model *open_gpu(void) { return zim_open_ops(ZPATH, 1, ZIM_TE_Q8_0, GPU, zim_vae_ops_cuda()); }

static void test_model_stages(void) {
    zim_model *c = zim_open_q8(ZPATH), *g = open_gpu();
    ASSERT_TRUE(c && g);
    if (!c || !g)
        return;
    ASSERT_INT_EQ(PN_DIT_W_Q8_0, (int)g->layers[0].q.type);
    ASSERT_INT_EQ(PN_DIT_W_F32, (int)g->vae.conv_in.type);   /* stored bf16, f32 on the die */
    ASSERT_TRUE(g->layers[0].q.data != c->layers[0].q.data);
    enum { LH = 16, LW = 24, NC = 9, NL = TZ_IN * LH * LW };
    float x[NL], cap[NC * TZ_CAP], a[NL], b[NL];
    fill(x, NL, 91), fill(cap, sizeof(cap) / 4, 92);
    const float sig[2] = { 0.954545f, 0.3f };
    for (int i = 0; i < 2; i++) {
        ASSERT_INT_EQ(0, zim_dit_forward(c, x, LH, LW, sig[i], cap, NC, a));
        ASSERT_INT_EQ(0, zim_dit_forward(g, x, LH, LW, sig[i], cap, NC, b));
        const double e = rel_err(b, a, NL);
        printf("    DiT forward sigma %.3f rel err %.3g\n", (double)sig[i], e);
        ASSERT_TRUE(e < 1e-4);
    }
    const size_t ni = (size_t)3 * 64 * LH * LW;
    float *ic = malloc(ni * 4), *ig = malloc(ni * 4), *lc = malloc(NL * 4), *lg = malloc(NL * 4);
    ASSERT_INT_EQ(0, zim_vae_decode(c, x, LH, LW, ic));
    ASSERT_INT_EQ(0, zim_vae_decode(g, x, LH, LW, ig));
    double e = rel_err(ig, ic, ni);
    printf("    VAE decode rel err %.3g\n", e);
    ASSERT_TRUE(e < 1e-4);
    zim_vae_cuda_set_chunk_floats(1);
    ASSERT_INT_EQ(0, zim_vae_decode(g, x, LH, LW, ig));
    zim_vae_cuda_set_chunk_floats(0);
    e = rel_err(ig, ic, ni);
    printf("    VAE decode (row chunks) rel err %.3g\n", e);
    ASSERT_TRUE(e < 1e-4);
    ASSERT_INT_EQ(0, zim_vae_encode(c, ic, 8 * LH, 8 * LW, lc));
    ASSERT_INT_EQ(0, zim_vae_encode(g, ic, 8 * LH, 8 * LW, lg));
    e = rel_err(lg, lc, NL);
    printf("    VAE encode rel err %.3g\n", e);
    ASSERT_TRUE(e < 1e-4);
    /* the whole sample: same caption features, same seeded noise, 8 steps, decode */
    enum { W = 8 * LW, H = 8 * LH };
    uint8_t *pc = malloc((size_t)W * H * 3), *pg = malloc((size_t)W * H * 3);
    zim_sample_req req = { .cap = cap, .n_cap = NC, .width = W, .height = H, .seed = 42 };
    ASSERT_INT_EQ(0, zim_sample(c, &req, lc, pc));
    ASSERT_INT_EQ(0, zim_sample(g, &req, lg, pg));
    e = rel_err(lg, lc, NL);
    const double p = psnr_u8(pg, pc, (size_t)W * H * 3);
    printf("    sample: final latent rel err %.3g, image PSNR %.1f dB\n", e, p);
    ASSERT_TRUE(e < 1e-3);
    ASSERT_TRUE(p >= 40.0);
    char why[256];
    ASSERT_FALSE(pn_dit_cuda_take_error(why, sizeof(why)));
    free(ic), free(ig), free(lc), free(lg), free(pc), free(pg);
    zim_close(c), zim_close(g);
}

/* Image-to-image (strength 0.3 and 0.6) and inpaint (the right half, strength 1.0) on the die vs the CPU: the same
 * Q8_0 weights, caption features, seed and init image, each backend encoding the init itself. */
static void test_modes_on_die(void) {
    zim_model *c = zim_open_q8(ZPATH), *g = open_gpu();
    ASSERT_TRUE(c && g);
    if (!c || !g) {
        zim_close(c), zim_close(g);
        return;
    }
    enum { LH = 8, LW = 12, W = 8 * LW, H = 8 * LH, NC = 7, NL = TZ_IN * LH * LW, NP = 3 * W * H };
    static float cap[NC * TZ_CAP], img[NP], ic[NL], ig[NL], lc[NL], lg[NL], mask[LH * LW];
    static uint8_t pc[NP], pg[NP];
    fill(cap, sizeof(cap) / 4, 71), fill(img, NP, 72);
    ASSERT_INT_EQ(0, zim_vae_encode(c, img, H, W, ic));
    ASSERT_INT_EQ(0, zim_vae_encode(g, img, H, W, ig));
    double e = rel_err(ig, ic, NL);
    printf("    init latent rel err %.3g\n", e);
    ASSERT_TRUE(e < 1e-4);
    for (int i = 0; i < LH * LW; i++)
        mask[i] = (i % LW) >= LW / 2;
    const struct { double strength; int inpaint; } cases[] = { { 0.3, 0 }, { 0.6, 0 }, { 1.0, 1 } };
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); k++) {
        zim_sample_req req = { .cap = cap, .n_cap = NC, .width = W, .height = H, .seed = 43,
                               .strength = cases[k].strength, .mask = cases[k].inpaint ? mask : NULL };
        req.init = ic;
        ASSERT_INT_EQ(0, zim_sample(c, &req, lc, pc));
        req.init = ig;
        ASSERT_INT_EQ(0, zim_sample(g, &req, lg, pg));
        e = rel_err(lg, lc, NL);
        const double p = psnr_u8(pg, pc, NP);
        printf("    %s strength %.1f: final latent rel err %.3g, image PSNR %.1f dB\n",
               cases[k].inpaint ? "inpaint" : "img2img", cases[k].strength, e, p);
        ASSERT_TRUE(e < 1e-3);
        ASSERT_TRUE(p >= 40.0);
        int kept = 1;   /* inpaint: kept latents end as the die's own init, exactly */
        for (int i = 0; cases[k].inpaint && i < NL; i++)
            kept &= mask[i % (LH * LW)] != 0.0f || lg[i] == ig[i];
        ASSERT_TRUE(kept);
    }
    char why[256];
    ASSERT_FALSE(pn_dit_cuda_take_error(why, sizeof(why)));
    zim_close(c), zim_close(g);
}

/* ---- the text encoder on the die vs the CPU's (same Q8_0 weights) ---- */

static void te_rows(pn_model *te, const uint32_t *ids, int n, int layers, float *out) {
    pn_state *st = pn_state_new(te);
    ASSERT_TRUE(st && pn_llama_hidden_rows(te, ids, n, layers, st, out) == 0);
    pn_state_free(st);
}

static void test_te_on_die(void) {
    zim_model *c = zim_open_q8(ZPATH), *g = open_gpu();
    ASSERT_TRUE(c && g);
    if (!c || !g) {
        zim_close(c), zim_close(g);
        return;
    }
    size_t free0 = 0, free1 = 0, total = 0;
    pn_dit_cuda_mem(&free0, &total);
    const char *prompt = "a red cube on a blue table in studio light";
    float *fc = NULL, *fg = NULL;
    int nc = 0, ng = 0;
    ASSERT_INT_EQ(0, zim_te_encode(c, prompt, &fc, &nc));
    ASSERT_INT_EQ(0, zim_te_encode(g, prompt, &fg, &ng));
    ASSERT_TRUE(nc == ng && nc > 8 && fc && fg);
    double e = fc && fg ? rel_err(fg, fc, (size_t)nc * TZ_CAP) : 1.0;
    printf("    text encoder (%d rows) on the die vs the CPU: rel err %.3g\n", nc, e);
    ASSERT_TRUE(e < 1e-5);
    /* on the die, rows only: no forward or prefill (no head); the host holds the vectors and the table only */
    pn_model *te = g->te;
    ASSERT_TRUE(te && te->forward != c->te->forward);
#ifdef USE_CUDA
    ASSERT_TRUE(pn_llama_model_gpu_loaded(te) && pn_llama_cuda_attention_on_die(te));
#endif
    const pn_gguf_file *v = ((pn_llama_qweights *)te->weights)->gguf;
    /* each layer was written, uploaded and given back: only the tensors outside the layers stay (the embedding
     * table the lookups read, the final norm) */
    long outside = 0;
    for (uint64_t i = 0; i < v->n_tensors; i++)
        outside += strncmp(v->tensors[i].name.data, "blk.", 4) != 0;
    printf("    host view: %ld of %llu tensors written (%ld outside the layers)\n", pn_llama_view_written(v),
           (unsigned long long)v->n_tensors, outside);
    ASSERT_TRUE(outside > 0 && outside < (long)v->n_tensors && pn_llama_view_written(v) == outside);
    uint32_t *ids = NULL;
    int n = 0;
    ASSERT_INT_EQ(0, zim_te_tokenize(g, prompt, &ids, &n));
    pn_state *st = pn_state_new(te);
    ASSERT_TRUE(st && pn_llama_prefill(te, ids, NULL, n, st) == NULL);
    pn_state_free(st);
    /* an early exit (layer 1 of 2), and short chunks (3 rows) give the CPU's rows */
    const size_t nr = (size_t)n * TZ_CAP;
    float *a = malloc(nr * 4), *b = malloc(nr * 4), *full = malloc(nr * 4);
    te_rows(c->te, ids, n, 1, a);
    te_rows(te, ids, n, 1, b);
    te_rows(te, ids, n, 0, full);
    e = rel_err(b, a, nr);
    printf("    exit after layer 1: rel err %.3g (vs all layers %.3g)\n", e, rel_err(full, a, nr));
    ASSERT_TRUE(e < 1e-5 && rel_err(full, a, nr) > 1e-2);
    setenv("PN_LLAMA_CUDA_PREFILL_CHUNK", "3", 1);
    te_rows(te, ids, n, 0, b);
    unsetenv("PN_LLAMA_CUDA_PREFILL_CHUNK");
    e = rel_err(b, fc, nr);
    printf("    3-row chunks: rel err %.3g\n", e);
    ASSERT_TRUE(e < 1e-5);
    /* unloaded: the die gets its memory back */
    zim_te_unload(g);
    pn_dit_cuda_mem(&free1, &total);
    printf("    die free %.1f MiB before the encoder, %.1f MiB after unloading it\n", (double)free0 / 1048576.0,
           (double)free1 / 1048576.0);
    ASSERT_TRUE(free1 + ((size_t)8 << 20) >= free0);
    char why[256];
    ASSERT_FALSE(pn_dit_cuda_take_error(why, sizeof(why)));
    free(ids), free(a), free(b), free(full), free(fc), free(fg);
    zim_close(c), zim_close(g);
}

/* pn_load on a CUDA build lands Z-Image on the die (the k80-die-q8 profile: Q8_0 DiT, f32 VAE there) and samples
 * exactly as the model opened on the CUDA tables directly. */
static void test_engine_on_die(void) {
    pn_model *pm = pn_load(ZPATH);
    ASSERT_NOT_NULL(pm);
    if (!pm)
        return;
    ASSERT_TRUE(pn_model_on_accelerator(pm));
    zim_model *e = (zim_model *)pm->weights, *g = open_gpu();
    ASSERT_TRUE(e && g && zim_on_die(e) && e->dit_q8 && e->te_format == ZIM_TE_Q8_0);
    ASSERT_TRUE(zim_on_die(g));
    enum { LH = 8, LW = 8, NC = 5, NL = TZ_IN * LH * LW };
    static float cap[NC * TZ_CAP], a[NL], b[NL];
    fill(cap, sizeof(cap) / 4, 99);
    zim_sample_req req = { .cap = cap, .n_cap = NC, .width = 8 * LW, .height = 8 * LH, .seed = 5 };
    ASSERT_INT_EQ(0, zim_sample(e, &req, a, NULL));
    ASSERT_INT_EQ(0, zim_sample(g, &req, b, NULL));
    ASSERT_TRUE(memcmp(a, b, sizeof(a)) == 0);
    zim_close(g);
    pn_model_free(pm);
}

/* k80-die-q8 through pn_image_generate: the text encoder stays on the die between prompts and the size limit is
 * 512x512; PN_ZIMAGE_TE_RESIDENT=0 unloads it after each prompt and lifts the limit to 1024x1024. */
static void test_resident_on_die(void) {
    pn_model *pm = pn_load(ZPATH);
    ASSERT_NOT_NULL(pm);
    if (!pm)
        return;
    zim_model *e = (zim_model *)pm->weights;
    pn_image_opts o = { "a red cube", 64, 48, 3, 0, NULL, 0, 0, 0.0, NULL };
    pn_image_result r = {0};
    char err[160] = "";
    ASSERT_INT_EQ(0, pn_image_generate(pm, &o, NULL, NULL, &r, err, sizeof(err)));
    ASSERT_TRUE(e->te != NULL);   /* resident */
    ASSERT_TRUE(pn_image_max_pixels(pm) == 512L * 512);
    pn_image_result_free(&r);
    o.width = 528, o.height = 512;
    ASSERT_INT_EQ(-1, pn_image_generate(pm, &o, NULL, NULL, &r, err, sizeof(err)));
    ASSERT_TRUE(strstr(err, "at most") != NULL);
    setenv("PN_ZIMAGE_TE_RESIDENT", "0", 1);
    o.width = 64, o.height = 48;
    ASSERT_INT_EQ(0, pn_image_generate(pm, &o, NULL, NULL, &r, err, sizeof(err)));
    ASSERT_TRUE(e->te == NULL);   /* unloaded after the prompt */
    ASSERT_TRUE(pn_image_max_pixels(pm) == 1024L * 1024);
    unsetenv("PN_ZIMAGE_TE_RESIDENT");
    pn_image_result_free(&r);
    pn_model_free(pm);
}

/* moltra image --backend cuda vs the CPU q8 run, same prompt and seed (the text encoder on the die vs the CPU). */
static uint8_t *read_png(const char *path, int *w, int *h) {
    FILE *f = fopen(path, "rb");
    static unsigned char buf[1 << 20];
    size_t n = f ? fread(buf, 1, sizeof(buf), f) : 0;
    if (f)
        fclose(f);
    uint8_t *rgb = NULL;
    return n && pn_png_decode(buf, n, &rgb, w, h, NULL) == 0 ? rgb : NULL;
}

static void test_cli(void) {
    char *cpu[] = { "image", "--model", ZPATH, "--prompt", "a red cube", "--size", "64x48", "--seed", "7",
                    "--profile", "q8", "-o", DIR "/cpu.png" };
    char *gpu[] = { "image", "--model", ZPATH, "--prompt", "a red cube", "--size", "64x48", "--seed", "7",
                    "--profile", "q8", "--backend", "cuda", "-o", DIR "/cuda.png" };
    char *oracle[] = { "image", "--model", ZPATH, "--prompt", "x", "--backend", "cuda", "-o", DIR "/no.png" };
    ASSERT_INT_EQ(0, pn_zimage_cli_main((int)(sizeof(cpu) / sizeof(cpu[0])), cpu));
    ASSERT_INT_EQ(0, pn_zimage_cli_main((int)(sizeof(gpu) / sizeof(gpu[0])), gpu));
    ASSERT_INT_EQ(1, pn_zimage_cli_main((int)(sizeof(oracle) / sizeof(oracle[0])), oracle));   /* oracle refused */
    int w1 = 0, h1 = 0, w2 = 0, h2 = 0;
    uint8_t *a = read_png(DIR "/cpu.png", &w1, &h1), *b = read_png(DIR "/cuda.png", &w2, &h2);
    ASSERT_TRUE(a && b && w1 == 64 && h1 == 48 && w2 == 64 && h2 == 48);
    if (a && b) {
        const double p = psnr_u8(b, a, (size_t)64 * 48 * 3);
        printf("    CLI cuda vs cpu PSNR %.1f dB\n", p);
        ASSERT_TRUE(p >= 40.0);
    }
    free(a), free(b);
}

/* moltra image --init / --mask: cuda vs cpu from the same init PNG (test_cli's), and the paste-back keeps
 * every pixel outside the mask byte for byte on both. */
static int write_file_png(const char *path, const uint8_t *rgb, int w, int h) {
    unsigned char *png = NULL;
    size_t n = 0;
    FILE *f = pn_png_encode(rgb, w, h, &png, &n) == 0 ? fopen(path, "wb") : NULL;
    int ok = f && fwrite(png, 1, n, f) == n;
    if (f)
        fclose(f);
    free(png);
    return ok ? 0 : -1;
}

static void test_cli_modes(void) {
    enum { W = 64, H = 48 };
    static uint8_t mk[W * H * 3];
    for (int i = 0; i < W * H; i++)
        memset(mk + 3 * i, (i % W) >= 16 && (i % W) < 48 && (i / W) >= 8 && (i / W) < 40 ? 255 : 0, 3);
    ASSERT_INT_EQ(0, write_file_png(DIR "/mask.png", mk, W, H));
    char *cpu1[] = { "image", "--model", ZPATH, "--prompt", "a blue cube", "--seed", "9", "--profile", "q8",
                     "--init", DIR "/cpu.png", "--strength", "0.6", "-o", DIR "/i2i_cpu.png" };
    char *gpu1[] = { "image", "--model", ZPATH, "--prompt", "a blue cube", "--seed", "9", "--profile", "q8",
                     "--init", DIR "/cpu.png", "--strength", "0.6", "--backend", "cuda", "-o", DIR "/i2i_cuda.png" };
    char *cpu2[] = { "image", "--model", ZPATH, "--prompt", "a blue cube", "--seed", "9", "--profile", "q8",
                     "--init", DIR "/cpu.png", "--mask", DIR "/mask.png", "-o", DIR "/inp_cpu.png" };
    char *gpu2[] = { "image", "--model", ZPATH, "--prompt", "a blue cube", "--seed", "9", "--profile", "q8",
                     "--init", DIR "/cpu.png", "--mask", DIR "/mask.png", "--backend", "cuda", "-o", DIR "/inp_cuda.png" };
    ASSERT_INT_EQ(0, pn_zimage_cli_main((int)(sizeof(cpu1) / sizeof(cpu1[0])), cpu1));
    ASSERT_INT_EQ(0, pn_zimage_cli_main((int)(sizeof(gpu1) / sizeof(gpu1[0])), gpu1));
    ASSERT_INT_EQ(0, pn_zimage_cli_main((int)(sizeof(cpu2) / sizeof(cpu2[0])), cpu2));
    ASSERT_INT_EQ(0, pn_zimage_cli_main((int)(sizeof(gpu2) / sizeof(gpu2[0])), gpu2));
    int w = 0, h = 0;
    uint8_t *init = read_png(DIR "/cpu.png", &w, &h), *a = read_png(DIR "/i2i_cpu.png", &w, &h),
            *b = read_png(DIR "/i2i_cuda.png", &w, &h), *c = read_png(DIR "/inp_cpu.png", &w, &h),
            *d = read_png(DIR "/inp_cuda.png", &w, &h);
    ASSERT_TRUE(init && a && b && c && d && w == W && h == H);
    if (init && a && b && c && d) {
        const double p1 = psnr_u8(b, a, (size_t)W * H * 3), p2 = psnr_u8(d, c, (size_t)W * H * 3);
        printf("    CLI img2img cuda vs cpu PSNR %.1f dB, inpaint %.1f dB\n", p1, p2);
        ASSERT_TRUE(p1 >= 40.0 && p2 >= 40.0);
        int kept = 1, changed = 0;
        for (int i = 0; i < W * H; i++) {
            if (!mk[3 * i])
                kept &= memcmp(c + 3 * i, init + 3 * i, 3) == 0 && memcmp(d + 3 * i, init + 3 * i, 3) == 0;
            else
                changed |= memcmp(d + 3 * i, init + 3 * i, 3) != 0;
        }
        ASSERT_TRUE(kept && changed);
    }
    free(init), free(a), free(b), free(c), free(d);
}

/* Every weight and buffer comes back: a second open + close leaves the die where the first left it. */
static void test_memory_returns(void) {
    zim_model *g = open_gpu();
    ASSERT_NOT_NULL(g);
    zim_close(g);
    const size_t after1 = pn_dit_cuda_bytes(NULL);
    g = open_gpu();
    size_t held = pn_dit_cuda_bytes(NULL);
    zim_close(g);
    const size_t after2 = pn_dit_cuda_bytes(NULL);
    printf("    die bytes: %zu after a close, %zu loaded, %zu after the next close\n", after1, held, after2);
    ASSERT_TRUE(held > after1);
    ASSERT_TRUE(after2 == after1);
}

/* A coded file: its plain tensors decode on the die, the model is the plain file's bit for bit, and
 * the text encoder (loaded after, on the die) reads the same bytes. */
static void test_coded_file(void) {
    ingot_encode_options opt = { .threads = 2, .policy = INGOT_POLICY_PLAIN };
    ingot_encode_stats st;
    ASSERT_INT_EQ(0, ingot_encode_file(ZPATH, DIR "/tiny_zimage_hd128.ingot", &opt, &st));
    zim_model *p = open_gpu();
    zim_model *c = zim_open_ops(DIR "/tiny_zimage_hd128.ingot", 1, ZIM_TE_Q8_0, GPU, zim_vae_ops_cuda());
    ASSERT_TRUE(p && c && pn_gguf_is_coded(c->gguf));
    if (!p || !c) {
        zim_close(p), zim_close(c);
        return;
    }
    pn_dit_cuda_decode_stats ds;
    pn_dit_cuda_decode_stats_get(&ds);
    printf("    coded tensors: %llu on the die (%llu bytes), %llu on the CPU\n", ds.die_tensors, ds.die_bytes,
           ds.cpu_tensors);
    ASSERT_TRUE(ds.die_tensors >= 4 * TZ_LAYERS);
    enum { LH = 8, LW = 8, NC = 6, N = TZ_IN * LH * LW };
    float x[N], cap[NC * TZ_CAP], a[N], b[N];
    fill(x, N, 81), fill(cap, sizeof(cap) / 4, 82);
    ASSERT_INT_EQ(0, zim_dit_forward(p, x, LH, LW, 0.5f, cap, NC, a));
    ASSERT_INT_EQ(0, zim_dit_forward(c, x, LH, LW, 0.5f, cap, NC, b));
    ASSERT_TRUE(memcmp(a, b, sizeof(a)) == 0);
    float *fp = NULL, *fc = NULL;
    int np = 0, nc = 0;
    ASSERT_INT_EQ(0, zim_te_encode(p, "abc", &fp, &np));
    ASSERT_INT_EQ(0, zim_te_encode(c, "abc", &fc, &nc));
    ASSERT_TRUE(np == nc && fp && fc && memcmp(fp, fc, (size_t)np * TZ_CAP * 4) == 0);
    free(fp), free(fc);
    zim_close(p), zim_close(c);
}

int main(void) {
    printf("Z-Image on a CUDA die vs the CPU\n");
    char why[256] = "";
    CPU = pn_dit_ops_cpu(0);
    GPU = pn_dit_ops_cuda(0, why, sizeof(why));
    if (!GPU) {
        printf("SKIP: %s\n", why);
        return 0;
    }
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    (void)tz_get;
    tz_build(&TZ);
    if (tz_write(&TZ, ZPATH, NULL) != 0) {
        printf("cannot write the tiny model\n");
        return 1;
    }
    RUN_TEST(dit_ops);
    RUN_TEST(attention);
    RUN_TEST(vae_ops);
    RUN_TEST(model_stages);
    RUN_TEST(modes_on_die);
    RUN_TEST(te_on_die);
    RUN_TEST(engine_on_die);
    RUN_TEST(resident_on_die);
    RUN_TEST(cli);
    RUN_TEST(cli_modes);
    RUN_TEST(memory_returns);
    RUN_TEST(coded_file);
    if (pn_dit_cuda_take_error(why, sizeof(why))) {
        printf("die error: %s\n", why);
        __ft_failed++;
    }
    tz_free(&TZ);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
