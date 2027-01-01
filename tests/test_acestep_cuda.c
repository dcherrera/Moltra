/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_acestep_cuda.c
 * @brief  ACE-Step 1.5's ops on one CUDA die vs the CPU tables at the model's shapes (G1b): GEMMs on BF16 weights
 *         kept as stored on the die (pn_dit_cuda_keep_bf16) bit-identical to the same weights widened to F32 at
 *         upload, at half the die bytes; the DiT's norms, adaLN modulate, gated residual, SwiGLU, NEOX RoPE (theta
 *         1e6), self-attention 16 / 8 x 128 full and +-128, cross-attention over a masked condition; the Oobleck
 *         VAE's Snake (log-scale alpha and beta, eps 1e-9), dilated k7 convs, k1 convs and the strided transposed
 *         convs of its five blocks. pn_ace_backend_cuda fills the die backend.
 *
 * @status None
 * @issues None
 * @todo   None
 *
 * Needs USE_CUDA=1 and one die; prints SKIP and passes on a build without CUDA. PN_ACE_CUDA_RED=1 builds the DiT
 * table with the BF16 widen skipped (the test must then fail).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lib/test.h"

#include "../src/diffusion/pn_dit_ops.h"
#include "../src/diffusion/pn_dit_ops_cuda.h"
#include "../src/models/acestep.h"
#include "../src/models/vocoder_ops.h"
#include "../src/models/vocoder_ops_cuda.h"

#define H 2048    /* DiT hidden */
#define FF 6144   /* MLP */
#define NH 16
#define NKV 8
#define HD 128
#define WIN 128   /* the sliding layers' radius */
#define T30 375   /* DiT tokens of a 30 s song */

static const pn_dit_ops *CPU, *GPU;
static const pn_voc_ops *VC, *VG;

static uint32_t rng(uint32_t *s)
{
    *s = *s * 1664525u + 1013904223u;
    return *s >> 8;
}

static void fill(float *x, size_t n, uint32_t s, float scale)
{
    for (size_t i = 0; i < n; i++)
        x[i] = ((float)(rng(&s) & 0xffff) / 32768.0f - 1.0f) * scale;
}

static uint16_t to_bf16(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

/* max |a - b| / max |b| */
static double rel_err(const float *a, const float *b, size_t n)
{
    double mx = 0, ref = 0;
    for (size_t i = 0; i < n; i++) {
        const double d = fabs((double)a[i] - b[i]);
        mx = d > mx || d != d ? d : mx;
        ref = fabs(b[i]) > ref ? fabs(b[i]) : ref;
    }
    return mx / (ref > 0 ? ref : 1);
}

/* ---- DiT ops: one buffer on each table ---- */

typedef struct {
    pn_dit_buf *c, *g;
    size_t n;
} pair;

static pair mk(size_t n, uint32_t seed, float scale)
{
    pair p = { CPU->alloc(NULL, n), GPU->alloc(NULL, n), n };
    float *h = seed ? malloc(n * sizeof(float)) : NULL;
    if (h && p.c && p.g) {
        fill(h, n, seed, scale);
        CPU->upload(NULL, p.c, 0, h, n);
        GPU->upload(NULL, p.g, 0, h, n);
    }
    free(h);
    return p;
}

static void drop(pair p)
{
    CPU->free_buf(NULL, p.c);
    GPU->free_buf(NULL, p.g);
}

static float *down(const pn_dit_ops *o, const pn_dit_buf *b, size_t n)
{
    float *h = malloc(n * sizeof(float));
    if (h && o->download(NULL, h, b, 0, n) != 0) {
        free(h);
        h = NULL;
    }
    return h;
}

static double cmp(pair p, size_t n)
{
    float *a = down(CPU, p.c, n), *b = down(GPU, p.g, n);
    const double e = a && b ? rel_err(b, a, n) : 1e9;
    free(a), free(b);
    return e;
}

#define CHECK(what, p, n, bar)                                                                               \
    do {                                                                                                     \
        const double e_ = cmp(p, n);                                                                         \
        printf("    %-40s rel err %.3g (bar %.0e)\n", what, e_, (double)(bar));                              \
        ASSERT_TRUE(e_ <= (bar));                                                                            \
    } while (0)

/* GEMM on a BF16 weight: the die keeping it as stored equals the die widening it at upload, bit for bit (the same
 * f32 matrix reaches the same SGEMM), at half the device bytes; both match the CPU to rounding. */
static void test_gemm_bf16_kept(void)
{
    struct { int out, in, rows, bias; const char *what; } cs[] = {
        { FF, H, T30, 0, "mlp up 2048 -> 6144, 375 rows" },
        { H, FF, 64, 0, "mlp down 6144 -> 2048" },
        { NKV * HD, H, 64, 0, "k / v 2048 -> 1024" },
        { 6 * H, H, 1, 1, "time_proj 2048 -> 12288 + bias, 1 row" },
        { H, 1024, 97, 0, "text projector 1024 -> 2048" },
    };
    for (size_t i = 0; i < sizeof(cs) / sizeof(cs[0]); i++) {
        const size_t n = (size_t)cs[i].out * cs[i].in;
        float *f = malloc(n * sizeof(float)), *b = cs[i].bias ? malloc((size_t)cs[i].out * sizeof(float)) : NULL;
        uint16_t *w = malloc(n * sizeof(uint16_t));
        ASSERT_TRUE(f && w);
        fill(f, n, 100 + (uint32_t)i, 0.05f);
        for (size_t k = 0; k < n; k++)
            w[k] = to_bf16(f[k]);
        if (b)
            fill(b, (size_t)cs[i].out, 200 + (uint32_t)i, 0.1f);
        const pn_dit_weight host = { PN_DIT_W_BF16, cs[i].out, cs[i].in, w, b };
        pn_dit_weight wf = host, wk = host;
        size_t at0 = pn_dit_cuda_bytes(NULL);
        pn_dit_cuda_keep_bf16(0);
        ASSERT_INT_EQ(0, GPU->weight_upload(NULL, &wf));
        const size_t f32_bytes = pn_dit_cuda_bytes(NULL) - at0;
        at0 = pn_dit_cuda_bytes(NULL);
        pn_dit_cuda_keep_bf16(1);
        ASSERT_INT_EQ(0, GPU->weight_upload(NULL, &wk));
        const size_t kept_bytes = pn_dit_cuda_bytes(NULL) - at0;
        ASSERT_INT_EQ(PN_DIT_W_F32, wf.type);
        ASSERT_INT_EQ(PN_DIT_W_BF16, wk.type);
        printf("    %-40s die bytes f32 %zu, kept %zu\n", cs[i].what, f32_bytes, kept_bytes);
        ASSERT_TRUE(kept_bytes * 2 <= f32_bytes + (b ? 2 * (size_t)cs[i].out * sizeof(float) : 0));
        pair x = mk((size_t)cs[i].rows * cs[i].in, 300 + (uint32_t)i, 1.0f), y = mk((size_t)cs[i].rows * cs[i].out, 0, 0);
        pn_dit_buf *yk = GPU->alloc(NULL, y.n);
        ASSERT_INT_EQ(0, CPU->gemm(NULL, y.c, x.c, &host, cs[i].rows));
        ASSERT_INT_EQ(0, GPU->gemm(NULL, y.g, x.g, &wf, cs[i].rows));
        ASSERT_INT_EQ(0, GPU->gemm(NULL, yk, x.g, &wk, cs[i].rows));
        float *a = down(GPU, y.g, y.n), *k = down(GPU, yk, y.n);
        ASSERT_TRUE(a && k && memcmp(a, k, y.n * sizeof(float)) == 0);
        printf("    %-40s kept == f32 upload: %s\n", "", a && k && memcmp(a, k, y.n * sizeof(float)) == 0 ? "yes" : "NO");
        free(a), free(k);
        CHECK(cs[i].what, y, y.n, 2e-5);
        GPU->free_buf(NULL, yk);
        GPU->weight_free(NULL, &wf);
        GPU->weight_free(NULL, &wk);
        drop(x), drop(y);
        free(f), free(b), free(w);
    }
    pn_dit_cuda_keep_bf16(1);
}

static void test_dit_elementwise(void)
{
    const int R = T30;
    const size_t n = (size_t)R * H;
    pair x = mk(n, 1, 2.0f), y = mk(n, 2, 1.0f), g = mk(H, 3, 1.0f), sst = mk(6 * (size_t)H, 4, 0.5f), t = mk(n, 0, 0);
    ASSERT_INT_EQ(0, CPU->rms_norm(NULL, t.c, x.c, g.c, R, H, 1e-6f));
    ASSERT_INT_EQ(0, GPU->rms_norm(NULL, t.g, x.g, g.g, R, H, 1e-6f));
    CHECK("rms_norm 2048", t, n, 1e-5);
    ASSERT_INT_EQ(0, CPU->modulate(NULL, t.c, sst.c, (size_t)H, sst.c, 0, 1, R, H));
    ASSERT_INT_EQ(0, GPU->modulate(NULL, t.g, sst.g, (size_t)H, sst.g, 0, 1, R, H));
    CHECK("modulate (1 + scale, shift)", t, n, 1e-6);
    ASSERT_INT_EQ(0, CPU->gated_add(NULL, t.c, y.c, sst.c, 2 * (size_t)H, 0, R, H));
    ASSERT_INT_EQ(0, GPU->gated_add(NULL, t.g, y.g, sst.g, 2 * (size_t)H, 0, R, H));
    CHECK("gated_add (plain gate)", t, n, 1e-6);
    pair qn = mk(HD, 5, 1.0f), q = mk((size_t)R * NH * HD, 6, 1.0f);
    ASSERT_INT_EQ(0, CPU->head_rms_norm(NULL, q.c, qn.c, R, NH, HD, 1e-6f));
    ASSERT_INT_EQ(0, GPU->head_rms_norm(NULL, q.g, qn.g, R, NH, HD, 1e-6f));
    CHECK("head_rms_norm 16 x 128", q, q.n, 1e-5);
    /* NEOX RoPE at positions 0 .. R-1, theta 1e6 (the DiT's self-attention) */
    float *ct = malloc((size_t)R * HD / 2 * sizeof(float)), *st = malloc((size_t)R * HD / 2 * sizeof(float));
    for (int r = 0; r < R; r++)
        for (int i = 0; i < HD / 2; i++) {
            const double a = r * pow(1e6, -2.0 * i / HD);
            ct[(size_t)r * HD / 2 + i] = (float)cos(a), st[(size_t)r * HD / 2 + i] = (float)sin(a);
        }
    pair cb = mk((size_t)R * HD / 2, 0, 0), sb = mk((size_t)R * HD / 2, 0, 0);
    CPU->upload(NULL, cb.c, 0, ct, cb.n), GPU->upload(NULL, cb.g, 0, ct, cb.n);
    CPU->upload(NULL, sb.c, 0, st, sb.n), GPU->upload(NULL, sb.g, 0, st, sb.n);
    ASSERT_INT_EQ(0, CPU->rope(NULL, q.c, cb.c, sb.c, R, NH, HD, PN_DIT_ROPE_NEOX));
    ASSERT_INT_EQ(0, GPU->rope(NULL, q.g, cb.g, sb.g, R, NH, HD, PN_DIT_ROPE_NEOX));
    CHECK("rope neox 16 x 128, theta 1e6", q, q.n, 1e-6);
    free(ct), free(st);
    pair a = mk((size_t)64 * FF, 7, 3.0f), b = mk((size_t)64 * FF, 8, 1.0f), o = mk((size_t)64 * FF, 0, 0);
    ASSERT_INT_EQ(0, CPU->swiglu(NULL, o.c, a.c, b.c, o.n));
    ASSERT_INT_EQ(0, GPU->swiglu(NULL, o.g, a.g, b.g, o.n));
    CHECK("swiglu 6144", o, o.n, 1e-6);
    drop(x), drop(y), drop(g), drop(sst), drop(t), drop(qn), drop(q), drop(cb), drop(sb), drop(a), drop(b), drop(o);
}

static void test_dit_attention(void)
{
    struct { int rq, rk, window, masked; const char *what; } cs[] = {
        { T30, T30, WIN, 0, "self 16/8 x 128, +-128, 375 rows" },
        { T30, T30, -1, 0, "self 16/8 x 128, full, 375 rows" },
        { 1500, 1500, WIN, 0, "self 16/8 x 128, +-128, 1500 rows (2 min)" },
        { 1500, 1500, -1, 0, "self 16/8 x 128, full, 1500 rows" },
        { T30, 611, -1, 1, "cross 16/8 x 128 over 611, key mask" },
    };
    for (size_t i = 0; i < sizeof(cs) / sizeof(cs[0]); i++) {
        const size_t nq = (size_t)cs[i].rq * NH * HD, nk = (size_t)cs[i].rk * NKV * HD;
        pair q = mk(nq, 30 + (uint32_t)i, 1.0f), k = mk(nk, 40 + (uint32_t)i, 1.0f), v = mk(nk, 50 + (uint32_t)i, 1.0f),
             o = mk(nq, 0, 0), m = { 0 };
        if (cs[i].masked) {
            float *mh = malloc((size_t)cs[i].rk * sizeof(float));
            for (int j = 0; j < cs[i].rk; j++)
                mh[j] = j % 11 == 5 || j >= cs[i].rk - 17 ? 0.0f : 1.0f;
            m = mk((size_t)cs[i].rk, 0, 0);
            CPU->upload(NULL, m.c, 0, mh, m.n), GPU->upload(NULL, m.g, 0, mh, m.n);
            free(mh);
        }
        pn_dit_attn_shape sc = { cs[i].rq, cs[i].rk, NH, NKV, HD, cs[i].window, m.c, 0.0f }, sg = sc;
        sg.key_mask = m.g;
        ASSERT_INT_EQ(0, CPU->attn(NULL, o.c, q.c, k.c, v.c, &sc));
        ASSERT_INT_EQ(0, GPU->attn(NULL, o.g, q.g, k.g, v.g, &sg));
        CHECK(cs[i].what, o, nq, 2e-5);
        drop(q), drop(k), drop(v), drop(o);
        if (m.c)
            drop(m);
    }
}

/* ---- the VAE's ops on the vocoder tables ---- */

typedef struct {
    pn_vbuf c, g;
    size_t n;
} vpair;

static vpair vmk(size_t n, uint32_t seed, float scale)
{
    vpair p = { .n = n };
    float *h = calloc(n ? n : 1, sizeof(float));
    if (seed)
        fill(h, n, seed, scale);
    VC->alloc(&p.c, n), VG->alloc(&p.g, n);
    VC->upload(&p.c, h, n), VG->upload(&p.g, h, n);
    free(h);
    return p;
}

static void vdrop(vpair *p)
{
    VC->release(&p->c);
    VG->release(&p->g);
}

static double vcmp(const vpair *p, size_t n)
{
    float *a = malloc(n * sizeof(float)), *b = malloc(n * sizeof(float));
    double e = 1e9;
    if (a && b && VC->download(a, &p->c, n) == 0 && VG->download(b, &p->g, n) == 0)
        e = rel_err(b, a, n);
    free(a), free(b);
    return e;
}

#define VCHECK(what, p, n, bar)                                                                              \
    do {                                                                                                     \
        const double e_ = vcmp(&(p), n);                                                                     \
        char err_[256];                                                                                      \
        const int bad_ = pn_voc_cuda_take_error(err_, sizeof(err_));                                         \
        printf("    %-40s rel err %.3g (bar %.0e)%s%s\n", what, e_, (double)(bar), bad_ ? " die error: " : "", \
               bad_ ? err_ : "");                                                                            \
        ASSERT_TRUE(e_ <= (bar) && !bad_);                                                                   \
    } while (0)

static void test_vae_ops(void)
{
    /* Snake with log-scale alpha / beta (ACE-Step's: x + sin^2(e^a x) / (e^b + 1e-9)) */
    enum { SC = 1024, ST = 640 };
    vpair x = vmk((size_t)SC * ST, 60, 3.0f), al = vmk(SC, 61, 1.0f), be = vmk(SC, 62, 1.0f), y = vmk((size_t)SC * ST, 0, 0);
    pn_voc_snake sp = { .batch = 1, .channels = SC, .t = ST, .log_scale = 1, .has_beta = 1, .eps = 1e-9f };
    VC->snake(&sp, &x.c, &al.c, &be.c, &y.c), VG->snake(&sp, &x.g, &al.g, &be.g, &y.g);
    VCHECK("snake log-scale beta, 1024 x 640", y, y.n, 2e-6);
    vdrop(&x), vdrop(&al), vdrop(&be), vdrop(&y);
    /* the residual units' convs at 128 channels (block 4): k7 dilation 1 / 3 / 9 (pad 3 * dil), then k1 */
    enum { RC = 128, RT = 3840 };
    const int dil[3] = { 1, 3, 9 };
    for (int d = 0; d < 4; d++) {
        const int k = d < 3 ? 7 : 1, di = d < 3 ? dil[d] : 1;
        vpair cx = vmk((size_t)RC * RT, 70 + (uint32_t)d, 1.0f), w = vmk((size_t)RC * RC * k, 80 + (uint32_t)d, 0.05f),
              b = vmk(RC, 90 + (uint32_t)d, 0.1f), cy = vmk((size_t)RC * RT, 0, 0);
        pn_voc_conv1d p = { .batch = 1, .c_in = RC, .t_in = RT, .c_out = RC, .kernel = k, .stride = 1, .dilation = di,
                            .groups = 1, .pad_left = (k / 2) * di, .t_out = RT };
        VC->conv1d(&p, &cx.c, &w.c, &b.c, &cy.c), VG->conv1d(&p, &cx.g, &w.g, &b.g, &cy.g);
        char what[64];
        snprintf(what, sizeof(what), "conv1d 128 k%d dilation %d, 3840", k, di);
        VCHECK(what, cy, cy.n, 2e-5);
        vdrop(&cx), vdrop(&w), vdrop(&b), vdrop(&cy);
    }
    /* conv1 64 -> 2048 k7 and conv2 128 -> 2 k7 without bias */
    struct { int cin, cout, t, bias; const char *what; } cv[] = {
        { 64, 2048, 96, 1, "conv1 64 -> 2048 k7" },
        { 128, 2, 7680, 0, "conv2 128 -> 2 k7, no bias" },
    };
    for (size_t i = 0; i < sizeof(cv) / sizeof(cv[0]); i++) {
        vpair cx = vmk((size_t)cv[i].cin * cv[i].t, 100 + (uint32_t)i, 1.0f),
              w = vmk((size_t)cv[i].cout * cv[i].cin * 7, 110 + (uint32_t)i, 0.05f),
              b = vmk((size_t)cv[i].cout, 120 + (uint32_t)i, 0.1f), cy = vmk((size_t)cv[i].cout * cv[i].t, 0, 0);
        pn_voc_conv1d p = { .batch = 1, .c_in = cv[i].cin, .t_in = cv[i].t, .c_out = cv[i].cout, .kernel = 7,
                            .stride = 1, .dilation = 1, .groups = 1, .pad_left = 3, .t_out = cv[i].t };
        VC->conv1d(&p, &cx.c, &w.c, cv[i].bias ? &b.c : NULL, &cy.c);
        VG->conv1d(&p, &cx.g, &w.g, cv[i].bias ? &b.g : NULL, &cy.g);
        VCHECK(cv[i].what, cy, cy.n, 2e-5);
        vdrop(&cx), vdrop(&w), vdrop(&b), vdrop(&cy);
    }
    /* the five blocks' transposed convs: k = 2s, pad ceil(s / 2), channels 2048 -> 1024 -> 512 -> 256 -> 128 -> 128 */
    struct { int cin, cout, s, t; } tb[] = { { 2048, 1024, 10, 48 }, { 1024, 512, 6, 96 }, { 512, 256, 4, 160 },
                                             { 256, 128, 4, 320 }, { 128, 128, 2, 640 } };
    for (size_t i = 0; i < sizeof(tb) / sizeof(tb[0]); i++) {
        const int k = 2 * tb[i].s, pad = (tb[i].s + 1) / 2, to = (tb[i].t - 1) * tb[i].s - 2 * pad + k;
        vpair cx = vmk((size_t)tb[i].cin * tb[i].t, 130 + (uint32_t)i, 1.0f),
              w = vmk((size_t)tb[i].cin * tb[i].cout * k, 140 + (uint32_t)i, 0.05f),
              b = vmk((size_t)tb[i].cout, 150 + (uint32_t)i, 0.1f), cy = vmk((size_t)tb[i].cout * to, 0, 0);
        pn_voc_conv_t1d p = { .batch = 1, .c_in = tb[i].cin, .t_in = tb[i].t, .c_out = tb[i].cout, .kernel = k,
                              .stride = tb[i].s, .groups = 1, .pad_left = pad, .t_out = to };
        VC->conv_transpose1d(&p, &cx.c, &w.c, &b.c, &cy.c), VG->conv_transpose1d(&p, &cx.g, &w.g, &b.g, &cy.g);
        char what[64];
        snprintf(what, sizeof(what), "conv_transpose1d %d -> %d stride %d", tb[i].cin, tb[i].cout, tb[i].s);
        VCHECK(what, cy, cy.n, 2e-5);
        vdrop(&cx), vdrop(&w), vdrop(&b), vdrop(&cy);
    }
}

int main(void)
{
    printf("ACE-Step ops on a CUDA die vs the CPU (G1b)\n");
    char why[256] = "";
    pn_ace_backend be;
    if (pn_ace_backend_cuda(0, &be, why, sizeof(why)) != 0) {
        printf("SKIP: %s\n", why);
        return 0;
    }
    CPU = pn_dit_ops_cpu(0);
    GPU = be.dit;
    VC = pn_voc_ops_cpu();
    VG = be.vae;
    if (!be.te_attach || be.vae_chunk != 512) {
        printf("FAIL: the die backend has no text-encoder attach or a VAE tile other than 512\n");
        return 1;
    }
    RUN_TEST(gemm_bf16_kept);
    RUN_TEST(dit_elementwise);
    RUN_TEST(dit_attention);
    RUN_TEST(vae_ops);
    if (pn_dit_cuda_take_error(why, sizeof(why))) {
        printf("die error: %s\n", why);
        __ft_failed++;
    }
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
