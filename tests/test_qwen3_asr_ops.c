/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_qwen3_asr_ops.c
 * @brief  The Qwen3-ASR CPU op table and encoder: the reference token-count formula, closed-form values for
 *         LayerNorm, GELU, GEMM (F32 / BF16 / F16 / Q8_0 weights), the stride-2 conv, windowed attention and the
 *         sinusoid positions; a tiny encoder whose windows must not see each other and whose tail chunk keeps only
 *         its valid tokens.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/models/qwen3_asr.h"

static int failures;

#define CHECK(cond)                                                                                              \
    do {                                                                                                         \
        if (!(cond)) {                                                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                      \
            failures++;                                                                                          \
        }                                                                                                        \
    } while (0)

static int near(float a, float b, float tol)
{
    return fabsf(a - b) <= tol;
}

static pn_asr_buf host(float *v, size_t n)
{
    pn_asr_buf b = { v, n };
    return b;
}

static void test_tokens(void)
{
    CHECK(pn_asr_encoder_tokens(100) == 13 && pn_asr_encoder_tokens(50) == 7 && pn_asr_encoder_tokens(150) == 20);
    CHECK(pn_asr_encoder_tokens(1) == 1 && pn_asr_encoder_tokens(99) == 13 && pn_asr_encoder_tokens(250) == 33);
    CHECK(pn_asr_encoder_tokens(200) == 26 && pn_asr_encoder_tokens(8) == 1 && pn_asr_encoder_tokens(9) == 2);
}

static void test_elementwise(const pn_asr_ops *o)
{
    float x[4] = { 1, 2, 3, 4 }, y[4], g[4] = { 1, 1, 1, 2 }, b[4] = { 0, 0, 0, 1 };
    pn_asr_buf X = host(x, 4), Y = host(y, 4), G = host(g, 4), B = host(b, 4);
    CHECK(o->layer_norm_bias(NULL, &Y, &X, &G, &B, 1, 4, 1e-5f) == 0);
    float inv = 1.0f / sqrtf(1.25f + 1e-5f);
    CHECK(near(y[0], -1.5f * inv, 1e-6f) && near(y[3], 2.0f * 1.5f * inv + 1.0f, 1e-6f));
    float v[3] = { 0.0f, 1.0f, -1.0f };
    pn_asr_buf V = host(v, 3);
    CHECK(o->gelu_erf(NULL, &V, 3) == 0 && v[0] == 0.0f && near(v[1], 0.8413447f, 1e-6f) && near(v[2], -0.1586553f, 1e-6f));
}

static void test_gemm(const pn_asr_ops *o)
{
    /* W = [[1, 2, 3, ...32], [-1, 0, ...]]: rows x = [1, 1, ...] -> sums */
    float wf[64], x[32], y[2], bias[2] = { 0.5f, -0.5f };
    uint16_t wb[64], wh[64];
    unsigned char wq[2 * 34];
    for (int i = 0; i < 32; i++) {
        wf[i] = (float)(i + 1);
        wf[32 + i] = i == 0 ? -1.0f : 0.0f;
        x[i] = 1.0f;
    }
    for (int i = 0; i < 64; i++) {
        uint32_t u;
        memcpy(&u, &wf[i], 4);
        wb[i] = (uint16_t)(u >> 16);   /* small integers are exact in bf16 and f16 */
        int e = 0;
        float m = frexpf(fabsf(wf[i]), &e);
        wh[i] = wf[i] == 0.0f ? 0 : (uint16_t)((wf[i] < 0 ? 0x8000 : 0) | (uint16_t)((e - 1 + 15) << 10) |
                                              (uint16_t)((m * 2.0f - 1.0f) * 1024.0f));
    }
    /* Q8_0 row 0: scale 0.25 (f16 0x3400) x q = 4 * (i + 1); row 1: scale 1 (0x3c00), q0 = -1 */
    memset(wq, 0, sizeof(wq));
    wq[0] = 0x00, wq[1] = 0x34;
    for (int i = 0; i < 32; i++)
        wq[2 + i] = (unsigned char)(int8_t)(4 * (i + 1) > 127 ? 127 : 4 * (i + 1));
    wq[34] = 0x00, wq[35] = 0x3c, wq[36] = (unsigned char)(int8_t)-1;
    const void *data[4] = { wf, wb, wh, wq };
    for (int t = 0; t < 4; t++) {
        pn_asr_weight w = { data[t], NULL, (pn_asr_wtype)t, 2, 32 };
        pn_asr_buf X = host(x, 32), Y = host(y, 2), Bb = host(bias, 2);
        CHECK(o->gemm_bias(NULL, &Y, &X, &w, &Bb, 1) == 0);
        /* 1 + .. + 32 = 528; Q8_0: 0.25 x (4 x (1 + .. + 31) + 127, the clamp) = 527.75 */
        float want0 = (t == 3 ? 527.75f : 528.0f) + 0.5f;
        CHECK(near(y[0], want0, 1e-3f) && near(y[1], -1.5f, 1e-6f));
    }
}

static void test_conv(const pn_asr_ops *o)
{
    /* one input channel 4x4 = 0..15, one output channel, centre tap 1: y = gelu(x[2oy][2ox]) */
    float x[16], wv[9] = { 0, 0, 0, 0, 1, 0, 0, 0, 0 }, b[1] = { 0 }, y[4];
    for (int i = 0; i < 16; i++)
        x[i] = (float)i / 8.0f;
    pn_asr_weight w = { wv, NULL, PN_ASR_W_F32, 1, 9 };
    pn_asr_buf X = host(x, 16), Y = host(y, 4), B = host(b, 1);
    CHECK(o->conv3x3s2_gelu(NULL, &Y, &X, &w, &B, 1, 1, 4, 4) == 0);
    float g10 = 0.5f * 1.0f * (1.0f + erff(1.0f / sqrtf(2.0f)));   /* x[2][0] = 8 / 8 */
    CHECK(y[0] == 0.0f && near(y[2], g10, 1e-6f));
    float wl[9] = { 1, 0, 0, 0, 0, 0, 0, 0, 0 };   /* top-left tap: out (0,0) reads the padding */
    pn_asr_weight w2 = { wl, NULL, PN_ASR_W_F32, 1, 9 };
    CHECK(o->conv3x3s2_gelu(NULL, &Y, &X, &w2, &B, 1, 1, 4, 4) == 0 && y[0] == 0.0f);
}

static void test_attention(const pn_asr_ops *o)
{
    /* 4 tokens, 1 head of 2, q = 0: uniform weights inside each window [0, 2) and [2, 4) */
    float q[8] = { 0 }, k[8] = { 1, 2, 3, 4, 5, 6, 7, 8 }, v[8] = { 1, 10, 3, 30, 100, 0, 300, 0 }, out[8];
    int win[3] = { 0, 2, 4 };
    pn_asr_buf Q = host(q, 8), K = host(k, 8), V = host(v, 8), O = host(out, 8);
    CHECK(o->attn_window_bidir(NULL, &O, &Q, &K, &V, 4, 1, 2, win, 2) == 0);
    CHECK(near(out[0], 2.0f, 1e-6f) && near(out[1], 20.0f, 1e-6f) && near(out[4], 200.0f, 1e-4f) && near(out[7], 0.0f, 1e-6f));
    /* scores q.k / sqrt(2): token 0 sees k = (2, 0) and (0, 0) -> softmax(sqrt 2, 0) over v = 1, 0 */
    float q2[4] = { 1, 0, 1, 0 }, k2[4] = { 2, 0, 0, 0 }, v2[4] = { 1, 0, 0, 0 }, o2[4];
    int w2[2] = { 0, 2 };
    pn_asr_buf Q2 = host(q2, 4), K2 = host(k2, 4), V2 = host(v2, 4), O2 = host(o2, 4);
    float e = expf(sqrtf(2.0f));
    CHECK(o->attn_window_bidir(NULL, &O2, &Q2, &K2, &V2, 2, 1, 2, w2, 1) == 0 && near(o2[0], e / (e + 1.0f), 1e-6f));
}

static void test_pe(const pn_asr_ops *o)
{
    float x[3 * 4] = { 0 };
    int starts[2] = { 0, 2 };
    pn_asr_buf X = host(x, 12);
    CHECK(o->sinusoid_pe_add(NULL, &X, 3, 4, starts, 2) == 0);
    /* token 0 and token 2 are position 0: sin 0 = 0, cos 0 = 1; token 1 is position 1, f_0 = 1, f_1 = 1e-4 */
    CHECK(x[0] == 0.0f && x[2] == 1.0f && x[8] == 0.0f && x[10] == 1.0f);
    CHECK(near(x[4], sinf(1.0f), 1e-6f) && near(x[5], sinf(1e-4f), 1e-9f) && near(x[6], cosf(1.0f), 1e-6f));
}


static float *rnd(size_t n, unsigned seed, float scale)
{
    float *v = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        seed = seed * 1664525u + 1013904223u;
        v[i] = scale * ((float)(seed >> 9) / 4194304.0f - 1.0f);
    }
    return v;
}

static pn_asr_weight mat(int rows, int cols, unsigned seed, float **keep, int *nk)
{
    float *v = rnd((size_t)rows * (size_t)cols, seed, 0.5f);
    keep[(*nk)++] = v;
    pn_asr_weight w = { v, NULL, PN_ASR_W_F32, rows, cols };
    return w;
}

static pn_asr_buf vec(int n, float value, unsigned seed, float **keep, int *nk)
{
    float *v = value != 0.0f ? malloc((size_t)n * sizeof(float)) : rnd((size_t)n, seed, 0.1f);
    for (int i = 0; value != 0.0f && i < n; i++)
        v[i] = value;
    keep[(*nk)++] = v;
    return host(v, (size_t)n);
}

/* 3 full chunks + a 50-frame tail = 46 tokens; windows of 2 chunks = 26 tokens: [0, 26) and [26, 46). */
static void test_tiny_encoder(const pn_asr_ops *o)
{
    pn_asr_hparams hp = { 16000, 400, 160, 8, 100, 200, 2, 4, 1, 2, 8, 6, 1500, 1e-5f, 0, 0, 0, 0, 0, 0, { 0, 0 } };
    pn_asr_encoder_weights w;
    float *keep[64];
    int nk = 0, n_frames = 350;
    memset(&w, 0, sizeof(w));
    w.conv[0] = mat(2, 9, 1, keep, &nk);
    w.conv[1] = mat(2, 18, 2, keep, &nk);
    w.conv[2] = mat(2, 18, 3, keep, &nk);
    for (int i = 0; i < 3; i++)
        w.conv_b[i] = vec(2, 0.0f, 10u + (unsigned)i, keep, &nk);
    w.conv_out = mat(4, 2, 4, keep, &nk);
    pn_asr_enc_layer *l = &w.layer[0];
    l->ln1_g = vec(4, 1.0f, 0, keep, &nk), l->ln1_b = vec(4, 0.0f, 20, keep, &nk);
    l->ln2_g = vec(4, 1.0f, 0, keep, &nk), l->ln2_b = vec(4, 0.0f, 21, keep, &nk);
    l->wq = mat(4, 4, 5, keep, &nk), l->wk = mat(4, 4, 6, keep, &nk), l->wv = mat(4, 4, 7, keep, &nk);
    l->wo = mat(4, 4, 8, keep, &nk), l->w1 = mat(8, 4, 9, keep, &nk), l->w2 = mat(4, 8, 11, keep, &nk);
    l->bq = vec(4, 0.0f, 22, keep, &nk), l->bk = vec(4, 0.0f, 23, keep, &nk), l->bv = vec(4, 0.0f, 24, keep, &nk);
    l->bo = vec(4, 0.0f, 25, keep, &nk), l->b1 = vec(8, 0.0f, 26, keep, &nk), l->b2 = vec(4, 0.0f, 27, keep, &nk);
    w.ln_post_g = vec(4, 1.0f, 0, keep, &nk), w.ln_post_b = vec(4, 0.0f, 28, keep, &nk);
    w.proj1 = mat(4, 4, 12, keep, &nk), w.proj2 = mat(6, 4, 13, keep, &nk);
    w.proj1_b = vec(4, 0.0f, 29, keep, &nk), w.proj2_b = vec(6, 0.0f, 30, keep, &nk);
    float *mel = rnd((size_t)8 * (size_t)n_frames, 99, 1.0f), *a = calloc(60 * 6, 4), *b = calloc(60 * 6, 4);
    int na = 0, nb = 0;
    CHECK(pn_asr_encode(o, &hp, &w, mel, n_frames, a, &na) == 0 && na == 46);
    for (int m = 0; m < 8; m++)   /* change only the tail chunk (frames 300..349, window 2) */
        mel[m * n_frames + 320] += 3.0f;
    CHECK(pn_asr_encode(o, &hp, &w, mel, n_frames, b, &nb) == 0 && nb == 46);
    CHECK(memcmp(a, b, 26 * 6 * sizeof(float)) == 0);                       /* window 1 never sees it */
    CHECK(memcmp(a + 26 * 6, b + 26 * 6, 20 * 6 * sizeof(float)) != 0);     /* window 2 does */
    for (int i = 0; i < 46 * 6; i++)
        CHECK(isfinite(a[i]));
    free(mel);
    free(a);
    free(b);
    for (int i = 0; i < nk; i++)
        free(keep[i]);
}


int main(void)
{
    const pn_asr_ops *o = pn_asr_ops_cpu();
    test_tokens();
    test_elementwise(o);
    test_gemm(o);
    test_conv(o);
    test_attention(o);
    test_pe(o);
    test_tiny_encoder(o);
    if (failures) {
        fprintf(stderr, "test_qwen3_asr_ops: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_qwen3_asr_ops: ok\n");
    return 0;
}
