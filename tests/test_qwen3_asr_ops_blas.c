/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_qwen3_asr_ops_blas.c
 * @brief  The fast CPU op table (qwen3_asr_ops_blas.c) against the C reference on random data: GEMM with F32 / BF16 /
 *         F16 / Q8_0 weights across a weight-tile boundary, with and without bias; the conv stem on two chunks; and
 *         which table a CPU load takes (PN_ASR_REF=1 = the reference). Bounds are f32 rounding of a reordered sum.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdint.h>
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

static uint32_t g_seed = 12345u;

static float rnd(void)
{
    g_seed = g_seed * 1664525u + 1013904223u;
    return (float)((g_seed >> 8) & 0xffffu) / 32768.0f - 1.0f;
}

static uint16_t to_bf16(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

static uint16_t to_f16(float f)   /* normal range only: the test values are in [-1, 1) */
{
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int e = (int)((u >> 23) & 0xffu) - 127 + 15;
    if (e <= 0)
        return (uint16_t)s;
    return (uint16_t)(s | (uint32_t)e << 10 | ((u >> 13) & 0x3ffu));
}

/* A random [rows][cols] weight stored as `t` (bytes owned by the caller). */
static void *make_weight(pn_asr_weight *w, pn_asr_wtype t, int rows, int cols)
{
    size_t n = (size_t)rows * (size_t)cols;
    void *p = NULL;
    if (t == PN_ASR_W_F32) {
        float *f = malloc(n * sizeof(float));
        for (size_t i = 0; i < n; i++)
            f[i] = rnd();
        p = f;
    } else if (t == PN_ASR_W_BF16 || t == PN_ASR_W_F16) {
        uint16_t *h = malloc(n * sizeof(uint16_t));
        for (size_t i = 0; i < n; i++)
            h[i] = t == PN_ASR_W_BF16 ? to_bf16(rnd()) : to_f16(rnd());
        p = h;
    } else {
        unsigned char *q = malloc(n / 32 * 34);
        for (size_t b = 0; b < n / 32; b++) {
            uint16_t d = to_f16(0.01f);
            q[b * 34] = (unsigned char)(d & 0xff);
            q[b * 34 + 1] = (unsigned char)(d >> 8);
            for (int j = 0; j < 32; j++)
                q[b * 34 + 2 + (size_t)j] = (unsigned char)(int8_t)(rnd() * 127.0f);
        }
        p = q;
    }
    *w = (pn_asr_weight){ p, NULL, t, rows, cols };
    return p;
}

static float *rand_vec(size_t n)
{
    float *v = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++)
        v[i] = rnd();
    return v;
}

/* max |fast - ref| over max(1, |ref|), the elementwise relative error */
static double max_rel(const float *a, const float *b, size_t n)
{
    double m = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]) / fmax(1.0, fabs((double)b[i]));
        m = d > m ? d : m;
    }
    return m;
}

static void test_gemm(const pn_asr_ops *ref, const pn_asr_ops *fast)
{
    const int rows = 37, in = 96, out = 300;   /* 300 > the 256-row weight tile */
    for (int t = PN_ASR_W_F32; t <= PN_ASR_W_Q8_0; t++) {
        for (int with_bias = 0; with_bias < 2; with_bias++) {
            pn_asr_weight w;
            void *wb = make_weight(&w, (pn_asr_wtype)t, out, in);
            float *x = rand_vec((size_t)rows * in), *bias = rand_vec(out);
            float *y0 = calloc((size_t)rows * out, sizeof(float)), *y1 = calloc((size_t)rows * out, sizeof(float));
            pn_asr_buf xb = { x, (size_t)rows * in }, bb = { bias, (size_t)out };
            pn_asr_buf yb0 = { y0, (size_t)rows * out }, yb1 = { y1, (size_t)rows * out };
            CHECK(ref->gemm_bias(ref->ctx, &yb0, &xb, &w, with_bias ? &bb : NULL, rows) == 0);
            CHECK(fast->gemm_bias(fast->ctx, &yb1, &xb, &w, with_bias ? &bb : NULL, rows) == 0);
            double e = max_rel(y1, y0, (size_t)rows * out);
            if (e > 1e-5)
                fprintf(stderr, "gemm type %d bias %d: max rel %.3g\n", t, with_bias, e);
            CHECK(e <= 1e-5);
            free(wb);
            free(x);
            free(bias);
            free(y0);
            free(y1);
        }
    }
}

static void test_stem(const pn_asr_ops *ref, const pn_asr_ops *fast)
{
    enum { N = 2, CH = 8, NM = 16, CF = 20, D = 12 };
    int h2 = ((NM + 1) / 2 + 1) / 2, h3 = (h2 + 1) / 2, w3 = (((CF + 1) / 2 + 1) / 2 + 1) / 2;
    pn_asr_encoder_weights *w = calloc(1, sizeof(*w));
    void *keep[7];
    keep[0] = make_weight(&w->conv[0], PN_ASR_W_BF16, CH, 9);
    keep[1] = make_weight(&w->conv[1], PN_ASR_W_BF16, CH, CH * 9);
    keep[2] = make_weight(&w->conv[2], PN_ASR_W_BF16, CH, CH * 9);
    keep[3] = make_weight(&w->conv_out, PN_ASR_W_BF16, D, CH * h3);
    for (int i = 0; i < 3; i++) {
        keep[4 + i] = rand_vec(CH);
        w->conv_b[i] = (pn_asr_buf){ keep[4 + i], CH };
    }
    float *mel = rand_vec((size_t)N * NM * CF);
    size_t ny = (size_t)N * (size_t)w3 * D;
    float *y0 = calloc(ny, sizeof(float)), *y1 = calloc(ny, sizeof(float));
    pn_asr_buf mb = { mel, (size_t)N * NM * CF }, yb0 = { y0, ny }, yb1 = { y1, ny };
    CHECK(ref->stem(ref->ctx, &yb0, &mb, w, N, NM, CF) == 0);
    CHECK(fast->stem(fast->ctx, &yb1, &mb, w, N, NM, CF) == 0);
    double e = max_rel(y1, y0, ny);
    if (e > 1e-5)
        fprintf(stderr, "stem: max rel %.3g\n", e);
    CHECK(e <= 1e-5);
    for (int i = 0; i < 7; i++)
        free(keep[i]);
    free(w);
    free(mel);
    free(y0);
    free(y1);
}

int main(void)
{
    const pn_asr_ops *ref = pn_asr_ops_cpu(), *fast = pn_asr_ops_cpu_fast();
#ifdef USE_BLAS
    CHECK(strcmp(fast->name, "cpu-blas") == 0);
#else
    CHECK(fast == ref);   /* no BLAS: the fast table is the reference */
#endif
    unsetenv("PN_ASR_REF");
    CHECK(pn_asr_ops_host() == fast);
    setenv("PN_ASR_REF", "1", 1);
    CHECK(pn_asr_ops_host() == ref);
    test_gemm(ref, fast);
    test_stem(ref, fast);
    if (failures) {
        fprintf(stderr, "test_qwen3_asr_ops_blas: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_qwen3_asr_ops_blas: ok (%s)\n", fast->name);
    return 0;
}
