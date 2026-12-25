/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_pn_dit_ops.c
 * @brief  The CPU DiT op table against naive references at the model's shapes: GEMM (F32 / BF16 /
 *         Q8_0 weights, bias) and attention (30 x 128 full, GQA 16/8 with a window and a key mask,
 *         one 512-wide head) vs double-precision loops; norms vs double; modulate / gated add /
 *         SwiGLU / SiLU / add / RoPE (interleaved and NEOX) bit-exact vs the formulas; the timestep
 *         embedding and RoPE tables; and GEMM / attention identical for 1 and 4 threads.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lib/test.h"

#include "../src/diffusion/pn_dit_host.h"
#include "../src/diffusion/pn_dit_ops.h"

static uint32_t g_seed = 1;

static float frand(void) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return (float)((g_seed >> 8) & 0xffffff) / 8388608.0f - 1.0f;
}

static pn_dit_buf *rand_buf(const pn_dit_ops *o, size_t n, float scale) {
    pn_dit_buf *b = o->alloc(o->backend, n);
    float *v = pn_dit_cpu_data(b);
    for (size_t i = 0; v && i < n; i++)
        v[i] = frand() * scale;
    return b;
}

static uint16_t bf16_of(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    return (uint16_t)((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
}

static float f32_of_bf16(uint16_t h) {
    uint32_t x = (uint32_t)h << 16;
    float f;
    memcpy(&f, &x, 4);
    return f;
}

/* Q8_0 encode (GGUF block: f16 scale + 32 int8) of n values; also the dequantised values into deq. */
static void q8_encode(const float *w, size_t n, uint8_t *blk, float *deq) {
    for (size_t b = 0; b < n / 32; b++) {
        float amax = 0;
        for (int j = 0; j < 32; j++)
            amax = fmaxf(amax, fabsf(w[b * 32 + j]));
        /* a scale that f16 holds exactly: 2^-k, so the dequantised value is exact */
        int e;
        frexpf(amax / 127.0f, &e);
        const float d = ldexpf(1.0f, e);
        const uint16_t dh = (uint16_t)((e + 15) << 10);   /* f16 bits of 2^e */
        memcpy(blk + b * 34, &dh, 2);
        for (int j = 0; j < 32; j++) {
            const int q = (int)lrintf(w[b * 32 + j] / d);
            blk[b * 34 + 2 + j] = (uint8_t)(int8_t)(q > 127 ? 127 : q < -127 ? -127 : q);
            deq[b * 32 + j] = d * (float)(int8_t)blk[b * 34 + 2 + j];
        }
    }
}

/* max |y - ref| / (sum |x| |w| row scale) over y[rows][out] vs double x W^T + b */
static double gemm_err(const float *x, const float *wf, const float *bias, const float *y, int rows, int in, int out) {
    double worst = 0;
    for (int r = 0; r < rows; r++) {
        for (int o = 0; o < out; o++) {
            double acc = bias ? bias[o] : 0, mag = 1e-30;
            for (int i = 0; i < in; i++) {
                acc += (double)x[(size_t)r * in + i] * wf[(size_t)o * in + i];
                mag += fabs((double)x[(size_t)r * in + i] * wf[(size_t)o * in + i]);
            }
            worst = fmax(worst, fabs(y[(size_t)r * out + o] - acc) / mag);
        }
    }
    return worst;
}

static void test_gemm(void) {
    const pn_dit_ops *o = pn_dit_ops_cpu(4);
    const int rows = 33, in = 3840, out = 640;
    pn_dit_buf *x = rand_buf(o, (size_t)rows * in, 1.0f), *y = o->alloc(o->backend, (size_t)rows * out);
    float *wf = malloc((size_t)out * in * 4), *wq = malloc((size_t)out * in * 4), *bias = malloc(out * 4);
    uint16_t *wb = malloc((size_t)out * in * 2);
    uint8_t *w8 = malloc((size_t)out * in / 32 * 34);
    ASSERT_TRUE(x && y && wf && wq && wb && w8 && bias);
    for (size_t i = 0; i < (size_t)out * in; i++) {
        wb[i] = bf16_of(frand() * 0.05f);
        wf[i] = f32_of_bf16(wb[i]);
    }
    for (int i = 0; i < out; i++)
        bias[i] = frand();
    q8_encode(wf, (size_t)out * in, w8, wq);
    const float *xv = pn_dit_cpu_cdata(x), *yv = pn_dit_cpu_cdata(y);
    pn_dit_weight w = { PN_DIT_W_F32, out, in, wf, bias };
    ASSERT_INT_EQ(0, o->gemm(o->backend, y, x, &w, rows));
    ASSERT_TRUE(gemm_err(xv, wf, bias, yv, rows, in, out) < 1e-5);
    w = (pn_dit_weight){ PN_DIT_W_BF16, out, in, wb, NULL };
    ASSERT_INT_EQ(0, o->gemm(o->backend, y, x, &w, rows));
    ASSERT_TRUE(gemm_err(xv, wf, NULL, yv, rows, in, out) < 1e-5);
    w = (pn_dit_weight){ PN_DIT_W_Q8_0, out, in, w8, NULL };
    ASSERT_INT_EQ(0, o->gemm(o->backend, y, x, &w, rows));
    ASSERT_TRUE(gemm_err(xv, wq, NULL, yv, rows, in, out) < 1e-5);
    /* thread count does not change the bits */
    float *keep = malloc((size_t)rows * out * 4);
    memcpy(keep, yv, (size_t)rows * out * 4);
    o = pn_dit_ops_cpu(1);
    ASSERT_INT_EQ(0, o->gemm(o->backend, y, x, &w, rows));
    ASSERT_TRUE(memcmp(keep, yv, (size_t)rows * out * 4) == 0);
    w.in = 33;   /* Q8_0 needs whole blocks */
    ASSERT_INT_EQ(-1, o->gemm(o->backend, y, x, &w, rows));
    o->free_buf(o->backend, x);
    o->free_buf(o->backend, y);
    free(wf), free(wq), free(wb), free(w8), free(bias), free(keep);
}

/* double reference attention; max |out - ref| */
static double attn_err(const float *q, const float *k, const float *v, const float *mask, const float *out,
                       const pn_dit_attn_shape *s) {
    const int hd = s->head_dim, g = s->heads / s->kv_heads;
    const double scale = 1.0 / sqrt((double)hd);
    double worst = 0, *p = malloc((size_t)s->rows_k * sizeof(double));
    for (int h = 0; h < s->heads; h++) {
        for (int i = 0; i < s->rows_q; i++) {
            double mx = -INFINITY, sum = 0;
            for (int t = 0; t < s->rows_k; t++) {
                double d = 0;
                for (int c = 0; c < hd; c++)
                    d += (double)q[((size_t)i * s->heads + h) * hd + c] * k[((size_t)t * s->kv_heads + h / g) * hd + c];
                int seen = (!mask || mask[t] != 0) && (s->window < 0 || abs(i - t) <= s->window);
                p[t] = seen ? d * scale : -INFINITY;
                mx = fmax(mx, p[t]);
            }
            for (int t = 0; t < s->rows_k; t++)
                sum += (p[t] = p[t] == -INFINITY ? 0 : exp(p[t] - mx));
            for (int c = 0; c < hd; c++) {
                double acc = 0;
                for (int t = 0; t < s->rows_k; t++)
                    acc += p[t] / sum * v[((size_t)t * s->kv_heads + h / g) * hd + c];
                worst = fmax(worst, fabs(acc - out[((size_t)i * s->heads + h) * hd + c]));
            }
        }
    }
    free(p);
    return worst;
}

static void attn_case(pn_dit_attn_shape s, int with_mask) {
    const pn_dit_ops *o = pn_dit_ops_cpu(4);
    const size_t qn = (size_t)s.rows_q * s.heads * s.head_dim, kn = (size_t)s.rows_k * s.kv_heads * s.head_dim;
    pn_dit_buf *q = rand_buf(o, qn, 2.0f), *k = rand_buf(o, kn, 2.0f), *v = rand_buf(o, kn, 1.0f);
    pn_dit_buf *out = o->alloc(o->backend, qn), *mask = with_mask ? rand_buf(o, s.rows_k, 1.0f) : NULL;
    float *mv = pn_dit_cpu_data(mask);
    for (int t = 0; mv && t < s.rows_k; t++)
        mv[t] = mv[t] > -0.5f;   /* about a quarter of the keys masked */
    s.key_mask = mask;
    ASSERT_INT_EQ(0, o->attn(o->backend, out, q, k, v, &s));
    ASSERT_TRUE(attn_err(pn_dit_cpu_cdata(q), pn_dit_cpu_cdata(k), pn_dit_cpu_cdata(v), mv, pn_dit_cpu_cdata(out), &s) <
                2e-5);
    float *keep = malloc(qn * 4);
    memcpy(keep, pn_dit_cpu_cdata(out), qn * 4);
    o = pn_dit_ops_cpu(1);
    ASSERT_INT_EQ(0, o->attn(o->backend, out, q, k, v, &s));
    ASSERT_TRUE(memcmp(keep, pn_dit_cpu_cdata(out), qn * 4) == 0);
    free(keep);
    o->free_buf(o->backend, q), o->free_buf(o->backend, k), o->free_buf(o->backend, v);
    o->free_buf(o->backend, out), o->free_buf(o->backend, mask);
}

static void test_attn_dit(void) { attn_case((pn_dit_attn_shape){ 288, 288, 30, 30, 128, -1, NULL, 0 }, 0); }
static void test_attn_gqa_window_mask(void) { attn_case((pn_dit_attn_shape){ 300, 300, 16, 8, 128, 128, NULL, 0 }, 1); }
static void test_attn_vae_mid(void) { attn_case((pn_dit_attn_shape){ 260, 260, 1, 1, 512, -1, NULL, 0 }, 0); }

static void test_norms(void) {
    const pn_dit_ops *o = pn_dit_ops_cpu(1);
    const int rows = 5, dim = 3840;
    pn_dit_buf *x = rand_buf(o, (size_t)rows * dim, 3.0f), *y = o->alloc(o->backend, (size_t)rows * dim);
    pn_dit_buf *g = rand_buf(o, dim, 1.0f);
    const float *xv = pn_dit_cpu_cdata(x), *gv = pn_dit_cpu_cdata(g), *yv = pn_dit_cpu_cdata(y);
    ASSERT_INT_EQ(0, o->rms_norm(o->backend, y, x, g, rows, dim, 1e-5f));
    for (int r = 0; r < rows; r++) {
        double ss = 0;
        for (int i = 0; i < dim; i++)
            ss += (double)xv[r * dim + i] * xv[r * dim + i];
        const double inv = 1.0 / sqrt(ss / dim + 1e-5);
        for (int i = 0; i < dim; i++)
            ASSERT_TRUE(fabs(yv[r * dim + i] - xv[r * dim + i] * inv * gv[i]) < 1e-5 * (1 + fabs(xv[r * dim + i] * inv)));
    }
    /* a row near eps in size: eps must be in the denominator */
    pn_dit_buf *tiny = rand_buf(o, dim, 3e-3f), *ty = o->alloc(o->backend, dim);
    ASSERT_INT_EQ(0, o->rms_norm(o->backend, ty, tiny, NULL, 1, dim, 1e-5f));
    double ts = 0;
    for (int i = 0; i < dim; i++)
        ts += (double)pn_dit_cpu_cdata(tiny)[i] * pn_dit_cpu_cdata(tiny)[i];
    ASSERT_TRUE(fabs(pn_dit_cpu_cdata(ty)[9] - pn_dit_cpu_cdata(tiny)[9] / sqrt(ts / dim + 1e-5)) < 1e-6);
    o->free_buf(o->backend, tiny), o->free_buf(o->backend, ty);
    ASSERT_INT_EQ(0, o->layer_norm(o->backend, y, x, rows, dim, 1e-6f));
    for (int r = 0; r < rows; r++) {
        double s = 0, ss = 0;
        for (int i = 0; i < dim; i++)
            s += xv[r * dim + i];
        for (int i = 0; i < dim; i++)
            ss += (xv[r * dim + i] - s / dim) * (xv[r * dim + i] - s / dim);
        for (int i = 0; i < dim; i++)
            ASSERT_TRUE(fabs(yv[r * dim + i] - (xv[r * dim + i] - s / dim) / sqrt(ss / dim + 1e-6)) < 1e-5);
    }
    /* per-head norm = rms_norm on each 128-value head */
    pn_dit_buf *h = o->alloc(o->backend, (size_t)rows * dim), *gh = rand_buf(o, 128, 1.0f), *ref = o->alloc(o->backend, 128);
    memcpy(pn_dit_cpu_data(h), xv, (size_t)rows * dim * 4);
    ASSERT_INT_EQ(0, o->head_rms_norm(o->backend, h, gh, rows, 30, 128, 1e-5f));
    pn_dit_buf *one = o->alloc(o->backend, 128);
    memcpy(pn_dit_cpu_data(one), xv + 7 * 128, 128 * 4);
    ASSERT_INT_EQ(0, o->rms_norm(o->backend, ref, one, gh, 1, 128, 1e-5f));
    ASSERT_TRUE(memcmp(pn_dit_cpu_cdata(ref), pn_dit_cpu_cdata(h) + 7 * 128, 128 * 4) == 0);
    o->free_buf(o->backend, x), o->free_buf(o->backend, y), o->free_buf(o->backend, g), o->free_buf(o->backend, h);
    o->free_buf(o->backend, gh), o->free_buf(o->backend, ref), o->free_buf(o->backend, one);
}

static void test_element_ops(void) {
    const pn_dit_ops *o = pn_dit_ops_cpu(1);
    const int rows = 3, dim = 3840;
    const size_t n = (size_t)rows * dim;
    pn_dit_buf *x = rand_buf(o, n, 2.0f), *y = rand_buf(o, n, 2.0f), *ada = rand_buf(o, 4 * (size_t)dim, 1.0f);
    float *x0 = malloc(n * 4);
    float *xv = pn_dit_cpu_data(x);
    const float *yv = pn_dit_cpu_cdata(y), *av = pn_dit_cpu_cdata(ada);
    memcpy(x0, xv, n * 4);
    ASSERT_INT_EQ(0, o->modulate(o->backend, x, ada, (size_t)dim, NULL, 0, 1, rows, dim));
    for (size_t i = 0; i < n; i++)
        ASSERT_TRUE(xv[i] == x0[i] * (1.0f + av[dim + i % dim]));
    memcpy(x0, xv, n * 4);
    ASSERT_INT_EQ(0, o->modulate(o->backend, x, ada, 0, ada, 2 * (size_t)dim, 0, rows, dim));
    for (size_t i = 0; i < n; i++)
        ASSERT_TRUE(xv[i] == x0[i] * av[i % dim] + av[2 * dim + i % dim]);
    memcpy(x0, xv, n * 4);
    ASSERT_INT_EQ(0, o->gated_add(o->backend, x, y, ada, 3 * (size_t)dim, 1, rows, dim));
    for (size_t i = 0; i < n; i++)
        ASSERT_TRUE(xv[i] == x0[i] + tanhf(av[3 * dim + i % dim]) * yv[i]);
    memcpy(x0, xv, n * 4);
    ASSERT_INT_EQ(0, o->swiglu(o->backend, x, x, y, n));
    for (size_t i = 0; i < n; i++)
        ASSERT_TRUE(xv[i] == x0[i] / (1.0f + expf(-x0[i])) * yv[i]);
    memcpy(x0, xv, n * 4);
    ASSERT_INT_EQ(0, o->add(o->backend, x, y, n));
    for (size_t i = 0; i < n; i++)
        ASSERT_TRUE(xv[i] == x0[i] + yv[i]);
    ASSERT_INT_EQ(-1, o->modulate(o->backend, x, ada, 3 * (size_t)dim + 1, NULL, 0, 1, rows, dim));
    o->free_buf(o->backend, x), o->free_buf(o->backend, y), o->free_buf(o->backend, ada);
    free(x0);
}

static void test_rope(void) {
    const pn_dit_ops *o = pn_dit_ops_cpu(1);
    const int rows = 4, heads = 3, hd = 128, half = 64;
    const int axes[3] = { 32, 48, 48 }, pos[12] = { 1, 0, 0, 2, 0, 0, 34, 1, 5, 0, 0, 0 };
    pn_dit_buf *c = o->alloc(o->backend, rows * half), *s = o->alloc(o->backend, rows * half);
    float *cv = pn_dit_cpu_data(c), *sv = pn_dit_cpu_data(s);
    ASSERT_INT_EQ(0, pn_dit_rope_table_axes(pos, rows, 3, axes, 256.0, cv, sv));
    /* row 2, pair 20 = axis 1 (h = 1), j = 4: angle 1 * 256^(-8/48) */
    ASSERT_TRUE(cv[2 * half + 20] == cosf((float)pow(256.0, -8.0 / 48.0)));
    ASSERT_TRUE(cv[3 * half + 5] == 1.0f && sv[3 * half + 5] == 0.0f);   /* pad token at (0, 0, 0) */
    for (int layout = 0; layout < 2; layout++) {
        pn_dit_buf *x = rand_buf(o, (size_t)rows * heads * hd, 1.0f);
        float *xv = pn_dit_cpu_data(x), *x0 = malloc((size_t)rows * heads * hd * 4);
        memcpy(x0, xv, (size_t)rows * heads * hd * 4);
        ASSERT_INT_EQ(0, o->rope(o->backend, x, c, s, rows, heads, hd, (pn_dit_rope_layout)layout));
        for (int r = 0; r < rows; r++) {
            for (int h = 0; h < heads; h++) {
                for (int p = 0; p < half; p++) {
                    const size_t b = ((size_t)r * heads + h) * hd;
                    const int i0 = layout ? p : 2 * p, i1 = layout ? p + half : 2 * p + 1;
                    const float cc = cv[r * half + p], ss = sv[r * half + p];
                    ASSERT_TRUE(xv[b + i0] == x0[b + i0] * cc - x0[b + i1] * ss);
                    ASSERT_TRUE(xv[b + i1] == x0[b + i0] * ss + x0[b + i1] * cc);
                }
            }
        }
        free(x0);
        o->free_buf(o->backend, x);
    }
    const int p1[2] = { 0, 7 };
    float c1[2 * 4], s1[2 * 4];
    ASSERT_INT_EQ(0, pn_dit_rope_table_1d(p1, 2, 8, 1e6f, c1, s1));
    ASSERT_TRUE(c1[4 + 1] == cosf(7.0f * (1.0f / powf(1e6f, 2.0f / 8.0f))));
    o->free_buf(o->backend, c), o->free_buf(o->backend, s);
}

static void test_timestep_embed(void) {
    float e[256];
    ASSERT_INT_EQ(0, pn_dit_timestep_embed(954.5454f, 256, 10000.0f, e));
    for (int k = 0; k < 128; k += 17) {
        const double f = exp(-log(10000.0) * k / 128.0);
        ASSERT_TRUE(fabs(e[k] - cos(954.5454 * f)) < 2e-4 && fabs(e[128 + k] - sin(954.5454 * f)) < 2e-4);
    }
    ASSERT_TRUE(e[0] == cosf(954.5454f) && e[128] == sinf(954.5454f));
    ASSERT_INT_EQ(-1, pn_dit_timestep_embed(1.0f, 255, 10000.0f, e));
}

int main(void) {
    printf("DiT op table (CPU) tests\n");
    RUN_TEST(gemm);
    RUN_TEST(attn_dit);
    RUN_TEST(attn_gqa_window_mask);
    RUN_TEST(attn_vae_mid);
    RUN_TEST(norms);
    RUN_TEST(element_ops);
    RUN_TEST(rope);
    RUN_TEST(timestep_embed);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
