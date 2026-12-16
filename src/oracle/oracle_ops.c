/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   oracle_ops.c
 * @brief  ggml CPU op numerics (baseline x86-64 build), bit for bit.
 *
 * Read from ggml-cpu at llama.cpp 74e7f44: vec.h / vec.cpp (scalar and __SSE2__ branches),
 * ops.cpp (rms_norm, soft_max, rope), arch/x86/quants.c + ggml-quants.c (Q8_0), ggml-impl.h
 * (fp16 / bf16 conversions). Built in the oracle archive: no -ffast-math, no FP contraction.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "oracle_ops.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "oracle_libm.h"

#if defined(__FAST_MATH__)
#error "oracle_ops.c must be built without -ffast-math (see ORACLE_CFLAGS)"
#endif

#define Q8_0_BLOCK 32
#define Q8_0_BYTES 34

static uint32_t bits_of(float f) { uint32_t u; memcpy(&u, &f, sizeof(u)); return u; }
static float float_of(uint32_t u) { float f; memcpy(&f, &u, sizeof(f)); return f; }

uint16_t pn_oracle_fp32_to_fp16(float f) {
    const float scale_to_inf = 0x1.0p+112f, scale_to_zero = 0x1.0p-110f;
    float base = (fabsf(f) * scale_to_inf) * scale_to_zero;
    const uint32_t w = bits_of(f), shl1_w = w + w, sign = w & 0x80000000u;
    uint32_t bias = shl1_w & 0xFF000000u;
    if (bias < 0x71000000u)
        bias = 0x71000000u;
    base = float_of((bias >> 1) + 0x07800000u) + base;
    const uint32_t b = bits_of(base);
    const uint32_t nonsign = ((b >> 13) & 0x00007C00u) + (b & 0x00000FFFu);
    return (uint16_t)((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}

float pn_oracle_fp16_to_fp32(uint16_t h) {
    const uint32_t w = (uint32_t)h << 16, sign = w & 0x80000000u, two_w = w + w;
    const float normalized = float_of((two_w >> 4) + (0xE0u << 23)) * 0x1.0p-112f;
    const float denormalized = float_of((two_w >> 17) | (126u << 23)) - 0.5f;
    const uint32_t r = sign | (two_w < (1u << 27) ? bits_of(denormalized) : bits_of(normalized));
    return float_of(r);
}

uint16_t pn_oracle_fp32_to_bf16(float f) {
    const uint32_t u = bits_of(f);
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return (uint16_t)((u >> 16) | 64);
    return (uint16_t)((u + (0x7fffu + ((u >> 16) & 1))) >> 16);
}

float pn_oracle_bf16_to_fp32(uint16_t h) { return float_of((uint32_t)h << 16); }

float pn_oracle_round_fp16(float x) { return pn_oracle_fp16_to_fp32(pn_oracle_fp32_to_fp16(x)); }

float pn_oracle_vexpf(float x) {
    const float r = 0x1.8p23f;
    const float z = x * 0x1.715476p+0f + r;
    const float n = z - r;
    const float b = (x - n * 0x1.62e4p-1f) - n * 0x1.7f7d1cp-20f;
    const uint32_t e = bits_of(z) << 23;
    const float k = float_of(e + bits_of(1.0f));
    const int c = fabsf(n) > 126.0f;
    const float u = b * b;
    const float p1 = 0x1.0e4020p-7f * b + 0x1.573e2ep-5f, p2 = 0x1.555e66p-3f * b + 0x1.fffdb6p-2f;
    const float j = (p1 * u + p2) * u + 0x1.ffffecp-1f * b;
    if (!c)
        return j * k + k;
    const uint32_t g = n <= 0.0f ? 0x82000000u : 0u;
    const float s1 = float_of(g + 0x7f000000u);
    const float s2 = float_of(e - g);
    if (fabsf(n) > 192.0f)
        return s1 * s1;
    return (s2 * j + s2) * s1;
}

static float vsilu(float x) { return x / (1.0f + pn_oracle_vexpf(0.0f - x)); }

float pn_oracle_silu(float x) { return x / (1.0f + pn_oracle_expf(-x)); }

float pn_oracle_sigmoid(float x) { return 1.0f / (1.0f + pn_oracle_expf(-x)); }

float pn_oracle_softplus(float x) { return x > 20.0f ? x : pn_oracle_log1pf(pn_oracle_expf(x)); }

void pn_oracle_silu_row(int n, float *y, const float *x) {
    const int nv = n - n % 4;   /* whole SSE2 vectors */
    int i = 0;
    for (; i < nv; i++)
        y[i] = vsilu(x[i]);
    for (; i < n; i++)
        y[i] = pn_oracle_silu(x[i]);
}

void pn_oracle_swiglu_row(int n, float *y, const float *x, const float *g) {
    const int nv = n - n % 4;
    int i = 0;
    for (; i < nv; i++)
        y[i] = vsilu(x[i]) * g[i];
    for (; i < n; i++)
        y[i] = pn_oracle_silu(x[i]) * g[i];
}

void pn_oracle_soft_max_row(int n, float *y, const float *x) {
    float max = -INFINITY;
    for (int i = 0; i < n; i++)
        max = max > x[i] ? max : x[i];
    double sum = 0.0;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        float v[4];
        for (int l = 0; l < 4; l++)
            y[i + l] = v[l] = pn_oracle_vexpf(x[i + l] - max);
        sum += (double)((v[0] + v[1]) + (v[2] + v[3]));
    }
    for (; i < n; i++) {
        const float v = pn_oracle_expf(x[i] - max);
        sum += (double)v;
        y[i] = v;
    }
    const float inv = (float)(1.0 / sum);
    for (int k = 0; k < n; k++)
        y[k] *= inv;
}

void pn_oracle_rms_norm_row(int n, float eps, const float *x, const float *w, float *y) {
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        sum += (double)(x[i] * x[i]);
    const float mean = (float)(sum / n);
    const float scale = 1.0f / sqrtf(mean + eps);
    for (int i = 0; i < n; i++) {
        const float v = x[i] * scale;
        y[i] = w ? v * w[i] : v;
    }
}

float pn_oracle_dot_f32(int n, const float *x, const float *y) {
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        sum += (double)(x[i] * y[i]);
    return (float)sum;
}

float pn_oracle_sum_f32(int n, const float *x) {
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        sum += (double)x[i];
    return (float)sum;
}

float pn_oracle_dot_f16(int n, const uint16_t *x, const uint16_t *y) {
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        sum += (double)(pn_oracle_fp16_to_fp32(x[i]) * pn_oracle_fp16_to_fp32(y[i]));
    return (float)sum;
}

float pn_oracle_dot_f16_f32(int n, const uint16_t *x, const float *y) {
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        sum += (double)(pn_oracle_fp16_to_fp32(x[i]) * y[i]);
    return (float)sum;
}

void pn_oracle_quantize_q8_0(int n, const float *x, uint8_t *out) {
    for (int b = 0; b < n / Q8_0_BLOCK; b++) {
        const float *v = x + (size_t)b * Q8_0_BLOCK;
        uint8_t *blk = out + (size_t)b * Q8_0_BYTES;
        float amax = 0.0f;
        for (int j = 0; j < Q8_0_BLOCK; j++)
            amax = amax > fabsf(v[j]) ? amax : fabsf(v[j]);
        const float d = amax / 127;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = pn_oracle_fp32_to_fp16(d);
        memcpy(blk, &dh, 2);
        for (int j = 0; j < Q8_0_BLOCK; j++)
            blk[2 + j] = (uint8_t)(int8_t)roundf(v[j] * id);
    }
}

/* ggml_vec_dot_q8_0_q8_0, scalar tail loop: per-block int sums, float accumulation. */
static float dot_q8_0(int n, const uint8_t *w, const uint8_t *x) {
    float sumf = 0.0f;
    for (int b = 0; b < n / Q8_0_BLOCK; b++) {
        const uint8_t *bw = w + (size_t)b * Q8_0_BYTES, *bx = x + (size_t)b * Q8_0_BYTES;
        uint16_t dw, dx;
        memcpy(&dw, bw, 2);
        memcpy(&dx, bx, 2);
        int sumi = 0;
        for (int j = 0; j < Q8_0_BLOCK; j++)
            sumi += (int8_t)bw[2 + j] * (int8_t)bx[2 + j];
        sumf += (float)sumi * (pn_oracle_fp16_to_fp32(dw) * pn_oracle_fp16_to_fp32(dx));
    }
    return sumf;
}

static float dot_bf16(int n, const uint16_t *w, const uint16_t *x) {
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        sum += (double)(pn_oracle_bf16_to_fp32(w[i]) * pn_oracle_bf16_to_fp32(x[i]));
    return (float)sum;
}

size_t pn_oracle_matvec_scratch_bytes(int n) {
    const size_t q8 = (size_t)(n / Q8_0_BLOCK + 1) * Q8_0_BYTES, half = (size_t)n * 2;
    return q8 > half ? q8 : half;
}

typedef struct {
    const pn_qweight *w;
    const void *xc;     /* the activation as the weight type dots it (Q8_0 / bf16 / f16 / f32) */
    float *y;
} matvec_job;

static void matvec_rows(void *ctx, int lo, int hi) {
    const matvec_job *j = ctx;
    const pn_qweight *w = j->w;
    const int n = w->cols;
    const uint8_t *base = (const uint8_t *)w->data;
    for (int r = lo; r < hi; r++) {
        const uint8_t *row = base + (size_t)r * w->row_stride;
        switch (w->type) {
        case GGUF_QUANT_Q8_0:
            j->y[r] = dot_q8_0(n, row, (const uint8_t *)j->xc);
            break;
        case GGUF_QUANT_BF16:
            j->y[r] = dot_bf16(n, (const uint16_t *)row, (const uint16_t *)j->xc);
            break;
        case GGUF_QUANT_F16:
            j->y[r] = pn_oracle_dot_f16(n, (const uint16_t *)row, (const uint16_t *)j->xc);
            break;
        default:
            j->y[r] = pn_oracle_dot_f32(n, (const float *)row, (const float *)j->xc);
            break;
        }
    }
}

int pn_oracle_matvec_pool(pn_oracle_pool *pool, const pn_qweight *w, const float *x, float *y,
                          void *scratch) {
    const int n = w->cols;
    uint16_t *h = (uint16_t *)scratch;
    matvec_job j = { w, scratch, y };
    switch (w->type) {
    case GGUF_QUANT_Q8_0:
        pn_oracle_quantize_q8_0(n, x, (uint8_t *)scratch);
        break;
    case GGUF_QUANT_BF16:
        for (int i = 0; i < n; i++)
            h[i] = pn_oracle_fp32_to_bf16(x[i]);
        break;
    case GGUF_QUANT_F16:
        for (int i = 0; i < n; i++)
            h[i] = pn_oracle_fp32_to_fp16(x[i]);
        break;
    case GGUF_QUANT_F32:
        j.xc = x;
        break;
    default:
        fprintf(stderr, "oracle: matvec: weight type %d not covered\n", (int)w->type);
        return -1;
    }
    /* rows are independent dots: threads change only who computes a row, never its bits */
    if ((long)w->rows * n >= PN_ORACLE_MATVEC_MT_MIN)
        pn_oracle_pool_for(pool, w->rows, matvec_rows, &j);
    else
        matvec_rows(&j, 0, w->rows);
    return 0;
}

int pn_oracle_matvec(const pn_qweight *w, const float *x, float *y, void *scratch) {
    return pn_oracle_matvec_pool(NULL, w, x, y, scratch);
}

void pn_oracle_rope_cache(int64_t pos, float base, int n_dims, float *cache) {
    const float theta_scale = pn_oracle_powf(base, -2.0f / (float)n_dims);
    float theta = (float)pos;
    for (int i0 = 0; i0 < n_dims; i0 += 2) {
        cache[i0] = pn_oracle_cosf(theta);
        cache[i0 + 1] = pn_oracle_sinf(theta);
        theta *= theta_scale;
    }
}

void pn_oracle_rope_neox(int n_dims, const float *cache, float *x) {
    const int off = n_dims / 2;
    for (int i0 = 0; i0 < n_dims; i0 += 2) {
        const int ic = i0 / 2;
        const float c = cache[i0], s = cache[i0 + 1];
        const float x0 = x[ic], x1 = x[ic + off];
        x[ic] = x0 * c - x1 * s;
        x[ic + off] = x0 * s + x1 * c;
    }
}
