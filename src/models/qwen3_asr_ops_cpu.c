/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_ops_cpu.c
 * @brief  The C reference backend of the Qwen3-ASR encoder op table: host buffers, f32 math in a fixed order
 *         (sums run over the input index ascending), weights read in their storage type (F32 / BF16 / F16 / Q8_0).
 *
 * @status Done (reference order; the fast CPU path is qwen3_asr_ops_blas.c).
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "qwen3_asr.h"

static float bf16_f32(uint16_t h)
{
    uint32_t x = (uint32_t)h << 16;
    float f;
    memcpy(&f, &x, 4);
    return f;
}

static float f16_f32(uint16_t h)
{
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu, x;
    if (e == 0x1f) {
        x = s | 0x7f800000u | (m << 13);
    } else if (e == 0) {
        if (m == 0) {
            x = s;
        } else {
            int sh = 0;
            while (!(m & 0x400u)) {
                m <<= 1;
                sh++;
            }
            x = s | (uint32_t)(113 - sh) << 23 | (m & 0x3ffu) << 13;
        }
    } else {
        x = s | (e + 112u) << 23 | m << 13;
    }
    float f;
    memcpy(&f, &x, 4);
    return f;
}

/* Row `o` of a weight as f32 into dst[cols]. Q8_0: blocks of 32 = f16 scale + 32 int8. */
/* PN_ASR_BF16_ACT=1, parity runs only: gemm and conv inputs rounded to bf16 first (nearest even, as ggml's fp32_to_bf16),
 * as llama.cpp's BF16 matmuls take them, to measure that rounding's share of the gap to the llama.cpp reference. */
static int bf16_act(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("PN_ASR_BF16_ACT");
        on = e && e[0] == '1';
    }
    return on;
}

static float *bf16_round_copy(const float *x, size_t n)
{
    float *c = malloc(n * sizeof(float));
    for (size_t i = 0; c && i < n; i++) {
        uint32_t u;
        memcpy(&u, &x[i], 4);
        u = (u & 0x7fffffffu) > 0x7f800000u ? u | 0x00400000u : (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
        memcpy(&c[i], &u, 4);
    }
    return c;
}

static void weight_row(const pn_asr_weight *w, int o, float *dst)
{
    size_t c = (size_t)w->cols;
    switch (w->type) {
    case PN_ASR_W_F32:
        memcpy(dst, (const float *)w->host + (size_t)o * c, c * sizeof(float));
        break;
    case PN_ASR_W_BF16: {
        const uint16_t *r = (const uint16_t *)w->host + (size_t)o * c;
        for (size_t i = 0; i < c; i++)
            dst[i] = bf16_f32(r[i]);
        break;
    }
    case PN_ASR_W_F16: {
        const uint16_t *r = (const uint16_t *)w->host + (size_t)o * c;
        for (size_t i = 0; i < c; i++)
            dst[i] = f16_f32(r[i]);
        break;
    }
    case PN_ASR_W_Q8_0: {
        const unsigned char *r = (const unsigned char *)w->host + (size_t)o * (c / 32) * 34;
        for (size_t b = 0; b < c / 32; b++) {
            float d = f16_f32((uint16_t)(r[b * 34] | r[b * 34 + 1] << 8));
            for (int j = 0; j < 32; j++)
                dst[b * 32 + (size_t)j] = d * (float)(int8_t)r[b * 34 + 2 + (size_t)j];
        }
        break;
    }
    }
}

void pn_asr_cpu_weight_rows(const pn_asr_weight *w, int r0, int n, float *dst)
{
    for (int i = 0; i < n; i++)
        weight_row(w, r0 + i, dst + (size_t)i * (size_t)w->cols);
}

static int cpu_alloc(void *ctx, pn_asr_buf *b, size_t n)
{
    (void)ctx;
    b->p = calloc(n ? n : 1, sizeof(float));
    b->n = n;
    return b->p ? 0 : -1;
}

static void cpu_release(void *ctx, pn_asr_buf *b)
{
    (void)ctx;
    free(b->p);
    b->p = NULL;
    b->n = 0;
}

static int cpu_upload(void *ctx, pn_asr_buf *dst, const float *src, size_t n)
{
    (void)ctx;
    if (n > dst->n)
        return -1;
    memcpy(dst->p, src, n * sizeof(float));
    return 0;
}

static int cpu_download(void *ctx, float *dst, const pn_asr_buf *src, size_t n)
{
    (void)ctx;
    if (n > src->n)
        return -1;
    memcpy(dst, src->p, n * sizeof(float));
    return 0;
}

static int cpu_upload_weight(void *ctx, pn_asr_weight *w)
{
    (void)ctx;
    (void)w;
    return 0;
}

static int cpu_gemm_bias(void *ctx, pn_asr_buf *y, const pn_asr_buf *x, const pn_asr_weight *w, const pn_asr_buf *b,
                         int rows)
{
    (void)ctx;
    size_t in = (size_t)w->cols, out = (size_t)w->rows;
    if (x->n < (size_t)rows * in || y->n < (size_t)rows * out)
        return -1;
    float *wr = malloc(in * sizeof(float)), *xc = bf16_act() ? bf16_round_copy(x->p, (size_t)rows * in) : NULL;
    if (!wr || (bf16_act() && !xc)) {
        free(wr);
        free(xc);
        return -1;
    }
    const float *xs = xc ? xc : x->p, *bias = b ? b->p : NULL;
    float *ys = y->p;
    for (size_t o = 0; o < out; o++) {
        weight_row(w, (int)o, wr);
        for (int r = 0; r < rows; r++) {
            const float *xr = xs + (size_t)r * in;
            float acc = 0.0f;
            for (size_t i = 0; i < in; i++)
                acc += wr[i] * xr[i];
            ys[(size_t)r * out + o] = bias ? acc + bias[o] : acc;
        }
    }
    free(wr);
    free(xc);
    return 0;
}

static int cpu_layer_norm_bias(void *ctx, pn_asr_buf *y, const pn_asr_buf *x, const pn_asr_buf *g, const pn_asr_buf *b,
                               int rows, int d, float eps)
{
    (void)ctx;
    for (int r = 0; r < rows; r++) {
        const float *xr = (const float *)x->p + (size_t)r * (size_t)d;
        float *yr = (float *)y->p + (size_t)r * (size_t)d, mean = 0.0f, var = 0.0f;
        for (int i = 0; i < d; i++)
            mean += xr[i];
        mean /= (float)d;
        for (int i = 0; i < d; i++)
            var += (xr[i] - mean) * (xr[i] - mean);
        var /= (float)d;
        float inv = 1.0f / sqrtf(var + eps);
        for (int i = 0; i < d; i++)
            yr[i] = (xr[i] - mean) * inv * ((const float *)g->p)[i] + ((const float *)b->p)[i];
    }
    return 0;
}

static int cpu_gelu_erf(void *ctx, pn_asr_buf *x, size_t n)
{
    (void)ctx;
    float *v = x->p;
    for (size_t i = 0; i < n; i++)
        v[i] = 0.5f * v[i] * (1.0f + erff(v[i] * 0.70710678118654752f));
    return 0;
}

static int cpu_add(void *ctx, pn_asr_buf *y, const pn_asr_buf *a, size_t n)
{
    (void)ctx;
    float *ys = y->p;
    const float *as = a->p;
    for (size_t i = 0; i < n; i++)
        ys[i] += as[i];
    return 0;
}

int pn_asr_cpu_conv3x3s2_gelu(pn_asr_buf *y, const pn_asr_buf *x, const pn_asr_weight *w, const pn_asr_buf *b, int n,
                              int c_in, int h, int w_in)
{
    int c_out = w->rows, ho = (h + 1) / 2, wo = (w_in + 1) / 2;
    size_t nx = (size_t)n * (size_t)c_in * (size_t)h * (size_t)w_in;
    float *wr = malloc((size_t)w->cols * sizeof(float)), *xc = bf16_act() ? bf16_round_copy(x->p, nx) : NULL;
    if (!wr || (bf16_act() && !xc) || w->cols != c_in * 9 ||
        y->n < (size_t)n * (size_t)c_out * (size_t)ho * (size_t)wo) {
        free(wr);
        free(xc);
        return -1;
    }
    const float *xs = xc ? xc : x->p, *bias = b->p;
    float *ys = y->p;
    for (int oc = 0; oc < c_out; oc++) {
        weight_row(w, oc, wr);
        for (int s = 0; s < n; s++) {
            for (int oy = 0; oy < ho; oy++) {
                for (int ox = 0; ox < wo; ox++) {
                    float acc = 0.0f;
                    for (int ic = 0; ic < c_in; ic++) {
                        const float *plane = xs + ((size_t)s * (size_t)c_in + (size_t)ic) * (size_t)h * (size_t)w_in;
                        for (int ky = 0; ky < 3; ky++) {
                            int iy = 2 * oy - 1 + ky;
                            for (int kx = 0; kx < 3 && iy >= 0 && iy < h; kx++) {
                                int ix = 2 * ox - 1 + kx;
                                if (ix >= 0 && ix < w_in)
                                    acc += wr[ic * 9 + ky * 3 + kx] * plane[(size_t)iy * (size_t)w_in + (size_t)ix];
                            }
                        }
                    }
                    acc += bias[oc];
                    ys[(((size_t)s * (size_t)c_out + (size_t)oc) * (size_t)ho + (size_t)oy) * (size_t)wo + (size_t)ox] =
                        0.5f * acc * (1.0f + erff(acc * 0.70710678118654752f));
                }
            }
        }
    }
    free(wr);
    free(xc);
    return 0;
}

/* The stem on host buffers: three reference conv layers (NCHW), the (t, c * f3 + f) flatten, conv_out. */
static int cpu_stem(void *ctx, pn_asr_buf *y, const pn_asr_buf *mel, const pn_asr_encoder_weights *w, int n, int nm,
                    int cf)
{
    int ch = w->conv[0].rows, h1 = (nm + 1) / 2, w1 = (cf + 1) / 2, h2 = (h1 + 1) / 2, w2 = (w1 + 1) / 2;
    int h3 = (h2 + 1) / 2, w3 = (w2 + 1) / 2, rc = -1;
    size_t s1 = (size_t)n * (size_t)ch * (size_t)h1 * (size_t)w1, s2 = (size_t)n * (size_t)ch * (size_t)h2 * (size_t)w2;
    size_t s3 = (size_t)n * (size_t)ch * (size_t)h3 * (size_t)w3;
    pn_asr_buf b1 = { malloc(s1 * sizeof(float)), s1 }, b2 = { malloc(s2 * sizeof(float)), s2 };
    pn_asr_buf b3 = { malloc(s3 * sizeof(float)), s3 }, flat = { malloc(s3 * sizeof(float)), s3 };
    if (!b1.p || !b2.p || !b3.p || !flat.p || pn_asr_cpu_conv3x3s2_gelu(&b1, mel, &w->conv[0], &w->conv_b[0], n, 1, nm, cf) ||
        pn_asr_cpu_conv3x3s2_gelu(&b2, &b1, &w->conv[1], &w->conv_b[1], n, ch, h1, w1) ||
        pn_asr_cpu_conv3x3s2_gelu(&b3, &b2, &w->conv[2], &w->conv_b[2], n, ch, h2, w2))
        goto out;
    const float *f3 = b3.p;
    float *ff = flat.p;
    for (int c = 0; c < n; c++)   /* (chunk, k, f, t) -> (chunk, t, k * h3 + f) */
        for (int t = 0; t < w3; t++)
            for (int k = 0; k < ch; k++)
                for (int f = 0; f < h3; f++)
                    ff[(((size_t)c * (size_t)w3 + (size_t)t) * (size_t)ch + (size_t)k) * (size_t)h3 + (size_t)f] =
                        f3[(((size_t)c * (size_t)ch + (size_t)k) * (size_t)h3 + (size_t)f) * (size_t)w3 + (size_t)t];
    rc = cpu_gemm_bias(ctx, y, &flat, &w->conv_out, NULL, n * w3);
out:
    free(b1.p);
    free(b2.p);
    free(b3.p);
    free(flat.p);
    return rc;
}

static int cpu_attn_window_bidir(void *ctx, pn_asr_buf *out, const pn_asr_buf *q, const pn_asr_buf *k,
                                 const pn_asr_buf *v, int n_tok, int n_head, int head_dim, const int *win, int n_win)
{
    (void)ctx;
    int d = n_head * head_dim, max_len = 0;
    for (int w = 0; w < n_win; w++)
        max_len = win[w + 1] - win[w] > max_len ? win[w + 1] - win[w] : max_len;
    float *p = malloc((size_t)(max_len ? max_len : 1) * sizeof(float)), scale = 1.0f / sqrtf((float)head_dim);
    if (!p || win[n_win] != n_tok) {
        free(p);
        return -1;
    }
    const float *qs = q->p, *ks = k->p, *vs = v->p;
    float *os = out->p;
    for (int w = 0; w < n_win; w++) {
        for (int hh = 0; hh < n_head; hh++) {
            for (int t = win[w]; t < win[w + 1]; t++) {
                const float *qt = qs + (size_t)t * (size_t)d + (size_t)hh * (size_t)head_dim;
                float mx = -1e30f, sum = 0.0f;
                for (int s = win[w]; s < win[w + 1]; s++) {
                    const float *ksv = ks + (size_t)s * (size_t)d + (size_t)hh * (size_t)head_dim;
                    float dot = 0.0f;
                    for (int i = 0; i < head_dim; i++)
                        dot += qt[i] * ksv[i];
                    p[s - win[w]] = dot * scale;
                    mx = p[s - win[w]] > mx ? p[s - win[w]] : mx;
                }
                for (int s = 0; s < win[w + 1] - win[w]; s++)
                    sum += (p[s] = expf(p[s] - mx));
                float *ot = os + (size_t)t * (size_t)d + (size_t)hh * (size_t)head_dim;
                for (int i = 0; i < head_dim; i++) {
                    float acc = 0.0f;
                    for (int s = win[w]; s < win[w + 1]; s++)
                        acc += p[s - win[w]] * vs[(size_t)s * (size_t)d + (size_t)hh * (size_t)head_dim + (size_t)i];
                    ot[i] = acc / sum;
                }
            }
        }
    }
    free(p);
    return 0;
}

static int cpu_sinusoid_pe_add(void *ctx, pn_asr_buf *x, int n_tok, int d, const int *chunk_start, int n_chunks)
{
    (void)ctx;
    int half = d / 2;
    float *xs = x->p;
    double inc = log(10000.0) / (double)(half - 1);
    for (int c = 0; c < n_chunks; c++) {
        int end = c + 1 < n_chunks ? chunk_start[c + 1] : n_tok;
        for (int t = chunk_start[c]; t < end; t++) {
            float pos = (float)(t - chunk_start[c]);
            for (int i = 0; i < half; i++) {
                float st = pos * (float)exp(-inc * (double)i);
                xs[(size_t)t * (size_t)d + (size_t)i] += sinf(st);
                xs[(size_t)t * (size_t)d + (size_t)(half + i)] += cosf(st);
            }
        }
    }
    return 0;
}

static const pn_asr_ops CPU_OPS = {
    "cpu", NULL, cpu_alloc, cpu_release, cpu_upload, cpu_download, cpu_upload_weight, cpu_gemm_bias,
    cpu_layer_norm_bias, cpu_gelu_erf, cpu_add, cpu_stem, cpu_attn_window_bidir, cpu_sinusoid_pe_add,
    0,
};

const pn_asr_ops *pn_asr_ops_cpu(void)
{
    return &CPU_OPS;
}
