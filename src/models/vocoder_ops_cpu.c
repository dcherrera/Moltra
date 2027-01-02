/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_ops_cpu.c
 * @brief  CPU backend of the vocoder op table: convolutions and linear layers (time-tiled
 *         im2col + sgemm when built with USE_BLAS, vectorisable loops otherwise), elementwise
 *         ops, norms, the LSTM and attention. The harmonic source and the STFT pair are in
 *         vocoder_ops_cpu_dsp.c.
 *
 * Reductions run in a fixed order per build (norm statistics and softmax sums in double), so a
 * run is repeatable; BLAS and loop builds agree to float rounding, not bit for bit.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "vocoder_ops.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "vocoder_ops_cpu_internal.h"

#ifdef USE_BLAS
#if defined(__APPLE__)
#include <vecLib/cblas_new.h>   /* BLAS and vForce only: Accelerate.h's vector helpers do not build with gcc */
#include <vecLib/vForce.h>
#else
#include <cblas.h>
#endif
#define VOC_TIME_TILE 2048
#define VOC_T_TILE 512       /* transposed conv: input frames per GEMM */
#define VOC_GEMM_MIN 64      /* cin_g x cout_g below this (depthwise, tiny) stays on the loops */
#define VOC_SIN_BLOCK 1024
#endif

/* ---- memory ------------------------------------------------------------------------------ */

static int cpu_alloc(pn_vbuf *b, size_t count)
{
    b->ptr = calloc(count ? count : 1, sizeof(float));
    b->count = b->ptr ? count : 0;
    return b->ptr ? 0 : -1;
}

static void cpu_release(pn_vbuf *b)
{
    free(b->ptr);
    b->ptr = NULL;
    b->count = 0;
}

static int cpu_upload(pn_vbuf *dst, const float *src, size_t count)
{
    if (dst->count < count)
        return -1;
    memcpy(dst->ptr, src, sizeof(float) * count);
    return 0;
}

static int cpu_download(float *dst, const pn_vbuf *src, size_t count)
{
    if (src->count < count)
        return -1;
    memcpy(dst, src->ptr, sizeof(float) * count);
    return 0;
}

/* ---- convolutions ------------------------------------------------------------------------- */

static int one_if_zero(int v)
{
    return v ? v : 1;
}

#ifdef USE_BLAS
/* One group, one time tile [t0, t0 + nt): col[ci * K + k][j] = x[ci][(t0 + j) * s - pad + k * d]. */
static void conv1d_tile_blas(const pn_voc_conv1d *p, const float *x, const float *w, float *y,
                             int cin_g, int cout_g, int t0, int nt, float *col)
{
    int s = one_if_zero(p->stride), d = one_if_zero(p->dilation), K = p->kernel;

    for (int ci = 0; ci < cin_g; ci++) {
        const float *xr = x + (size_t)ci * p->t_in;
        for (int k = 0; k < K; k++) {
            float *cr = col + ((size_t)ci * K + k) * nt;
            for (int j = 0; j < nt; j++) {
                long src = (long)(t0 + j) * s - p->pad_left + (long)k * d;
                cr[j] = (src >= 0 && src < p->t_in) ? xr[src] : 0.0f;
            }
        }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, cout_g, nt, cin_g * K, 1.0f, w, cin_g * K,
                col, nt, 1.0f, y + t0, p->t_out);
}

/* Stride 1, one time tile: y += sum_k W_k X[:, t + k d], K GEMMs over one zero-padded copy of the tile's input
 * (xp[ci][u] = x[ci][t0 - pad + u], u < nt + (K - 1) d) instead of a K-times larger im2col. wk = W packed as
 * [K][cout_g][cin_g]. */
static void conv1d_tile_shift_blas(const pn_voc_conv1d *p, const float *x, const float *wk, float *y, int cin_g,
                                   int cout_g, int t0, int nt, float *xp)
{
    int d = one_if_zero(p->dilation), K = p->kernel;
    long lp = nt + (long)(K - 1) * d, src0 = (long)t0 - p->pad_left;

    for (int ci = 0; ci < cin_g; ci++) {
        const float *xr = x + (size_t)ci * p->t_in;
        float *pr = xp + (size_t)ci * lp;
        long lo = src0 < 0 ? -src0 : 0, hi = p->t_in - src0;

        lo = lo < lp ? lo : lp;
        hi = hi < lp ? hi : lp;
        hi = hi > lo ? hi : lo;
        memset(pr, 0, sizeof(float) * (size_t)lo);
        if (hi > lo)
            memcpy(pr + lo, xr + src0 + lo, sizeof(float) * (size_t)(hi - lo));
        memset(pr + hi, 0, sizeof(float) * (size_t)(lp - hi));
    }
    for (int k = 0; k < K; k++)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, cout_g, nt, cin_g, 1.0f,
                    wk + (size_t)k * cout_g * cin_g, cin_g, xp + (long)k * d, (int)lp, 1.0f, y + t0, p->t_out);
}

/* The shifted-GEMM path for one group: 0, or -1 (no memory; the caller falls back). */
static int conv1d_group_shift_blas(const pn_voc_conv1d *p, const float *x, const float *w, float *y, int cin_g,
                                   int cout_g)
{
    int d = one_if_zero(p->dilation), K = p->kernel;
    float *wk = malloc(sizeof(float) * (size_t)K * cout_g * cin_g);
    float *xp = malloc(sizeof(float) * (size_t)cin_g * (VOC_TIME_TILE + (size_t)(K - 1) * d));

    if (!wk || !xp) {
        free(wk);
        free(xp);
        return -1;
    }
    for (int co = 0; co < cout_g; co++)
        for (int ci = 0; ci < cin_g; ci++)
            for (int k = 0; k < K; k++)
                wk[((size_t)k * cout_g + co) * cin_g + ci] = w[((size_t)co * cin_g + ci) * K + k];
    for (int t0 = 0; t0 < p->t_out; t0 += VOC_TIME_TILE) {
        int nt = p->t_out - t0 < VOC_TIME_TILE ? p->t_out - t0 : VOC_TIME_TILE;
        conv1d_tile_shift_blas(p, x, wk, y, cin_g, cout_g, t0, nt, xp);
    }
    free(wk);
    free(xp);
    return 0;
}

/* Transposed conv, one group, by input-time tiles: col = W^T X (cout_g K x nt), then each col row added into y
 * at t = t_in s + k - pad. 0, or -1 (no memory; the caller falls back). */
static int conv_t1d_group_blas(const pn_voc_conv_t1d *p, const float *x, const float *w, float *y, int cin_g,
                               int cout_g)
{
    int s = one_if_zero(p->stride), K = p->kernel, ck = cout_g * K;
    float *col = malloc(sizeof(float) * (size_t)ck * VOC_T_TILE);

    if (!col)
        return -1;
    for (int t0 = 0; t0 < p->t_in; t0 += VOC_T_TILE) {
        int nt = p->t_in - t0 < VOC_T_TILE ? p->t_in - t0 : VOC_T_TILE;

        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, ck, nt, cin_g, 1.0f, w, ck, x + t0, p->t_in, 0.0f,
                    col, nt);
        for (int co = 0; co < cout_g; co++) {
            float *yr = y + (size_t)co * p->t_out;
            for (int k = 0; k < K; k++) {
                const float *cr = col + ((size_t)co * K + k) * nt;
                long base = (long)t0 * s + k - p->pad_left;   /* t = base + j s */
                long jlo = base >= 0 ? 0 : (-base + s - 1) / s;
                long jhi = p->t_out - 1 - base < 0 ? -1 : (p->t_out - 1 - base) / s;

                jhi = jhi < nt ? jhi : nt - 1;
                for (long j = jlo; j <= jhi; j++)
                    yr[base + j * s] += cr[j];
            }
        }
    }
    free(col);
    return 0;
}
#endif

static void conv1d_group(const pn_voc_conv1d *p, const float *x, const float *w, float *y, int cin_g,
                         int cout_g, float *scratch)
{
#ifdef USE_BLAS
    if (one_if_zero(p->stride) == 1 && cin_g * cout_g >= VOC_GEMM_MIN &&
        conv1d_group_shift_blas(p, x, w, y, cin_g, cout_g) == 0)
        return;
    for (int t0 = 0; t0 < p->t_out; t0 += VOC_TIME_TILE) {
        int nt = p->t_out - t0 < VOC_TIME_TILE ? p->t_out - t0 : VOC_TIME_TILE;
        conv1d_tile_blas(p, x, w, y, cin_g, cout_g, t0, nt, scratch);
    }
#else
    int s = one_if_zero(p->stride), d = one_if_zero(p->dilation), K = p->kernel;

    (void)scratch;
    for (int co = 0; co < cout_g; co++) {
        float *yr = y + (size_t)co * p->t_out;
        for (int ci = 0; ci < cin_g; ci++) {
            const float *xr = x + (size_t)ci * p->t_in;
            const float *wr = w + ((size_t)co * cin_g + ci) * K;
            for (int k = 0; k < K; k++) {
                float wk = wr[k];
                long off = (long)k * d - p->pad_left;
                /* valid t: 0 <= t * s + off < t_in */
                long lo = off >= 0 ? 0 : (-off + s - 1) / s;
                long hi = (p->t_in - 1 - off) < 0 ? -1 : (p->t_in - 1 - off) / s;
                if (hi >= p->t_out)
                    hi = p->t_out - 1;
                if (s == 1) {
                    const float *xs = xr + off;
                    for (long t = lo; t <= hi; t++)
                        yr[t] += wk * xs[t];
                } else {
                    for (long t = lo; t <= hi; t++)
                        yr[t] += wk * xr[t * s + off];
                }
            }
        }
    }
#endif
}

static void cpu_conv1d(const pn_voc_conv1d *p, const pn_vbuf *x, const pn_vbuf *w, const pn_vbuf *bias,
                       pn_vbuf *y)
{
    int groups = one_if_zero(p->groups), cin_g = p->c_in / groups, cout_g = p->c_out / groups;
    float *scratch = NULL;

#ifdef USE_BLAS
    scratch = malloc(sizeof(float) * (size_t)cin_g * p->kernel * VOC_TIME_TILE);
    if (!scratch)
        return;
#endif
    for (int b = 0; b < p->batch; b++) {
        const float *xb = x->ptr + (size_t)b * p->c_in * p->t_in;
        float *yb = y->ptr + (size_t)b * p->c_out * p->t_out;

        for (int co = 0; co < p->c_out; co++) {
            float v = bias && bias->ptr ? bias->ptr[co] : 0.0f;
            for (int t = 0; t < p->t_out; t++)
                yb[(size_t)co * p->t_out + t] = v;
        }
        for (int g = 0; g < groups; g++)
            conv1d_group(p, xb + (size_t)g * cin_g * p->t_in,
                         w->ptr + (size_t)g * cout_g * cin_g * p->kernel,
                         yb + (size_t)g * cout_g * p->t_out, cin_g, cout_g, scratch);
    }
    free(scratch);
}

static void cpu_conv_transpose1d(const pn_voc_conv_t1d *p, const pn_vbuf *x, const pn_vbuf *w,
                                 const pn_vbuf *bias, pn_vbuf *y)
{
    int groups = one_if_zero(p->groups), s = one_if_zero(p->stride), K = p->kernel;
    int cin_g = p->c_in / groups, cout_g = p->c_out / groups;

    for (int b = 0; b < p->batch; b++) {
        const float *xb = x->ptr + (size_t)b * p->c_in * p->t_in;
        float *yb = y->ptr + (size_t)b * p->c_out * p->t_out;

        for (int co = 0; co < p->c_out; co++) {
            float v = bias && bias->ptr ? bias->ptr[co] : 0.0f;
            for (int t = 0; t < p->t_out; t++)
                yb[(size_t)co * p->t_out + t] = v;
        }
        for (int g = 0; g < groups; g++) {
#ifdef USE_BLAS
            if (cin_g * cout_g >= VOC_GEMM_MIN &&
                conv_t1d_group_blas(p, xb + (size_t)g * cin_g * p->t_in, w->ptr + (size_t)g * cin_g * cout_g * K,
                                    yb + (size_t)g * cout_g * p->t_out, cin_g, cout_g) == 0)
                continue;
#endif
            for (int ci = 0; ci < cin_g; ci++) {
                const float *xr = xb + (size_t)(g * cin_g + ci) * p->t_in;
                for (int co = 0; co < cout_g; co++) {
                    const float *wr = w->ptr + ((size_t)(g * cin_g + ci) * cout_g + co) * K;
                    float *yr = yb + (size_t)(g * cout_g + co) * p->t_out;
                    for (int k = 0; k < K; k++) {
                        float wk = wr[k];
                        for (int t_in = 0; t_in < p->t_in; t_in++) {
                            long t = (long)t_in * s + k - p->pad_left;
                            if (t >= 0 && t < p->t_out)
                                yr[t] += wk * xr[t_in];
                        }
                    }
                }
            }
        }
    }
}

static void cpu_conv2d(const pn_voc_conv2d *p, const pn_vbuf *x, const pn_vbuf *w, const pn_vbuf *bias,
                       pn_vbuf *y)
{
    int groups = one_if_zero(p->groups), sh = one_if_zero(p->stride_h), sw = one_if_zero(p->stride_w);
    int cin_g = p->c_in / groups, cout_g = p->c_out / groups;
    size_t plane_in = (size_t)p->h_in * p->w_in, plane_out = (size_t)p->h_out * p->w_out;

    for (int b = 0; b < p->batch; b++) {
        for (int co = 0; co < p->c_out; co++) {
            int g = co / cout_g;
            float *yp = y->ptr + ((size_t)b * p->c_out + co) * plane_out;
            for (int oh = 0; oh < p->h_out; oh++) {
                for (int ow = 0; ow < p->w_out; ow++) {
                    float acc = bias && bias->ptr ? bias->ptr[co] : 0.0f;
                    for (int ci = 0; ci < cin_g; ci++) {
                        const float *xp = x->ptr + ((size_t)b * p->c_in + g * cin_g + ci) * plane_in;
                        const float *wp = w->ptr + (((size_t)co * cin_g + ci) * p->kh) * p->kw;
                        for (int i = 0; i < p->kh; i++) {
                            int ih = oh * sh - p->pad_h + i;
                            if (ih < 0 || ih >= p->h_in)
                                continue;
                            for (int j = 0; j < p->kw; j++) {
                                int iw = ow * sw - p->pad_w + j;
                                if (iw >= 0 && iw < p->w_in)
                                    acc += wp[i * p->kw + j] * xp[(size_t)ih * p->w_in + iw];
                            }
                        }
                    }
                    yp[(size_t)oh * p->w_out + ow] = acc;
                }
            }
        }
    }
}

static void cpu_linear(int rows, int in, int out, const pn_vbuf *x, const pn_vbuf *w, const pn_vbuf *bias,
                       pn_vbuf *y)
{
    for (int r = 0; r < rows; r++)
        for (int o = 0; o < out; o++)
            y->ptr[(size_t)r * out + o] = bias && bias->ptr ? bias->ptr[o] : 0.0f;
#ifdef USE_BLAS
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, out, in, 1.0f, x->ptr, in, w->ptr, in, 1.0f,
                y->ptr, out);
#else
    for (int r = 0; r < rows; r++) {
        const float *xr = x->ptr + (size_t)r * in;
        for (int o = 0; o < out; o++) {
            const float *wr = w->ptr + (size_t)o * in;
            float acc = 0.0f;
            for (int i = 0; i < in; i++)
                acc += xr[i] * wr[i];
            y->ptr[(size_t)r * out + o] += acc;
        }
    }
#endif
}

/* ---- elementwise -------------------------------------------------------------------------- */

static float act_one(pn_voc_act act, float param, float v)
{
    switch (act) {
    case PN_VOC_ACT_NONE: return v;
    case PN_VOC_ACT_LEAKY_RELU: return v >= 0.0f ? v : v * param;
    case PN_VOC_ACT_RELU: return v > 0.0f ? v : 0.0f;
    case PN_VOC_ACT_TANH: return tanhf(v);
    case PN_VOC_ACT_SIGMOID: return 1.0f / (1.0f + expf(-v));
    case PN_VOC_ACT_MISH: {
        float sp = v > 20.0f ? v : log1pf(expf(v));
        return v * tanhf(sp);
    }
    case PN_VOC_ACT_GELU_ERF: return 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
    case PN_VOC_ACT_GELU_TANH:
        return 0.5f * v * (1.0f + tanhf(0.79788456080286536f * (v + 0.044715f * v * v * v)));
    case PN_VOC_ACT_EXP: return expf(v);
    case PN_VOC_ACT_SIN: return sinf(v);
    case PN_VOC_ACT_SILU: return v / (1.0f + expf(-v));
    case PN_VOC_ACT_CLAMP: return v > param ? param : v < -param ? -param : v;
    }
    return v;
}

static void cpu_act(pn_voc_act act, float param, size_t n, const pn_vbuf *x, pn_vbuf *y)
{
    for (size_t i = 0; i < n; i++)
        y->ptr[i] = act_one(act, param, x->ptr[i]);
}

static void cpu_snake(const pn_voc_snake *p, const pn_vbuf *x, const pn_vbuf *alpha, const pn_vbuf *beta,
                      pn_vbuf *y)
{
    for (int b = 0; b < p->batch; b++) {
        for (int c = 0; c < p->channels; c++) {
            float a = alpha->ptr[c], d = p->has_beta ? beta->ptr[c] : a;
            size_t base = ((size_t)b * p->channels + c) * p->t;
            float inv;

            if (p->log_scale) {
                a = expf(a);
                d = expf(d);
            }
            inv = 1.0f / (d + p->eps);
#if defined(USE_BLAS) && defined(__APPLE__)
            /* vForce's vectorised sin over blocks (the generator's snakes are most of a chunk's sin calls) */
            for (int t0 = 0; t0 < p->t; t0 += VOC_SIN_BLOCK) {
                float s[VOC_SIN_BLOCK];
                int n = p->t - t0 < VOC_SIN_BLOCK ? p->t - t0 : VOC_SIN_BLOCK;
                const float *xs = x->ptr + base + t0;
                float *ys = y->ptr + base + t0;

                for (int i = 0; i < n; i++)
                    s[i] = a * xs[i];
                vvsinf(s, s, &n);
                for (int i = 0; i < n; i++)
                    ys[i] = xs[i] + inv * s[i] * s[i];
            }
#else
            for (int t = 0; t < p->t; t++) {
                float v = x->ptr[base + t], s = sinf(a * v);
                y->ptr[base + t] = v + inv * s * s;
            }
#endif
        }
    }
}

static void cpu_axpbz(size_t n, float a, const pn_vbuf *x, float b, const pn_vbuf *z, pn_vbuf *y)
{
    if (z && z->ptr) {
        for (size_t i = 0; i < n; i++)
            y->ptr[i] = a * x->ptr[i] + b * z->ptr[i];
    } else {
        for (size_t i = 0; i < n; i++)
            y->ptr[i] = a * x->ptr[i] + b;
    }
}

static void cpu_mul(size_t n, const pn_vbuf *x, const pn_vbuf *z, pn_vbuf *y)
{
    for (size_t i = 0; i < n; i++)
        y->ptr[i] = x->ptr[i] * z->ptr[i];
}

static void cpu_channel_affine(int batch, int channels, int t, const pn_vbuf *x, const pn_vbuf *scale,
                               const pn_vbuf *shift, pn_vbuf *y)
{
    for (int b = 0; b < batch; b++) {
        for (int c = 0; c < channels; c++) {
            float sc = scale && scale->ptr ? scale->ptr[c] : 1.0f;
            float sh = shift && shift->ptr ? shift->ptr[c] : 0.0f;
            size_t base = ((size_t)b * channels + c) * t;
            for (int i = 0; i < t; i++)
                y->ptr[base + i] = x->ptr[base + i] * sc + sh;
        }
    }
}

const pn_voc_ops *pn_voc_ops_cpu(void)
{
    static const pn_voc_ops ops = {
        .name = "cpu",
        .alloc = cpu_alloc,
        .release = cpu_release,
        .upload = cpu_upload,
        .download = cpu_download,
        .conv1d = cpu_conv1d,
        .conv_transpose1d = cpu_conv_transpose1d,
        .conv2d = cpu_conv2d,
        .linear = cpu_linear,
        .act = cpu_act,
        .snake = cpu_snake,
        .axpbz = cpu_axpbz,
        .mul = cpu_mul,
        .channel_affine = cpu_channel_affine,
        .instance_norm = pn_voc_cpu_instance_norm,
        .layer_norm_cf = pn_voc_cpu_layer_norm_cf,
        .layer_norm_cl = pn_voc_cpu_layer_norm_cl,
        .group_norm = pn_voc_cpu_group_norm,
        .lstm_seq = pn_voc_cpu_lstm_seq,
        .attn = pn_voc_cpu_attn,
        .transpose = pn_voc_cpu_transpose,
        .upsample_nearest = pn_voc_cpu_upsample_nearest,
        .interp_linear = pn_voc_cpu_interp_linear,
        .pad_reflect = pn_voc_cpu_pad_reflect,
        .concat_rows = pn_voc_cpu_concat_rows,
        .sinegen = pn_voc_cpu_sinegen,
        .stft_mag_phase = pn_voc_cpu_stft_mag_phase,
        .istft_head = pn_voc_cpu_istft_head,
        .rms_norm = pn_voc_cpu_rms_norm,
        .rope_neox = pn_voc_cpu_rope_neox,
        .gather_rows = pn_voc_cpu_gather_rows,
    };
    return &ops;
}

void pn_voc_fold_weight_norm(float *w, const float *g, const float *v, int out, size_t per_out)
{
    for (int o = 0; o < out; o++) {
        const float *vr = v + (size_t)o * per_out;
        double norm = 0.0;

        for (size_t i = 0; i < per_out; i++)
            norm += (double)vr[i] * vr[i];
        norm = sqrt(norm);
        for (size_t i = 0; i < per_out; i++)
            w[(size_t)o * per_out + i] = (float)(g[o] * (double)vr[i] / norm);
    }
}

void pn_voc_fold_batch_norm(float *w, float *bias, const float *mean, const float *var,
                            const float *gamma, const float *beta, float eps, int out, size_t per_out)
{
    for (int o = 0; o < out; o++) {
        double k = (double)gamma[o] / sqrt((double)var[o] + eps);

        for (size_t i = 0; i < per_out; i++)
            w[(size_t)o * per_out + i] = (float)(w[(size_t)o * per_out + i] * k);
        bias[o] = (float)((bias[o] - (double)mean[o]) * k + beta[o]);
    }
}
