/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_ops.h
 * @brief  The 1-D op table shared by the speech vocoders (Kokoro's iSTFTNet, Chatterbox's S3Gen
 *         and HiFT, the voice encoders) and the music VAE: convolutions, activations, norms,
 *         LSTM, linear, attention, resampling, the harmonic source and the STFT pair. Model code
 *         calls only this table, so the same model file runs on every backend.
 * @status None
 * @issues None
 * @todo   None
 *
 * Conventions (every backend):
 *   - Tensors are pn_vbuf handles (host or device memory), f32, channel-first [B][C][T]
 *     unless an op says otherwise ("channel-last" = [B][T][C] / [N][C]).
 *   - conv1d weight [C_out][C_in / groups][K]; conv_transpose1d weight [C_in][C_out / groups][K]
 *     (the PyTorch layouts); bias [C_out] or NULL. Padding is pad_left plus the caller's t_out:
 *     input samples outside [0, t_in) read as 0, which covers symmetric, causal and "same".
 *   - Weight norm and eval-mode batch norm are folded at load (pn_voc_fold_weight_norm,
 *     pn_voc_fold_batch_norm), so the table sees plain weights.
 *   - Randomness comes in as buffers (uniform phases, normal noise): an op never draws numbers.
 */
#ifndef PN_MODELS_VOCODER_OPS_H
#define PN_MODELS_VOCODER_OPS_H

#include <stddef.h>

typedef struct {
    float *ptr;      /* host or device pointer, per the backend that allocated it */
    size_t count;    /* floats */
} pn_vbuf;

typedef struct {
    int batch, c_in, t_in, c_out, kernel;
    int stride, dilation, groups;  /* 0 means 1 */
    int pad_left, t_out;
} pn_voc_conv1d;

typedef struct {
    int batch, c_in, t_in, c_out, kernel;
    int stride, groups;            /* 0 means 1 */
    int pad_left;                  /* PyTorch padding: output t maps to full-length t + pad_left */
    int t_out;                     /* (t_in - 1) * stride - 2 * padding + kernel + output_padding */
} pn_voc_conv_t1d;

typedef struct {
    int batch, c_in, h_in, w_in, c_out, kh, kw;
    int stride_h, stride_w, pad_h, pad_w, groups;  /* 0 stride / groups mean 1 */
    int h_out, w_out;
} pn_voc_conv2d;

typedef enum {
    PN_VOC_ACT_NONE = 0,
    PN_VOC_ACT_LEAKY_RELU,   /* param = slope */
    PN_VOC_ACT_RELU,
    PN_VOC_ACT_TANH,
    PN_VOC_ACT_SIGMOID,
    PN_VOC_ACT_MISH,         /* x * tanh(softplus(x)) */
    PN_VOC_ACT_GELU_ERF,
    PN_VOC_ACT_GELU_TANH,
    PN_VOC_ACT_EXP,
    PN_VOC_ACT_SIN,
    PN_VOC_ACT_SILU,         /* x * sigmoid(x) */
    PN_VOC_ACT_CLAMP         /* clamp to [-param, param] */
} pn_voc_act;

typedef struct {
    int batch, channels, t;
    int log_scale;   /* alpha (and beta) stored as logs: use exp() of them */
    int has_beta;    /* snake-beta: divide by beta instead of alpha */
    float eps;       /* added to the divisor: 0 (Kokoro), 1e-9 (HiFT, ACE-Step) */
} pn_voc_snake;

typedef struct {
    int batch, channels, t;
    float eps;
} pn_voc_norm;

typedef enum {
    PN_VOC_SINEGEN_KOKORO = 0,  /* frame-rate phase cumsum, linear interpolation up (iSTFTNet) */
    PN_VOC_SINEGEN_HIFT = 1     /* sample-rate phase cumsum, random start phase (HiFT / NSF) */
} pn_voc_sinegen_mode;

typedef struct {
    pn_voc_sinegen_mode mode;
    int frames;            /* f0 values, one per frame */
    int upsample;          /* samples per frame (Kokoro 300, HiFT 480) */
    int harmonics;         /* fundamental + overtones (9) */
    float sample_rate, sine_amp, noise_std, voiced_threshold;
} pn_voc_sinegen;

typedef struct {
    int batch, n_fft, hop, frames;  /* centred, periodic Hann(n_fft) */
    float mag_max;                  /* clip exp(log-magnitude) at this (HiFT 100), 0 = none */
    float out_limit;                /* clamp the waveform to +-limit (HiFT 0.99), 0 = none */
} pn_voc_istft;

typedef struct {
    int heads, t_q, t_k, dim;  /* q [t_q][heads * dim], k / v [t_k][heads * dim], out [t_q][heads * dim]:
                                * the channel-last rows a linear layer produces, head h at h * dim */
    float scale;               /* usually 1 / sqrt(dim) */
} pn_voc_attn;

typedef struct pn_voc_ops {
    const char *name;

    /* memory */
    int (*alloc)(pn_vbuf *b, size_t count);                 /* zeroed */
    void (*release)(pn_vbuf *b);
    int (*upload)(pn_vbuf *dst, const float *src, size_t count);
    int (*download)(float *dst, const pn_vbuf *src, size_t count);

    /* convolutions */
    void (*conv1d)(const pn_voc_conv1d *p, const pn_vbuf *x, const pn_vbuf *w, const pn_vbuf *bias,
                   pn_vbuf *y);
    void (*conv_transpose1d)(const pn_voc_conv_t1d *p, const pn_vbuf *x, const pn_vbuf *w,
                             const pn_vbuf *bias, pn_vbuf *y);
    void (*conv2d)(const pn_voc_conv2d *p, const pn_vbuf *x, const pn_vbuf *w, const pn_vbuf *bias,
                   pn_vbuf *y);
    /* y[n][o] = sum_i x[n][i] w[o][i] + bias[o] (channel-last rows) */
    void (*linear)(int rows, int in, int out, const pn_vbuf *x, const pn_vbuf *w, const pn_vbuf *bias,
                   pn_vbuf *y);

    /* elementwise (in place allowed: y may be x) */
    void (*act)(pn_voc_act act, float param, size_t n, const pn_vbuf *x, pn_vbuf *y);
    void (*snake)(const pn_voc_snake *p, const pn_vbuf *x, const pn_vbuf *alpha, const pn_vbuf *beta,
                  pn_vbuf *y);
    /* y = a * x + b * z  (z may be NULL: y = a * x + b) */
    void (*axpbz)(size_t n, float a, const pn_vbuf *x, float b, const pn_vbuf *z, pn_vbuf *y);
    void (*mul)(size_t n, const pn_vbuf *x, const pn_vbuf *z, pn_vbuf *y);
    /* y[b][c][t] = x[b][c][t] * scale[c] + shift[c] (either may be NULL): biases, folded norms */
    void (*channel_affine)(int batch, int channels, int t, const pn_vbuf *x, const pn_vbuf *scale,
                           const pn_vbuf *shift, pn_vbuf *y);

    /* norms */
    /* per (b, c) over t; gamma / beta per [b][c] (AdaIN: pass 1 + gamma) or NULL for none */
    void (*instance_norm)(const pn_voc_norm *p, const pn_vbuf *x, const pn_vbuf *gamma,
                          const pn_vbuf *beta, pn_vbuf *y);
    /* channel-first: normalise over c for each (b, t); gamma / beta [channels] */
    void (*layer_norm_cf)(const pn_voc_norm *p, const pn_vbuf *x, const pn_vbuf *gamma,
                          const pn_vbuf *beta, pn_vbuf *y);
    /* channel-last rows [n][channels] (p->t = rows); gamma / beta [channels] */
    void (*layer_norm_cl)(const pn_voc_norm *p, const pn_vbuf *x, const pn_vbuf *gamma,
                          const pn_vbuf *beta, pn_vbuf *y);
    void (*group_norm)(const pn_voc_norm *p, int groups, const pn_vbuf *x, const pn_vbuf *gamma,
                       const pn_vbuf *beta, pn_vbuf *y);

    /* LSTM, one direction over the whole sequence. gates_x [4H][t] = W_ih x + b_ih + b_hh
     * (channel-first, gate rows i, f, g, o); w_hh [4H][H]; writes h into rows
     * [out_row, out_row + H) of y [*][t]; reverse runs t from the end; zero initial state. */
    void (*lstm_seq)(int t, int hidden, int reverse, const pn_vbuf *gates_x, const pn_vbuf *w_hh,
                     pn_vbuf *y, int out_row);

    /* softmax(q k^T * scale + bias) v; bias [heads][t_q][t_k] or NULL (mask with -1e30, not -inf) */
    void (*attn)(const pn_voc_attn *p, const pn_vbuf *q, const pn_vbuf *k, const pn_vbuf *v,
                 const pn_vbuf *bias, pn_vbuf *out);

    /* y[b][c][r] = x[b][r][c] (rows x cols -> cols x rows, per batch) */
    void (*transpose)(int batch, int rows, int cols, const pn_vbuf *x, pn_vbuf *y);

    /* resampling along t ([rows][t_in] -> [rows][t_out]) */
    void (*upsample_nearest)(int rows, int t_in, int factor, const pn_vbuf *x, pn_vbuf *y);
    /* F.interpolate(mode="linear", align_corners=False) */
    void (*interp_linear)(int rows, int t_in, int t_out, const pn_vbuf *x, pn_vbuf *y);
    /* ReflectionPad1d((left, right)) */
    void (*pad_reflect)(int rows, int t, int left, int right, const pn_vbuf *x, pn_vbuf *y);
    /* y rows = x1 rows then x2 rows (channel concat), per batch */
    void (*concat_rows)(int batch, int rows1, int rows2, int t, const pn_vbuf *x1, const pn_vbuf *x2,
                        pn_vbuf *y);

    /* Harmonic source: f0 [frames] -> merged excitation [frames * upsample] =
     * tanh(sum_h merge_w[h] * s_h + merge_b), s_h = voiced ? amp * sin(phase_h) + noise_std * n
     * : amp / 3 * n. phases [harmonics] uniform in [-pi, pi) (HiFT; entry 0 unused), noise
     * [harmonics][samples] standard normal. uv (may be NULL) gets the voiced flag per sample. */
    void (*sinegen)(const pn_voc_sinegen *p, const pn_vbuf *f0, const pn_vbuf *phases,
                    const pn_vbuf *noise, const pn_vbuf *merge_w, float merge_b, pn_vbuf *out,
                    pn_vbuf *uv);
    /* x [b][t] -> mag, phase [b][n_fft/2 + 1][frames] (centred, reflect pad, periodic Hann) */
    void (*stft_mag_phase)(int batch, int n_fft, int hop, int t, const pn_vbuf *x, pn_vbuf *mag,
                           pn_vbuf *phase);
    /* x [b][2 * (n_fft/2 + 1)][frames]: rows [0, F) log-magnitude, rows [F, 2F) phase source;
     * spectrum = exp(lm) * e^(i sin(ph)) (iSTFTNet / HiFT heads) -> y [b][hop * (frames - 1)] */
    void (*istft_head)(const pn_voc_istft *p, const pn_vbuf *x, pn_vbuf *y);

    /* sequence models (Qwen3-TTS codec transformer), channel-last rows */
    /* y[r] = x[r] / sqrt(mean(x[r]^2) + eps) * w (in place allowed) */
    void (*rms_norm)(int rows, int dim, float eps, const pn_vbuf *x, const pn_vbuf *w, pn_vbuf *y);
    /* in place on x [rows][heads * dim]: NEOX (rotate-half) RoPE, row r at position pos0 + r, theta */
    void (*rope_neox)(int rows, int heads, int dim, int pos0, float theta, pn_vbuf *x);
    /* y[r][:] (+)= table[ids[r]][:] for r < rows (ids on the host; accumulate 0 overwrites) */
    void (*gather_rows)(int rows, int dim, const pn_vbuf *table, const int *ids, int accumulate, pn_vbuf *y);
} pn_voc_ops;

/** The CPU backend (Accelerate / OpenBLAS GEMMs when built with USE_BLAS). */
const pn_voc_ops *pn_voc_ops_cpu(void);

/** w[o][...] = g[o] * v[o][...] / ||v[o]|| (norm over all but dim 0, in double). */
void pn_voc_fold_weight_norm(float *w, const float *g, const float *v, int out, size_t per_out);

/** Fold eval-mode BatchNorm (mean, var, gamma, beta, eps) into the conv weight + bias before it:
 *  w[o] *= gamma[o] / sqrt(var[o] + eps); bias[o] = (bias[o] - mean[o]) * that + beta[o]. */
void pn_voc_fold_batch_norm(float *w, float *bias, const float *mean, const float *var,
                            const float *gamma, const float *beta, float eps, int out, size_t per_out);

#endif /* PN_MODELS_VOCODER_OPS_H */
