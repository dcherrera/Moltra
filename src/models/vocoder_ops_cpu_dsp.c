/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_ops_cpu_dsp.c
 * @brief  CPU vocoder ops: instance / layer / group norm, the LSTM recurrence, attention,
 *         nearest / linear resampling, reflect pad, channel concat, the harmonic source
 *         (iSTFTNet and HiFT forms) and the STFT / iSTFT heads.
 * @status None
 * @issues None
 * @todo   None
 *
 * Harmonic source, as the reference models compute it (h = 1..harmonics, f0 nearest-upsampled
 * to the sample rate first):
 *   Kokoro: rad_i = frac(f0_i * h / sr) per frame; phase = 2 pi * upsample * cumsum(rad), then
 *           linearly interpolated (align_corners = False) up to the sample rate. (Its random
 *           start phase lands on a sample the 1/upsample linear downsample never reads, so it
 *           has no effect and no phase input is used.)
 *   HiFT:   theta = 2 pi * frac(cumsum over samples of f0 * h / sr) + phase_h (phase_1 = 0).
 *   both:   s = voiced ? amp * sin(.) + noise_std * n : amp / 3 * n; out = tanh(w . s + b).
 * Phases are accumulated in double.
 */
#include "vocoder_ops_cpu_internal.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../audio/stft.h"

#ifdef USE_BLAS
#if defined(__APPLE__)
#include <vecLib/cblas_new.h>   /* the BLAS header only: Accelerate.h's vector helpers do not build with gcc */
#else
#include <cblas.h>
#endif
#endif

/* ---- norms -------------------------------------------------------------------------------- */

static void mean_var(const float *x, size_t n, size_t stride, double *mean, double *var)
{
    double s = 0.0, ss = 0.0;

    for (size_t i = 0; i < n; i++)
        s += x[i * stride];
    s /= (double)n;
    for (size_t i = 0; i < n; i++) {
        double d = x[i * stride] - s;
        ss += d * d;
    }
    *mean = s;
    *var = ss / (double)n;
}

void pn_voc_cpu_instance_norm(const pn_voc_norm *p, const pn_vbuf *x, const pn_vbuf *gamma,
                              const pn_vbuf *beta, pn_vbuf *y)
{
    for (int b = 0; b < p->batch; b++) {
        for (int c = 0; c < p->channels; c++) {
            size_t row = (size_t)b * p->channels + c, base = row * p->t;
            double mean, var, inv;
            float g = gamma && gamma->ptr ? gamma->ptr[row] : 1.0f;
            float s = beta && beta->ptr ? beta->ptr[row] : 0.0f;

            mean_var(x->ptr + base, (size_t)p->t, 1, &mean, &var);
            inv = 1.0 / sqrt(var + p->eps);
            for (int t = 0; t < p->t; t++)
                y->ptr[base + t] = (float)((x->ptr[base + t] - mean) * inv) * g + s;
        }
    }
}

void pn_voc_cpu_layer_norm_cf(const pn_voc_norm *p, const pn_vbuf *x, const pn_vbuf *gamma,
                              const pn_vbuf *beta, pn_vbuf *y)
{
    for (int b = 0; b < p->batch; b++) {
        const float *xb = x->ptr + (size_t)b * p->channels * p->t;
        float *yb = y->ptr + (size_t)b * p->channels * p->t;

        for (int t = 0; t < p->t; t++) {
            double mean, var, inv;

            mean_var(xb + t, (size_t)p->channels, (size_t)p->t, &mean, &var);
            inv = 1.0 / sqrt(var + p->eps);
            for (int c = 0; c < p->channels; c++) {
                size_t i = (size_t)c * p->t + t;
                float v = (float)((xb[i] - mean) * inv);
                yb[i] = v * (gamma && gamma->ptr ? gamma->ptr[c] : 1.0f) +
                        (beta && beta->ptr ? beta->ptr[c] : 0.0f);
            }
        }
    }
}

void pn_voc_cpu_layer_norm_cl(const pn_voc_norm *p, const pn_vbuf *x, const pn_vbuf *gamma,
                              const pn_vbuf *beta, pn_vbuf *y)
{
    size_t rows = (size_t)p->batch * p->t;

    for (size_t r = 0; r < rows; r++) {
        const float *xr = x->ptr + r * p->channels;
        float *yr = y->ptr + r * p->channels;
        double mean, var, inv;

        mean_var(xr, (size_t)p->channels, 1, &mean, &var);
        inv = 1.0 / sqrt(var + p->eps);
        for (int c = 0; c < p->channels; c++)
            yr[c] = (float)((xr[c] - mean) * inv) * (gamma && gamma->ptr ? gamma->ptr[c] : 1.0f) +
                    (beta && beta->ptr ? beta->ptr[c] : 0.0f);
    }
}

void pn_voc_cpu_group_norm(const pn_voc_norm *p, int groups, const pn_vbuf *x, const pn_vbuf *gamma,
                           const pn_vbuf *beta, pn_vbuf *y)
{
    int per = p->channels / groups;

    for (int b = 0; b < p->batch; b++) {
        for (int g = 0; g < groups; g++) {
            size_t base = ((size_t)b * p->channels + (size_t)g * per) * p->t;
            double mean, var, inv;

            mean_var(x->ptr + base, (size_t)per * p->t, 1, &mean, &var);
            inv = 1.0 / sqrt(var + p->eps);
            for (int c = 0; c < per; c++) {
                int ch = g * per + c;
                float gm = gamma && gamma->ptr ? gamma->ptr[ch] : 1.0f;
                float bt = beta && beta->ptr ? beta->ptr[ch] : 0.0f;
                for (int t = 0; t < p->t; t++) {
                    size_t i = base + (size_t)c * p->t + t;
                    y->ptr[i] = (float)((x->ptr[i] - mean) * inv) * gm + bt;
                }
            }
        }
    }
}

/* ---- LSTM --------------------------------------------------------------------------------- */

static float sigmoidf(float v)
{
    return 1.0f / (1.0f + expf(-v));
}

void pn_voc_cpu_lstm_seq(int t, int hidden, int reverse, const pn_vbuf *gates_x, const pn_vbuf *w_hh,
                         pn_vbuf *y, int out_row)
{
    float *h = calloc((size_t)hidden, sizeof(float)), *c = calloc((size_t)hidden, sizeof(float));
    float *g = malloc(sizeof(float) * 4 * (size_t)hidden);

    if (!h || !c || !g)
        goto cleanup;
    for (int step = 0; step < t; step++) {
        int ti = reverse ? t - 1 - step : step;

        for (int r = 0; r < 4 * hidden; r++) {
            const float *wr = w_hh->ptr + (size_t)r * hidden;
            float acc = gates_x->ptr[(size_t)r * t + ti];
            for (int j = 0; j < hidden; j++)
                acc += wr[j] * h[j];
            g[r] = acc;
        }
        for (int j = 0; j < hidden; j++) {
            float i = sigmoidf(g[j]), f = sigmoidf(g[hidden + j]);
            float cand = tanhf(g[2 * hidden + j]), o = sigmoidf(g[3 * hidden + j]);

            c[j] = f * c[j] + i * cand;
            h[j] = o * tanhf(c[j]);
            y->ptr[(size_t)(out_row + j) * t + ti] = h[j];
        }
    }
cleanup:
    free(g);
    free(c);
    free(h);
}

/* ---- attention ---------------------------------------------------------------------------- */

#ifdef USE_BLAS
/* Per head: S = scale Q K^T (+ bias), row softmax, O = P V, as two GEMMs. 0, or -1 (no memory: loops). */
static int attn_blas(const pn_voc_attn *p, const pn_vbuf *q, const pn_vbuf *k, const pn_vbuf *v, const pn_vbuf *bias,
                     pn_vbuf *out)
{
    float *s = malloc(sizeof(float) * (size_t)p->t_q * p->t_k);
    int row = p->heads * p->dim;

    if (!s)
        return -1;
    for (int h = 0; h < p->heads; h++) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, p->t_q, p->t_k, p->dim, p->scale,
                    q->ptr + (size_t)h * p->dim, row, k->ptr + (size_t)h * p->dim, row, 0.0f, s, p->t_k);
        for (int i = 0; i < p->t_q; i++) {
            float *si = s + (size_t)i * p->t_k, mx = -FLT_MAX;
            double sum = 0.0;

            if (bias && bias->ptr)
                for (int j = 0; j < p->t_k; j++)
                    si[j] += bias->ptr[((size_t)h * p->t_q + i) * p->t_k + j];
            for (int j = 0; j < p->t_k; j++)
                mx = si[j] > mx ? si[j] : mx;
            for (int j = 0; j < p->t_k; j++) {
                si[j] = expf(si[j] - mx);
                sum += si[j];
            }
            for (int j = 0; j < p->t_k; j++)
                si[j] = sum > 0.0 ? (float)(si[j] / sum) : 0.0f;
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, p->t_q, p->dim, p->t_k, 1.0f, s, p->t_k,
                    v->ptr + (size_t)h * p->dim, row, 0.0f, out->ptr + (size_t)h * p->dim, row);
    }
    free(s);
    return 0;
}
#endif

void pn_voc_cpu_attn(const pn_voc_attn *p, const pn_vbuf *q, const pn_vbuf *k, const pn_vbuf *v,
                     const pn_vbuf *bias, pn_vbuf *out)
{
#ifdef USE_BLAS
    if (attn_blas(p, q, k, v, bias, out) == 0)
        return;
#endif
    float *scores = malloc(sizeof(float) * (size_t)p->t_k);

    if (!scores)
        return;
    size_t row = (size_t)p->heads * p->dim;

    for (int h = 0; h < p->heads; h++) {
        const float *qh = q->ptr + (size_t)h * p->dim;
        const float *kh = k->ptr + (size_t)h * p->dim;
        const float *vh = v->ptr + (size_t)h * p->dim;
        float *oh = out->ptr + (size_t)h * p->dim;

        for (int i = 0; i < p->t_q; i++) {
            float mx = -FLT_MAX;
            double sum = 0.0;

            for (int j = 0; j < p->t_k; j++) {
                float acc = 0.0f;
                for (int d = 0; d < p->dim; d++)
                    acc += qh[(size_t)i * row + d] * kh[(size_t)j * row + d];
                acc *= p->scale;
                if (bias && bias->ptr)
                    acc += bias->ptr[((size_t)h * p->t_q + i) * p->t_k + j];
                scores[j] = acc;
                if (acc > mx)
                    mx = acc;
            }
            for (int j = 0; j < p->t_k; j++) {
                scores[j] = expf(scores[j] - mx);
                sum += scores[j];
            }
            for (int d = 0; d < p->dim; d++)
                oh[(size_t)i * row + d] = 0.0f;
            for (int j = 0; j < p->t_k; j++) {
                float w = sum > 0.0 ? (float)(scores[j] / sum) : 0.0f;
                for (int d = 0; d < p->dim; d++)
                    oh[(size_t)i * row + d] += w * vh[(size_t)j * row + d];
            }
        }
    }
    free(scores);
}

/* ---- resampling and layout ---------------------------------------------------------------- */

void pn_voc_cpu_upsample_nearest(int rows, int t_in, int factor, const pn_vbuf *x, pn_vbuf *y)
{
    for (int r = 0; r < rows; r++)
        for (int t = 0; t < t_in; t++)
            for (int j = 0; j < factor; j++)
                y->ptr[((size_t)r * t_in + t) * factor + j] = x->ptr[(size_t)r * t_in + t];
}

static void interp_row(const float *x, int t_in, int t_out, float *y)
{
    double scale = (double)t_in / (double)t_out;

    for (int j = 0; j < t_out; j++) {
        double src = (j + 0.5) * scale - 0.5;
        int i0, i1;
        double l;

        if (src < 0.0)
            src = 0.0;
        i0 = (int)src;
        if (i0 > t_in - 1)
            i0 = t_in - 1;
        i1 = i0 + 1 < t_in ? i0 + 1 : t_in - 1;
        l = src - i0;
        y[j] = (float)((1.0 - l) * x[i0] + l * x[i1]);
    }
}

void pn_voc_cpu_interp_linear(int rows, int t_in, int t_out, const pn_vbuf *x, pn_vbuf *y)
{
    for (int r = 0; r < rows; r++)
        interp_row(x->ptr + (size_t)r * t_in, t_in, t_out, y->ptr + (size_t)r * t_out);
}

void pn_voc_cpu_pad_reflect(int rows, int t, int left, int right, const pn_vbuf *x, pn_vbuf *y)
{
    int out = left + t + right;

    for (int r = 0; r < rows; r++) {
        for (int i = 0; i < out; i++) {
            int src = i - left;
            if (src < 0)
                src = -src;
            if (src >= t)
                src = 2 * t - 2 - src;
            y->ptr[(size_t)r * out + i] = x->ptr[(size_t)r * t + src];
        }
    }
}

void pn_voc_cpu_concat_rows(int batch, int rows1, int rows2, int t, const pn_vbuf *x1,
                            const pn_vbuf *x2, pn_vbuf *y)
{
    size_t n1 = (size_t)rows1 * t, n2 = (size_t)rows2 * t;

    for (int b = 0; b < batch; b++) {
        memmove(y->ptr + b * (n1 + n2), x1->ptr + b * n1, sizeof(float) * n1);
        memmove(y->ptr + b * (n1 + n2) + n1, x2->ptr + b * n2, sizeof(float) * n2);
    }
}

/* ---- harmonic source ---------------------------------------------------------------------- */

/* Sine phases of harmonic h (1-based) at every sample, in double. */
static void harmonic_phase(const pn_voc_sinegen *p, const float *f0, int h, double phase0, double *ph)
{
    size_t samples = (size_t)p->frames * p->upsample;

    if (p->mode == PN_VOC_SINEGEN_KOKORO) {
        double *frame_phase = malloc(sizeof(double) * (size_t)p->frames), acc = 0.0;

        if (!frame_phase)
            return;
        for (int i = 0; i < p->frames; i++) {
            double rad = fmod((double)f0[i] * h / p->sample_rate, 1.0);
            acc += rad;
            frame_phase[i] = acc * 2.0 * M_PI * p->upsample;
        }
        for (size_t j = 0; j < samples; j++) {
            double src = ((double)j + 0.5) / p->upsample - 0.5;
            int i0, i1;

            if (src < 0.0)
                src = 0.0;
            i0 = (int)src;
            if (i0 > p->frames - 1)
                i0 = p->frames - 1;
            i1 = i0 + 1 < p->frames ? i0 + 1 : p->frames - 1;
            ph[j] = frame_phase[i0] + (src - i0) * (frame_phase[i1] - frame_phase[i0]);
        }
        free(frame_phase);
    } else {
        double acc = 0.0;

        for (size_t j = 0; j < samples; j++) {
            acc = fmod(acc + (double)f0[j / (size_t)p->upsample] * h / p->sample_rate, 1.0);
            ph[j] = 2.0 * M_PI * acc + phase0;
        }
    }
}

void pn_voc_cpu_sinegen(const pn_voc_sinegen *p, const pn_vbuf *f0, const pn_vbuf *phases,
                        const pn_vbuf *noise, const pn_vbuf *merge_w, float merge_b, pn_vbuf *out,
                        pn_vbuf *uv)
{
    size_t samples = (size_t)p->frames * p->upsample;
    double *ph = malloc(sizeof(double) * samples), *acc = calloc(samples, sizeof(double));

    if (!ph || !acc)
        goto cleanup;
    for (int h = 1; h <= p->harmonics; h++) {
        double phase0 = (p->mode == PN_VOC_SINEGEN_HIFT && h > 1 && phases && phases->ptr) ?
                        phases->ptr[h - 1] : 0.0;
        double w = merge_w->ptr[h - 1];
        const float *n = noise->ptr + (size_t)(h - 1) * samples;

        harmonic_phase(p, f0->ptr, h, phase0, ph);
        for (size_t j = 0; j < samples; j++) {
            int voiced = f0->ptr[j / (size_t)p->upsample] > p->voiced_threshold;
            double s = voiced ? p->sine_amp * sin(ph[j]) + p->noise_std * n[j] : p->sine_amp / 3.0 * n[j];
            acc[j] += w * s;
        }
    }
    for (size_t j = 0; j < samples; j++) {
        out->ptr[j] = (float)tanh(acc[j] + merge_b);
        if (uv && uv->ptr)
            uv->ptr[j] = f0->ptr[j / (size_t)p->upsample] > p->voiced_threshold ? 1.0f : 0.0f;
    }
cleanup:
    free(acc);
    free(ph);
}

/* ---- STFT heads --------------------------------------------------------------------------- */

void pn_voc_cpu_stft_mag_phase(int batch, int n_fft, int hop, int t, const pn_vbuf *x, pn_vbuf *mag,
                               pn_vbuf *phase)
{
    pn_stft_cfg cfg = { .n_fft = n_fft, .hop = hop, .center = 1, .pad_mode = PN_STFT_PAD_REFLECT };
    size_t frames = pn_stft_frames(&cfg, (size_t)t), per = (size_t)(n_fft / 2 + 1) * frames;
    float *win = malloc(sizeof(float) * (size_t)n_fft);

    if (!win)
        return;
    pn_window_hann(win, n_fft, 1);
    for (int b = 0; b < batch; b++)
        pn_stft_mag_phase(&cfg, win, x->ptr + (size_t)b * t, (size_t)t, mag->ptr + b * per,
                          phase->ptr + b * per);
    free(win);
}

void pn_voc_cpu_istft_head(const pn_voc_istft *p, const pn_vbuf *x, pn_vbuf *y)
{
    pn_stft_cfg cfg = { .n_fft = p->n_fft, .hop = p->hop, .center = 1, .pad_mode = PN_STFT_PAD_REFLECT };
    int bins = p->n_fft / 2 + 1;
    size_t per = (size_t)bins * p->frames, len = pn_istft_default_length(&cfg, (size_t)p->frames);
    float *win = malloc(sizeof(float) * (size_t)p->n_fft);
    float *re = malloc(sizeof(float) * per), *im = malloc(sizeof(float) * per);

    if (!win || !re || !im)
        goto cleanup;
    pn_window_hann(win, p->n_fft, 1);
    for (int b = 0; b < p->batch; b++) {
        const float *lm = x->ptr + (size_t)b * 2 * per, *src_ph = lm + per;
        float *yb = y->ptr + (size_t)b * len;

        for (size_t i = 0; i < per; i++) {
            float m = expf(lm[i]), ph = sinf(src_ph[i]);
            if (p->mag_max > 0.0f && m > p->mag_max)
                m = p->mag_max;
            re[i] = m * cosf(ph);
            im[i] = m * sinf(ph);
        }
        pn_istft(&cfg, win, re, im, (size_t)p->frames, len, yb);
        if (p->out_limit > 0.0f)
            for (size_t i = 0; i < len; i++)
                yb[i] = yb[i] > p->out_limit ? p->out_limit : (yb[i] < -p->out_limit ? -p->out_limit : yb[i]);
    }
cleanup:
    free(im);
    free(re);
    free(win);
}

void pn_voc_cpu_transpose(int batch, int rows, int cols, const pn_vbuf *x, pn_vbuf *y)
{
    size_t plane = (size_t)rows * cols;

    for (int b = 0; b < batch; b++)
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                y->ptr[b * plane + (size_t)c * rows + r] = x->ptr[b * plane + (size_t)r * cols + c];
}
