/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   stft.c
 * @brief  Implementation of the torch-semantics STFT / iSTFT over pn_fft.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "stft.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "fft.h"

#define PN_ISTFT_ENVELOPE_MIN 1e-11

void pn_window_hann(float *w, int n, int periodic)
{
    double denom = periodic ? (double)n : (double)(n - 1);

    if (n == 1) {
        w[0] = 1.0f;
        return;
    }
    for (int i = 0; i < n; i++)
        w[i] = (float)(0.5 - 0.5 * cos(2.0 * M_PI * (double)i / denom));
}

static int stft_win_length(const pn_stft_cfg *cfg)
{
    return cfg->win_length > 0 ? cfg->win_length : cfg->n_fft;
}

/* The window zero-padded to n_fft, centred as torch does: left = (n_fft - win_length) / 2. */
static float *stft_full_window(const pn_stft_cfg *cfg, const float *window)
{
    int win_length = stft_win_length(cfg);
    int left = (cfg->n_fft - win_length) / 2;
    float *full = calloc((size_t)cfg->n_fft, sizeof(float));

    if (!full || win_length > cfg->n_fft) {
        free(full);
        return NULL;
    }
    for (int i = 0; i < win_length; i++)
        full[left + i] = window ? window[i] : 1.0f;
    return full;
}

size_t pn_stft_frames(const pn_stft_cfg *cfg, size_t n)
{
    size_t padded = n + (cfg->center ? 2 * (size_t)(cfg->n_fft / 2) : 0);

    if (cfg->hop <= 0 || padded < (size_t)cfg->n_fft)
        return 0;
    return 1 + (padded - (size_t)cfg->n_fft) / (size_t)cfg->hop;
}

/* Sample i of the centre-padded signal (i may be negative or past the end). */
static float padded_sample(const pn_stft_cfg *cfg, const float *x, size_t n, long i)
{
    if (i >= 0 && (size_t)i < n)
        return x[i];
    if (cfg->pad_mode == PN_STFT_PAD_CONSTANT)
        return 0.0f;
    if (i < 0)
        return x[-i];
    return x[2 * (long)n - 2 - i];
}

int pn_stft(const pn_stft_cfg *cfg, const float *window, const float *x, size_t n,
            float *re, float *im)
{
    int n_fft = cfg->n_fft, n_freq = n_fft / 2 + 1;
    long pad = cfg->center ? n_fft / 2 : 0;
    size_t frames = pn_stft_frames(cfg, n);
    pn_fft_plan *plan = NULL;
    float *full = NULL, *frame = NULL, *spec = NULL;
    int rc = -1;

    if (frames == 0 || (cfg->center && cfg->pad_mode == PN_STFT_PAD_REFLECT && n <= (size_t)pad))
        return -1;
    plan = pn_fft_plan_new(n_fft);
    full = stft_full_window(cfg, window);
    frame = malloc(sizeof(float) * (size_t)n_fft);
    spec = malloc(sizeof(float) * 2 * (size_t)n_freq);
    if (!plan || !full || !frame || !spec)
        goto cleanup;
    for (size_t t = 0; t < frames; t++) {
        long start = (long)(t * (size_t)cfg->hop) - pad;

        for (int j = 0; j < n_fft; j++)
            frame[j] = padded_sample(cfg, x, n, start + j) * full[j];
        if (pn_fft_r2c(plan, frame, spec) != 0)
            goto cleanup;
        /* DC and Nyquist are real: imag +0 as torch.stft, so a negative real part has phase +pi, not -pi. */
        spec[1] = 0.0f;
        if (n_fft % 2 == 0)
            spec[2 * (n_freq - 1) + 1] = 0.0f;
        for (int f = 0; f < n_freq; f++) {
            re[(size_t)f * frames + t] = spec[2 * f];
            im[(size_t)f * frames + t] = spec[2 * f + 1];
        }
    }
    rc = 0;
cleanup:
    free(spec);
    free(frame);
    free(full);
    pn_fft_plan_free(plan);
    return rc;
}

int pn_stft_mag_phase(const pn_stft_cfg *cfg, const float *window, const float *x, size_t n,
                      float *mag, float *phase)
{
    size_t count = (size_t)(cfg->n_fft / 2 + 1) * pn_stft_frames(cfg, n);

    if (pn_stft(cfg, window, x, n, mag, phase) != 0)
        return -1;
    for (size_t i = 0; i < count; i++) {
        float r = mag[i], q = phase[i];

        mag[i] = sqrtf(r * r + q * q);
        phase[i] = atan2f(q, r);
    }
    return 0;
}

size_t pn_istft_default_length(const pn_stft_cfg *cfg, size_t n_frames)
{
    size_t full;

    if (n_frames == 0)
        return 0;
    full = (size_t)cfg->n_fft + (size_t)cfg->hop * (n_frames - 1);
    if (cfg->center)
        full -= 2 * (size_t)(cfg->n_fft / 2);
    return full;
}

long pn_istft(const pn_stft_cfg *cfg, const float *window, const float *re, const float *im,
              size_t n_frames, size_t length, float *y)
{
    int n_fft = cfg->n_fft, n_freq = n_fft / 2 + 1;
    size_t full_len = (size_t)n_fft + (size_t)cfg->hop * (n_frames ? n_frames - 1 : 0);
    size_t start = cfg->center ? (size_t)(n_fft / 2) : 0;
    size_t out_len = length ? length : pn_istft_default_length(cfg, n_frames);
    pn_fft_plan *plan = NULL;
    float *full = NULL, *frame = NULL, *spec = NULL;
    double *sum = NULL, *env = NULL;
    long rc = -1;

    if (n_frames == 0 || cfg->hop <= 0)
        return -1;
    plan = pn_fft_plan_new(n_fft);
    full = stft_full_window(cfg, window);
    frame = malloc(sizeof(float) * (size_t)n_fft);
    spec = malloc(sizeof(float) * 2 * (size_t)n_freq);
    sum = calloc(full_len, sizeof(double));
    env = calloc(full_len, sizeof(double));
    if (!plan || !full || !frame || !spec || !sum || !env)
        goto cleanup;
    for (size_t t = 0; t < n_frames; t++) {
        size_t offset = t * (size_t)cfg->hop;

        for (int f = 0; f < n_freq; f++) {
            spec[2 * f] = re[(size_t)f * n_frames + t];
            spec[2 * f + 1] = im[(size_t)f * n_frames + t];
        }
        if (pn_fft_c2r(plan, spec, frame) != 0)
            goto cleanup;
        for (int j = 0; j < n_fft; j++) {
            sum[offset + j] += (double)frame[j] * full[j];
            env[offset + j] += (double)full[j] * full[j];
        }
    }
    for (size_t i = 0; i < out_len; i++) {
        size_t src = start + i;

        if (src < full_len && env[src] > PN_ISTFT_ENVELOPE_MIN)
            y[i] = (float)(sum[src] / env[src]);
        else
            y[i] = 0.0f;
    }
    rc = (long)out_len;
cleanup:
    free(env);
    free(sum);
    free(spec);
    free(frame);
    free(full);
    pn_fft_plan_free(plan);
    return rc;
}
