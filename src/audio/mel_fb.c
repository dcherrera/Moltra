/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   mel_fb.c
 * @brief  Implementation of the mel scales, triangular filterbanks and Kaldi fbank features.
 *
 * Filter weights follow librosa.filters.mel / torchaudio.functional.melscale_fbanks: band
 * edges are n_mels + 2 points evenly spaced in mel, each weight is max(0, min(rising, falling))
 * against the bin frequency, computed in double and rounded once.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "mel_fb.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "fft.h"

#define SLANEY_F_SP (200.0 / 3.0)
#define SLANEY_MIN_LOG_HZ 1000.0
#define SLANEY_MIN_LOG_MEL (SLANEY_MIN_LOG_HZ / SLANEY_F_SP)
#define SLANEY_LOGSTEP (0.06875177742094912) /* log(6.4) / 27 */
#define KALDI_LOG_EPSILON 1.1920928955078125e-07 /* float32 machine epsilon */

double pn_hz_to_mel(double hz, pn_mel_scale scale)
{
    if (scale == PN_MEL_HTK)
        return 2595.0 * log10(1.0 + hz / 700.0);
    if (hz >= SLANEY_MIN_LOG_HZ)
        return SLANEY_MIN_LOG_MEL + log(hz / SLANEY_MIN_LOG_HZ) / SLANEY_LOGSTEP;
    return hz / SLANEY_F_SP;
}

double pn_mel_to_hz(double mel, pn_mel_scale scale)
{
    if (scale == PN_MEL_HTK)
        return 700.0 * (pow(10.0, mel / 2595.0) - 1.0);
    if (mel >= SLANEY_MIN_LOG_MEL)
        return SLANEY_MIN_LOG_HZ * exp(SLANEY_LOGSTEP * (mel - SLANEY_MIN_LOG_MEL));
    return SLANEY_F_SP * mel;
}

int pn_mel_filterbank(float *fb, int n_mels, int n_fft, double sample_rate, double f_min,
                      double f_max, pn_mel_scale scale, pn_mel_norm norm)
{
    int n_freqs = n_fft / 2 + 1;
    double *edges;
    double mel_lo, mel_hi;

    if (!fb || n_mels < 1 || n_fft < 2 || sample_rate <= 0.0)
        return -1;
    if (f_max <= 0.0)
        f_max = sample_rate / 2.0;
    edges = malloc(sizeof(double) * (size_t)(n_mels + 2));
    if (!edges)
        return -1;
    mel_lo = pn_hz_to_mel(f_min, scale);
    mel_hi = pn_hz_to_mel(f_max, scale);
    for (int i = 0; i < n_mels + 2; i++)
        edges[i] = pn_mel_to_hz(mel_lo + (mel_hi - mel_lo) * i / (double)(n_mels + 1), scale);
    for (int m = 0; m < n_mels; m++) {
        double lo = edges[m], mid = edges[m + 1], hi = edges[m + 2];
        double enorm = norm == PN_MEL_NORM_SLANEY ? 2.0 / (hi - lo) : 1.0;

        for (int k = 0; k < n_freqs; k++) {
            double freq = (sample_rate / 2.0) * k / (double)(n_freqs - 1);
            double rising = (freq - lo) / (mid - lo);
            double falling = (hi - freq) / (hi - mid);
            double w = rising < falling ? rising : falling;

            fb[(size_t)m * n_freqs + k] = (float)((w > 0.0 ? w : 0.0) * enorm);
        }
    }
    free(edges);
    return 0;
}

pn_kaldi_fbank_cfg pn_kaldi_fbank_defaults(int n_mels)
{
    pn_kaldi_fbank_cfg cfg = {
        .sample_rate = 16000.0, .frame_length_ms = 25.0, .frame_shift_ms = 10.0,
        .n_mels = n_mels, .low_freq = 20.0, .high_freq = 0.0, .preemph = 0.97,
        .remove_dc_offset = 1,
    };
    return cfg;
}

static int kaldi_window_size(const pn_kaldi_fbank_cfg *cfg)
{
    return (int)(cfg->sample_rate * cfg->frame_length_ms * 0.001);
}

static int kaldi_window_shift(const pn_kaldi_fbank_cfg *cfg)
{
    return (int)(cfg->sample_rate * cfg->frame_shift_ms * 0.001);
}

size_t pn_kaldi_fbank_frames(const pn_kaldi_fbank_cfg *cfg, size_t n)
{
    size_t size = (size_t)kaldi_window_size(cfg), shift = (size_t)kaldi_window_shift(cfg);

    if (shift == 0 || n < size)
        return 0;
    return 1 + (n - size) / shift;
}

static double kaldi_mel(double hz)
{
    return 1127.0 * log(1.0 + hz / 700.0);
}

/* Kaldi mel banks over padded/2 FFT bins (the Nyquist bin gets weight 0, as torchaudio pads). */
static void kaldi_mel_banks(const pn_kaldi_fbank_cfg *cfg, int padded, double *banks)
{
    int n_bins = padded / 2;
    double nyquist = 0.5 * cfg->sample_rate;
    double high = cfg->high_freq <= 0.0 ? cfg->high_freq + nyquist : cfg->high_freq;
    double mel_lo = kaldi_mel(cfg->low_freq), mel_hi = kaldi_mel(high);
    double delta = (mel_hi - mel_lo) / (double)(cfg->n_mels + 1);
    double bin_width = cfg->sample_rate / (double)padded;

    for (int m = 0; m < cfg->n_mels; m++) {
        double left = mel_lo + m * delta, center = left + delta, right = center + delta;

        for (int k = 0; k <= n_bins; k++) {
            double mel = kaldi_mel(bin_width * k);
            double up = (mel - left) / (center - left), down = (right - mel) / (right - center);
            double w = up < down ? up : down;

            banks[(size_t)m * (n_bins + 1) + k] = (k < n_bins && w > 0.0) ? w : 0.0;
        }
    }
}

static void kaldi_prepare_frame(const pn_kaldi_fbank_cfg *cfg, const float *src, int size,
                                const double *window, double *tmp, float *frame,
                                int padded)
{
    double mean = 0.0, prev;

    for (int j = 0; j < size; j++)
        tmp[j] = src[j];
    if (cfg->remove_dc_offset) {
        for (int j = 0; j < size; j++)
            mean += tmp[j];
        mean /= size;
        for (int j = 0; j < size; j++)
            tmp[j] -= mean;
    }
    prev = tmp[0];
    for (int j = 0; j < size; j++) {
        double cur = tmp[j];

        frame[j] = (float)((cur - cfg->preemph * prev) * window[j]);
        prev = cur;
    }
    for (int j = size; j < padded; j++)
        frame[j] = 0.0f;
}

long pn_kaldi_fbank(const pn_kaldi_fbank_cfg *cfg, const float *x, size_t n, float *out)
{
    int size = kaldi_window_size(cfg), shift = kaldi_window_shift(cfg), padded = 1;
    size_t frames = pn_kaldi_fbank_frames(cfg, n);
    pn_fft_plan *plan = NULL;
    double *window = NULL, *banks = NULL, *tmp = NULL;
    float *frame = NULL, *spec = NULL;
    long rc = -1;

    if (frames == 0 || cfg->n_mels < 1)
        return frames == 0 ? 0 : -1;
    while (padded < size)
        padded <<= 1;
    plan = pn_fft_plan_new(padded);
    window = malloc(sizeof(double) * (size_t)size);
    tmp = malloc(sizeof(double) * (size_t)size);
    banks = malloc(sizeof(double) * (size_t)cfg->n_mels * (size_t)(padded / 2 + 1));
    frame = malloc(sizeof(float) * (size_t)padded);
    spec = malloc(sizeof(float) * 2 * (size_t)(padded / 2 + 1));
    if (!plan || !window || !tmp || !banks || !frame || !spec)
        goto cleanup;
    for (int j = 0; j < size; j++)
        window[j] = pow(0.5 - 0.5 * cos(2.0 * M_PI * j / (double)(size - 1)), 0.85);
    kaldi_mel_banks(cfg, padded, banks);
    for (size_t t = 0; t < frames; t++) {
        kaldi_prepare_frame(cfg, x + t * (size_t)shift, size, window, tmp, frame,
                            padded);
        if (pn_fft_r2c(plan, frame, spec) != 0)
            goto cleanup;
        for (int m = 0; m < cfg->n_mels; m++) {
            const double *row = banks + (size_t)m * (padded / 2 + 1);
            double energy = 0.0;

            for (int k = 0; k <= padded / 2; k++) {
                double power = (double)spec[2 * k] * spec[2 * k] +
                               (double)spec[2 * k + 1] * spec[2 * k + 1];
                energy += power * row[k];
            }
            out[t * (size_t)cfg->n_mels + m] =
                (float)log(energy > KALDI_LOG_EPSILON ? energy : KALDI_LOG_EPSILON);
        }
    }
    rc = (long)frames;
cleanup:
    free(spec);
    free(frame);
    free(banks);
    free(tmp);
    free(window);
    pn_fft_plan_free(plan);
    return rc;
}
