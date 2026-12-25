/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_audio_mel.c
 * @brief  Mel scales and filterbanks in closed form (Slaney 1 kHz = 15 mel, HTK 700 Hz =
 *         2595 log10 2, round trips, partition of unity, Slaney area norm), and Kaldi fbank
 *         against a direct re-derivation (DFT of the povey-windowed, pre-emphasised frame).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "../src/audio/mel_fb.h"

#include <stdlib.h>
#include <string.h>

#include "audio_check.h"

static void check_scales(void)
{
    CHECK(fabs(pn_hz_to_mel(1000.0, PN_MEL_SLANEY) - 15.0) < 1e-12, "slaney 1 kHz");
    CHECK(fabs(pn_hz_to_mel(500.0, PN_MEL_SLANEY) - 7.5) < 1e-12, "slaney 500 Hz linear");
    CHECK(fabs(pn_hz_to_mel(6400.0, PN_MEL_SLANEY) - 42.0) < 1e-9, "slaney 6.4 kHz = 15 + 27");
    CHECK(fabs(pn_hz_to_mel(700.0, PN_MEL_HTK) - 2595.0 * log10(2.0)) < 1e-9, "htk 700 Hz");
    for (double hz = 10.0; hz < 12000.0; hz *= 1.37) {
        CHECK(fabs(pn_mel_to_hz(pn_hz_to_mel(hz, PN_MEL_SLANEY), PN_MEL_SLANEY) - hz) < 1e-7,
              "slaney round trip %g", hz);
        CHECK(fabs(pn_mel_to_hz(pn_hz_to_mel(hz, PN_MEL_HTK), PN_MEL_HTK) - hz) < 1e-7,
              "htk round trip %g", hz);
    }
}

/* Without norm, adjacent triangles sum to 1 between the first and last centre frequencies. */
static void check_partition_of_unity(pn_mel_scale scale)
{
    enum { MELS = 80, NFFT = 1920 };
    int n_freqs = NFFT / 2 + 1;
    double sr = 24000.0, fmax = 8000.0;
    float *fb = malloc(sizeof(float) * MELS * n_freqs);
    double c_first = pn_mel_to_hz(pn_hz_to_mel(0.0, scale) + pn_hz_to_mel(fmax, scale) / (MELS + 1),
                                  scale);
    double c_last = pn_mel_to_hz(pn_hz_to_mel(fmax, scale) * MELS / (MELS + 1), scale);
    double worst = 0.0;

    CHECK(pn_mel_filterbank(fb, MELS, NFFT, sr, 0.0, fmax, scale, PN_MEL_NORM_NONE) == 0, "fb");
    for (int k = 0; k < n_freqs; k++) {
        double freq = sr / 2.0 * k / (n_freqs - 1), sum = 0.0;
        if (freq < c_first || freq > c_last)
            continue;
        for (int m = 0; m < MELS; m++)
            sum += fb[(size_t)m * n_freqs + k];
        if (fabs(sum - 1.0) > worst)
            worst = fabs(sum - 1.0);
    }
    CHECK(worst < 1e-5, "partition of unity scale %d err %.3g", scale, worst);
    for (int k = 0; k < n_freqs; k++)
        CHECK(sr / 2.0 * k / (n_freqs - 1) <= fmax + 1e-9 || fb[(size_t)(MELS - 1) * n_freqs + k] == 0,
              "no weight above f_max (bin %d)", k);
    free(fb);
}

/* Slaney norm: each band is the plain triangle scaled by 2 / (f_hi - f_lo). */
static void check_slaney_norm(void)
{
    enum { MELS = 40, NFFT = 400 };
    int n_freqs = NFFT / 2 + 1;
    float *plain = malloc(sizeof(float) * MELS * n_freqs), *normed = malloc(sizeof(float) * MELS * n_freqs);
    double mel_hi = pn_hz_to_mel(8000.0, PN_MEL_SLANEY), worst = 0.0;

    pn_mel_filterbank(plain, MELS, NFFT, 16000.0, 0.0, 0.0, PN_MEL_SLANEY, PN_MEL_NORM_NONE);
    pn_mel_filterbank(normed, MELS, NFFT, 16000.0, 0.0, 0.0, PN_MEL_SLANEY, PN_MEL_NORM_SLANEY);
    for (int m = 0; m < MELS; m++) {
        double lo = pn_mel_to_hz(mel_hi * m / (MELS + 1), PN_MEL_SLANEY);
        double hi = pn_mel_to_hz(mel_hi * (m + 2) / (MELS + 1), PN_MEL_SLANEY);
        for (int k = 0; k < n_freqs; k++) {
            double want = plain[(size_t)m * n_freqs + k] * 2.0 / (hi - lo);
            double d = fabs(normed[(size_t)m * n_freqs + k] - want) / (2.0 / (hi - lo));
            if (d > worst)
                worst = d;
        }
    }
    CHECK(worst < 1e-6, "slaney norm err %.3g", worst);
    free(normed);
    free(plain);
}

/* Kaldi fbank re-derived directly: 400-sample frames every 160, DC removed, pre-emphasis with
 * x[-1] = x[0], povey window, zero-pad to 512, |DFT|^2, Kaldi mel triangles, log(max(e, eps)). */
static void kaldi_direct(const float *x, int t, int n_mels, double *out)
{
    double frame[512] = { 0 }, mean = 0.0, prev;
    double mel_lo = 1127.0 * log(1.0 + 20.0 / 700.0), mel_hi = 1127.0 * log(1.0 + 8000.0 / 700.0);
    double delta = (mel_hi - mel_lo) / (n_mels + 1);

    for (int j = 0; j < 400; j++)
        mean += x[t * 160 + j];
    mean /= 400.0;
    prev = x[t * 160] - mean;
    for (int j = 0; j < 400; j++) {
        double cur = x[t * 160 + j] - mean;
        double win = pow(0.5 - 0.5 * cos(2.0 * M_PI * j / 399.0), 0.85);
        frame[j] = (cur - 0.97 * prev) * win;
        prev = cur;
    }
    for (int m = 0; m < n_mels; m++)
        out[m] = 0.0;
    for (int k = 0; k < 256; k++) {
        double re = 0.0, im = 0.0, power, mel = 1127.0 * log(1.0 + (16000.0 / 512.0) * k / 700.0);
        for (int j = 0; j < 512; j++) {
            re += frame[j] * cos(2.0 * M_PI * j * k / 512.0);
            im -= frame[j] * sin(2.0 * M_PI * j * k / 512.0);
        }
        power = re * re + im * im;
        for (int m = 0; m < n_mels; m++) {
            double left = mel_lo + m * delta, center = left + delta, right = center + delta;
            double up = (mel - left) / (center - left), down = (right - mel) / (right - center);
            double w = up < down ? up : down;
            if (w > 0.0)
                out[m] += power * w;
        }
    }
    for (int m = 0; m < n_mels; m++)
        out[m] = log(out[m] > 1.1920928955078125e-07 ? out[m] : 1.1920928955078125e-07);
}

static void check_kaldi_fbank(void)
{
    enum { N = 4000, MELS = 80 };
    pn_kaldi_fbank_cfg cfg = pn_kaldi_fbank_defaults(MELS);
    float *x = malloc(sizeof(float) * N), *feat;
    size_t frames = pn_kaldi_fbank_frames(&cfg, N);
    uint64_t seed = 3;
    double want[MELS], worst = 0.0;

    CHECK(frames == 23, "kaldi frames %zu", frames);
    for (int i = 0; i < N; i++)
        x[i] = 3000.0f * (float)sin(2.0 * M_PI * 440.0 * i / 16000.0) + 200.0f * check_rand_f(&seed);
    feat = malloc(sizeof(float) * frames * MELS);
    CHECK(pn_kaldi_fbank(&cfg, x, N, feat) == (long)frames, "kaldi fbank runs");
    for (int t = 0; t < (int)frames; t += 11) {
        kaldi_direct(x, t, MELS, want);
        for (int m = 0; m < MELS; m++) {
            double d = fabs(feat[(size_t)t * MELS + m] - want[m]);
            if (d > worst)
                worst = d;
        }
    }
    CHECK(worst < 1e-3, "kaldi fbank vs direct, max log err %.3g", worst);
    /* A constant signal is all DC: removed, every band hits the epsilon floor. */
    for (int i = 0; i < N; i++)
        x[i] = 0.25f;
    pn_kaldi_fbank(&cfg, x, N, feat);
    CHECK(fabs(feat[5] - log(1.1920928955078125e-07)) < 1e-6, "DC removed -> log eps (%g)", feat[5]);
    free(feat);
    free(x);
}

int main(void)
{
    check_scales();
    check_partition_of_unity(PN_MEL_SLANEY);
    check_partition_of_unity(PN_MEL_HTK);
    check_slaney_norm();
    check_kaldi_fbank();
    return check_report("test_audio_mel");
}
