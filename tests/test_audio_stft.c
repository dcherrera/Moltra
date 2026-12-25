/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_audio_stft.c
 * @brief  torch.stft / torch.istft semantics: frame count, reflect padding against a hand-built
 *         frame, STFT -> iSTFT round trip at the model configs (Kokoro 20/5, HiFT 16/4, S3Gen mel
 *         1920/480, ASR 400/160), window-sum normalisation at the edges, mag/phase, DC / Nyquist imag +0.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "../src/audio/stft.h"

#include <stdlib.h>
#include <string.h>

#include "../src/audio/fft.h"
#include "audio_check.h"

static void check_frame_count(void)
{
    pn_stft_cfg cfg = { .n_fft = 20, .hop = 5, .center = 1 };
    pn_stft_cfg raw = { .n_fft = 400, .hop = 160, .center = 0 };

    /* torch: 1 + (n + 2 * (n_fft/2) - n_fft) / hop */
    CHECK(pn_stft_frames(&cfg, 2400) == 481, "kokoro frames %zu", pn_stft_frames(&cfg, 2400));
    CHECK(pn_stft_frames(&raw, 16000) == 98, "uncentred frames %zu", pn_stft_frames(&raw, 16000));
    CHECK(pn_stft_frames(&raw, 399) == 0, "short input has no frame");
}

/* Frame 0 of a centred reflect STFT is the DFT of x[pad..1] (mirrored, edge excluded) + x[0..]. */
static void check_reflect_frame(void)
{
    enum { N = 64, NFFT = 16 };
    pn_stft_cfg cfg = { .n_fft = NFFT, .hop = 4, .center = 1, .pad_mode = PN_STFT_PAD_REFLECT };
    uint64_t seed = 5;
    float x[N], win[NFFT], frame[2 * NFFT], want[2 * NFFT];
    size_t frames = pn_stft_frames(&cfg, N);
    float *re = malloc(sizeof(float) * (NFFT / 2 + 1) * frames);
    float *im = malloc(sizeof(float) * (NFFT / 2 + 1) * frames);
    double err = 0.0;

    for (int i = 0; i < N; i++)
        x[i] = check_rand_f(&seed);
    pn_window_hann(win, NFFT, 1);
    CHECK(pn_stft(&cfg, win, x, N, re, im) == 0, "stft ok");
    for (int j = 0; j < NFFT; j++) {
        int src = j - NFFT / 2;
        frame[2 * j] = (src < 0 ? x[-src] : x[src]) * win[j];
        frame[2 * j + 1] = 0.0f;
    }
    pn_dft_direct(NFFT, frame, want, 0);
    for (int f = 0; f <= NFFT / 2; f++) {
        double d = fabs(re[(size_t)f * frames] - want[2 * f]) +
                   fabs(im[(size_t)f * frames] - want[2 * f + 1]);
        if (d > err)
            err = d;
    }
    CHECK(err < 1e-5, "reflect frame 0 err %.3g", err);
    free(im);
    free(re);
}

static void check_round_trip(int n_fft, int hop, size_t n)
{
    pn_stft_cfg cfg = { .n_fft = n_fft, .hop = hop, .center = 1 };
    size_t frames = pn_stft_frames(&cfg, n), bins = (size_t)(n_fft / 2 + 1);
    float *x = malloc(sizeof(float) * n), *y = malloc(sizeof(float) * n);
    float *win = malloc(sizeof(float) * n_fft);
    float *re = malloc(sizeof(float) * bins * frames), *im = malloc(sizeof(float) * bins * frames);
    uint64_t seed = (uint64_t)n_fft * 31u;
    double err;
    long got;

    for (size_t i = 0; i < n; i++)
        x[i] = check_rand_f(&seed);
    pn_window_hann(win, n_fft, 1);
    CHECK(pn_stft(&cfg, win, x, n, re, im) == 0, "stft %d/%d", n_fft, hop);
    got = pn_istft(&cfg, win, re, im, frames, n, y);
    CHECK(got == (long)n, "istft length %ld", got);
    err = check_max_abs_diff(x, y, n);
    CHECK(err < 1e-5, "round trip %d/%d err %.3g", n_fft, hop, err);
    free(im);
    free(re);
    free(win);
    free(y);
    free(x);
}

/* Uncentred: the first sample's envelope is w[0]^2 = 0 (Hann), so it is 0; every sample after
 * it is divided by its own partial window sum and comes back exactly. */
static void check_edge_normalisation(void)
{
    enum { N = 48, NFFT = 16, HOP = 4 };
    pn_stft_cfg cfg = { .n_fft = NFFT, .hop = HOP, .center = 0 };
    size_t frames = pn_stft_frames(&cfg, N), bins = NFFT / 2 + 1;
    size_t len = pn_istft_default_length(&cfg, frames);
    float x[N], y[N], win[NFFT];
    float *re = malloc(sizeof(float) * bins * frames), *im = malloc(sizeof(float) * bins * frames);
    uint64_t seed = 9;
    double err;

    for (int i = 0; i < N; i++)
        x[i] = check_rand_f(&seed);
    pn_window_hann(win, NFFT, 1);
    pn_stft(&cfg, win, x, N, re, im);
    CHECK(len == N, "uncentred default length %zu", len);
    CHECK(pn_istft(&cfg, win, re, im, frames, 0, y) == (long)len, "istft uncentred");
    CHECK(y[0] == 0.0f, "zero-envelope sample is 0 (got %g)", y[0]);
    err = check_max_abs_diff(x + 1, y + 1, len - 1);
    CHECK(err < 1e-5, "edge samples normalised by the window sum, err %.3g", err);
    free(im);
    free(re);
}

/* A cosine at one FFT bin: the magnitude peaks there at half the window sum, with zero phase
 * at the centre of the first frame. */
static void check_mag_phase(void)
{
    enum { N = 1024, NFFT = 64, K = 8 };
    pn_stft_cfg cfg = { .n_fft = NFFT, .hop = 16, .center = 1 };
    size_t frames = pn_stft_frames(&cfg, N), bins = NFFT / 2 + 1;
    float x[N], win[NFFT];
    float *mag = malloc(sizeof(float) * bins * frames), *ph = malloc(sizeof(float) * bins * frames);
    double wsum = 0.0;
    size_t t = 10;
    int best = 0;

    for (int i = 0; i < N; i++)
        x[i] = (float)cos(2.0 * M_PI * K * i / NFFT);
    pn_window_hann(win, NFFT, 1);
    for (int j = 0; j < NFFT; j++)
        wsum += win[j];
    CHECK(pn_stft_mag_phase(&cfg, win, x, N, mag, ph) == 0, "mag/phase ok");
    for (size_t f = 1; f < bins; f++)
        if (mag[f * frames + t] > mag[(size_t)best * frames + t])
            best = (int)f;
    CHECK(best == K, "peak bin %d", best);
    CHECK(fabs(mag[(size_t)K * frames + t] - wsum / 2.0) < 1e-3, "peak magnitude %g vs %g",
          mag[(size_t)K * frames + t], wsum / 2.0);
    CHECK(fabs(ph[(size_t)K * frames + t]) < 1e-3, "phase %g", ph[(size_t)K * frames + t]);
    free(ph);
    free(mag);
}

/* DC and Nyquist are real for a real signal: torch.stft gives them imag +0, so a negative real part has phase
 * +pi (Kokoro feeds that phase to noise_convs). Kokoro's 20 / 5 on a harmonic-like signal. */
static void check_real_bins(void)
{
    enum { N = 24000, NFFT = 20 };
    pn_stft_cfg cfg = { .n_fft = NFFT, .hop = 5, .center = 1 };
    size_t frames = pn_stft_frames(&cfg, N), bins = NFFT / 2 + 1, bad = 0, neg = 0;
    float *x = malloc(sizeof(float) * N), win[NFFT];
    float *re = malloc(sizeof(float) * bins * frames), *im = malloc(sizeof(float) * bins * frames);
    float *mag = malloc(sizeof(float) * bins * frames), *ph = malloc(sizeof(float) * bins * frames);

    for (int i = 0; i < N; i++)
        x[i] = (float)(0.3 * sin(2.0 * M_PI * 220.0 * i / 24000.0) + 0.2 * sin(2.0 * M_PI * 440.0 * i / 24000.0 + 1.0) +
                       0.1 * sin(2.0 * M_PI * 11000.0 * i / 24000.0 + 2.0));
    pn_window_hann(win, NFFT, 1);
    CHECK(pn_stft(&cfg, win, x, N, re, im) == 0, "stft ok");
    CHECK(pn_stft_mag_phase(&cfg, win, x, N, mag, ph) == 0, "mag/phase ok");
    for (size_t t = 0; t < frames; t++)
        for (size_t f = 0; f < bins; f += bins - 1) {
            size_t i = f * frames + t;

            bad += im[i] != 0.0f || signbit(im[i]);
            if (re[i] < 0.0f) {
                neg++;
                bad += !(fabsf(ph[i] - (float)M_PI) < 1e-6f);
            }
        }
    CHECK(neg > 0, "%zu DC / Nyquist cells with a negative real part", neg);
    CHECK(bad == 0, "%zu DC / Nyquist cells not imag +0 / phase +pi", bad);
    free(ph);
    free(mag);
    free(im);
    free(re);
    free(x);
}

int main(void)
{
    float w[4];

    pn_window_hann(w, 4, 1);
    CHECK(fabs(w[0]) < 1e-7 && fabs(w[2] - 1.0f) < 1e-7, "periodic hann");
    pn_window_hann(w, 4, 0);
    CHECK(fabs(w[3]) < 1e-7 && fabs(w[1] - 0.75f) < 1e-6, "symmetric hann");
    check_frame_count();
    check_reflect_frame();
    check_round_trip(20, 5, 2400);
    check_round_trip(16, 4, 4801);
    check_round_trip(1920, 480, 24000);
    check_round_trip(400, 160, 16000);
    check_edge_normalisation();
    check_mag_phase();
    check_real_bins();
    return check_report("test_audio_stft");
}
