/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_audio_resample.c
 * @brief  Resampling to 16 kHz: a 1 kHz sine from 44.1 / 48 / 8 kHz keeps its frequency and amplitude, a 10 kHz
 *         tone (above the 8 kHz Nyquist) is removed, lengths round, 16 kHz in is a copy. A pn_resampler fed a
 *         growing signal gives pn_resample's output of each prefix bit for bit (48 / 44.1 / 8 / 16 kHz).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/audio/resample.h"

static int failures;

/* Amplitude of frequency f in x (single-bin DFT over the middle, away from the edges). */
static double tone_amp(const float *x, size_t n, double f, int rate)
{
    size_t a = n / 4, b = n - n / 4;
    double re = 0, im = 0;
    for (size_t i = a; i < b; i++) {
        re += x[i] * cos(2 * M_PI * f * (double)i / rate);
        im += x[i] * sin(2 * M_PI * f * (double)i / rate);
    }
    return 2.0 * sqrt(re * re + im * im) / (double)(b - a);
}

static void check_tone(int rate_in, double f, double want_amp, double tol)
{
    size_t n = (size_t)rate_in;   /* one second */
    float *x = malloc(n * sizeof(float)), *y = NULL;
    size_t m = 0;
    for (size_t i = 0; i < n; i++)
        x[i] = (float)(0.5 * sin(2 * M_PI * f * (double)i / rate_in));
    if (pn_resample(x, n, rate_in, 16000, &y, &m) != 0 || m != 16000) {
        fprintf(stderr, "FAIL %d Hz -> 16 kHz: length %zu\n", rate_in, m);
        failures++;
    } else {
        double amp = tone_amp(y, m, f, 16000);
        if (fabs(amp - want_amp) > tol) {
            fprintf(stderr, "FAIL %d Hz, %.0f Hz tone: amplitude %.4f want %.4f\n", rate_in, f, amp, want_amp);
            failures++;
        }
    }
    free(x);
    free(y);
}

/* A pn_resampler fed a growing signal in uneven steps gives pn_resample's output of every prefix, bit for bit; a
 * shorter input than the last run is refused, and a reset starts over. */
static void check_growing(int rate_in)
{
    size_t n = (size_t)rate_in * 3;
    float *x = malloc(n * sizeof(float));
    unsigned seed = 7;
    for (size_t i = 0; x && i < n; i++) {
        seed = seed * 1103515245u + 12345u;
        x[i] = 0.4f * sinf(2.0f * 3.14159265f * 440.0f * (float)i / (float)rate_in) +
               0.1f * ((float)(seed >> 16 & 0x7fff) / 32768.0f - 0.5f);
    }
    pn_resampler *r = x ? pn_resampler_new(rate_in, 16000) : NULL;
    int same = r != NULL, runs = 0;
    for (size_t at = 0; same && at < n; runs++) {
        at += (size_t)rate_in / 7 + (size_t)(runs % 3) * 311 + 1;   /* uneven steps, not chunk aligned */
        at = at < n ? at : n;
        const float *y = NULL;
        float *want = NULL;
        size_t m = 0, wm = 0;
        same = pn_resampler_run(r, x, at, &y, &m) == 0 && pn_resample(x, at, rate_in, 16000, &want, &wm) == 0 &&
               m == wm && memcmp(y, want, m * sizeof(float)) == 0;
        free(want);
    }
    const float *y = NULL;
    size_t m = 0;
    if (!same || runs < 10 || pn_resampler_run(r, x, n / 2, &y, &m) == 0) {
        fprintf(stderr, "FAIL growing %d Hz (runs %d)\n", rate_in, runs);
        failures++;
    }
    pn_resampler_reset(r);
    float *want = NULL;
    size_t wm = 0;
    if (pn_resampler_run(r, x + 100, n / 2, &y, &m) != 0 || pn_resample(x + 100, n / 2, rate_in, 16000, &want, &wm) ||
        m != wm || memcmp(y, want, m * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL reset %d Hz\n", rate_in);
        failures++;
    }
    free(want);
    pn_resampler_free(r);
    free(x);
}

int main(void)
{
    check_tone(44100, 1000.0, 0.5, 0.005);
    check_tone(48000, 1000.0, 0.5, 0.005);
    check_tone(8000, 1000.0, 0.5, 0.005);
    check_tone(48000, 10000.0, 0.0, 0.005);   /* above the output Nyquist: removed, not aliased to 6 kHz */
    check_growing(48000);
    check_growing(44100);
    check_growing(8000);
    check_growing(16000);
    float x[5] = { 1, 2, 3, 4, 5 }, *y = NULL;
    size_t m = 0;
    if (pn_resample(x, 5, 16000, 16000, &y, &m) != 0 || m != 5 || y[4] != 5.0f) {
        fprintf(stderr, "FAIL same-rate copy\n");
        failures++;
    }
    free(y);
    if (pn_resample(x, 5, 22050, 16000, &y, &m) != 0 || m != 4) {   /* 5 * 16000 / 22050 = 3.63 -> 4 */
        fprintf(stderr, "FAIL rounded length %zu\n", m);
        failures++;
    }
    free(y);
    if (pn_resample(x, 5, 0, 16000, &y, &m) == 0) {
        fprintf(stderr, "FAIL rate 0 accepted\n");
        failures++;
    }
    if (failures) {
        fprintf(stderr, "test_audio_resample: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_audio_resample: ok\n");
    return 0;
}
