/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_audio_resample.c
 * @brief  Resampling to 16 kHz: a 1 kHz sine from 44.1 / 48 / 8 kHz keeps its frequency and amplitude, a 10 kHz
 *         tone (above the 8 kHz Nyquist) is removed, lengths round, 16 kHz in is a copy.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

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

int main(void)
{
    check_tone(44100, 1000.0, 0.5, 0.005);
    check_tone(48000, 1000.0, 0.5, 0.005);
    check_tone(8000, 1000.0, 0.5, 0.005);
    check_tone(48000, 10000.0, 0.0, 0.005);   /* above the output Nyquist: removed, not aliased to 6 kHz */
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
