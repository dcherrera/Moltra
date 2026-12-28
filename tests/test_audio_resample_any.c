/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_audio_resample_any.c
 * @brief  pn_resample (moltra.h) between rates other than 16 kHz: speech and music rates up to 48 kHz keep a tone's
 *         frequency and amplitude, leave no image above the input's Nyquist, keep DC; 96 kHz down to 48 kHz removes
 *         a tone above 24 kHz; lengths round.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "../include/moltra.h"

static int failures;

/* Amplitude of frequency f in x (single-bin DFT over the middle half, away from the edges). */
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

/* One second of a 0.5-amplitude tone at f, rate_in -> rate_out: amplitude at f, and at `image` (0 = none). */
static void check_tone(int rate_in, int rate_out, double f, double want, double image)
{
    size_t n = (size_t)rate_in, m = 0;
    float *x = malloc(n * sizeof(float)), *y = NULL;
    for (size_t i = 0; i < n; i++)
        x[i] = (float)(0.5 * sin(2 * M_PI * f * (double)i / rate_in));
    if (pn_resample(x, n, rate_in, rate_out, &y, &m) != 0 || m != (size_t)rate_out) {
        fprintf(stderr, "FAIL %d -> %d: length %zu\n", rate_in, rate_out, m);
        failures++;
    } else {
        double amp = tone_amp(y, m, f, rate_out);
        if (fabs(amp - want) > 0.005) {
            fprintf(stderr, "FAIL %d -> %d, %.0f Hz: amplitude %.5f want %.5f\n", rate_in, rate_out, f, amp, want);
            failures++;
        }
        if (image > 0) {
            double im = tone_amp(y, m, image, rate_out);
            if (im > 5e-4) {   /* -60 dB under the tone */
                fprintf(stderr, "FAIL %d -> %d, %.0f Hz: image at %.0f Hz is %.6f\n", rate_in, rate_out, f, image, im);
                failures++;
            }
        }
    }
    free(x);
    free(y);
}

/* A constant stays constant away from the edges (unit DC gain). */
static void check_dc(int rate_in, int rate_out)
{
    size_t n = (size_t)rate_in / 10, m = 0;
    float *x = malloc(n * sizeof(float)), *y = NULL;
    for (size_t i = 0; i < n; i++)
        x[i] = 0.25f;
    if (pn_resample(x, n, rate_in, rate_out, &y, &m) != 0) {
        fprintf(stderr, "FAIL dc %d -> %d\n", rate_in, rate_out);
        failures++;
    } else {
        for (size_t j = m / 4; j < m - m / 4; j++)
            if (fabsf(y[j] - 0.25f) > 1e-3f) {
                fprintf(stderr, "FAIL dc %d -> %d: y[%zu] = %.6f\n", rate_in, rate_out, j, y[j]);
                failures++;
                break;
            }
    }
    free(x);
    free(y);
}

int main(void)
{
    /* Up to 48 kHz: the narration and music rates. An image of f lands at rate_in - f. */
    check_tone(24000, 48000, 1000.0, 0.5, 23000.0);
    check_tone(24000, 48000, 10000.0, 0.5, 14000.0);
    check_tone(44100, 48000, 1000.0, 0.5, 4900.0);   /* the 43.1 kHz image folds to 4.9 kHz at 48 kHz */
    check_tone(44100, 48000, 15000.0, 0.5, 0);
    check_tone(22050, 48000, 5000.0, 0.5, 17050.0);
    check_tone(16000, 48000, 3000.0, 0.5, 13000.0);
    /* Down to 48 kHz: 30 kHz is above the output's Nyquist and must go, 1 kHz must stay. */
    check_tone(96000, 48000, 1000.0, 0.5, 0);
    check_tone(96000, 48000, 30000.0, 0.0, 0);
    check_dc(24000, 48000);
    check_dc(44100, 48000);
    float x[5] = { 1, 2, 3, 4, 5 }, *y = NULL;
    size_t m = 0;
    if (pn_resample(x, 5, 48000, 48000, &y, &m) != 0 || m != 5 || y[0] != 1.0f || y[4] != 5.0f) {
        fprintf(stderr, "FAIL same-rate copy\n");
        failures++;
    }
    free(y);
    if (pn_resample(x, 5, 44100, 48000, &y, &m) != 0 || m != 5) {   /* 5 * 48000 / 44100 = 5.44 -> 5 */
        fprintf(stderr, "FAIL rounded length %zu\n", m);
        failures++;
    }
    free(y);
    if (pn_resample(x, 5, 48000, -1, &y, &m) == 0 || y != NULL) {
        fprintf(stderr, "FAIL negative rate accepted\n");
        failures++;
    }
    if (failures) {
        fprintf(stderr, "test_audio_resample_any: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_audio_resample_any: ok\n");
    return 0;
}
