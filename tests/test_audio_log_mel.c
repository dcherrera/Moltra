/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_audio_log_mel.c
 * @brief  Whisper log-mel: frame counts (last frame dropped), silence at the floor ((-10 + 4) / 4), the max - 8
 *         clamp range, and one frame of a tone recomputed with a direct DFT (centred reflect padding, periodic Hann).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "../src/audio/log_mel.h"
#include "../src/audio/mel_fb.h"

static int failures;

#define CHECK(cond)                                                                                              \
    do {                                                                                                         \
        if (!(cond)) {                                                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                      \
            failures++;                                                                                          \
        }                                                                                                        \
    } while (0)

/* Reflect-padded sample i of x[n] (numpy "reflect": no edge repeat). */
static double at(const float *x, long n, long i)
{
    if (i < 0)
        i = -i;
    if (i >= n)
        i = 2 * (n - 1) - i;
    return x[i];
}

int main(void)
{
    CHECK(pn_log_mel_frames(16000, 160) == 100 && pn_log_mel_frames(16050, 160) == 100 && pn_log_mel_frames(320, 160) == 2);
    size_t n = 8000;
    float *x = calloc(n, sizeof(float)), *mel = malloc(128 * 50 * sizeof(float));
    CHECK(pn_log_mel(x, n, 16000, 400, 160, 128, mel) == 0);
    int floor_ok = 1;
    for (int i = 0; i < 128 * 50; i++)
        floor_ok &= mel[i] == -1.5f;
    CHECK(floor_ok);
    for (size_t i = 0; i < n; i++)
        x[i] = (float)(0.3 * sin(2.0 * M_PI * 1000.0 * (double)i / 16000.0) + 0.01 * sin(2.0 * M_PI * 37.0 * (double)i));
    CHECK(pn_log_mel(x, n, 16000, 400, 160, 128, mel) == 0);
    float mx = -1e9f, mn = 1e9f;
    for (int i = 0; i < 128 * 50; i++) {
        mx = mel[i] > mx ? mel[i] : mx;
        mn = mel[i] < mn ? mel[i] : mn;
    }
    CHECK(mn >= mx - 2.0f - 1e-6f && mn < mx);   /* (x + 4) / 4 of a clamp at max - 8 */
    /* frame 20 by hand: frame start 20 * 160 - 200, periodic Hann, |DFT|^2, mel, log10; undo the final scale */
    static float fb[128 * 201];
    pn_mel_filterbank(fb, 128, 400, 16000, 0.0, 8000.0, PN_MEL_SLANEY, PN_MEL_NORM_SLANEY);
    double power[201];
    for (int k = 0; k < 201; k++) {
        double re = 0, im = 0;
        for (int j = 0; j < 400; j++) {
            double w = 0.5 - 0.5 * cos(2.0 * M_PI * j / 400.0), v = w * at(x, (long)n, 20L * 160 - 200 + j);
            re += v * cos(2.0 * M_PI * k * j / 400.0);
            im -= v * sin(2.0 * M_PI * k * j / 400.0);
        }
        power[k] = re * re + im * im;
    }
    double worst = 0;
    for (int m = 0; m < 128; m++) {
        double acc = 0;
        for (int k = 0; k < 201; k++)
            acc += fb[m * 201 + k] * power[k];
        double want = log10(acc > 1e-10 ? acc : 1e-10), got = mel[m * 50 + 20] * 4.0 - 4.0;
        if (got > mx * 4.0 - 4.0 - 8.0 + 1e-3)   /* bins above the clamp floor */
            worst = fabs(got - want) > worst ? fabs(got - want) : worst;
    }
    CHECK(worst < 1e-3);
    CHECK(pn_log_mel(x, 150, 16000, 400, 160, 128, mel) == -1);   /* too short to reflect-pad */
    free(x);
    free(mel);
    if (failures) {
        fprintf(stderr, "test_audio_log_mel: %d failure(s) (worst %.2e)\n", failures, worst);
        return 1;
    }
    printf("test_audio_log_mel: ok (worst |d log10| %.1e)\n", worst);
    return 0;
}
