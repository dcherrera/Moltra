/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_audio_fft.c
 * @brief  pn_fft against the direct double-precision DFT at the sizes the audio models use
 *         (16, 20, 400, 512, 1920) plus primes, powers and n = 1; r2c / c2r against the same
 *         reference and as a round trip.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "../src/audio/fft.h"

#include <stdlib.h>
#include <string.h>

#include "audio_check.h"

static const int SIZES[] = { 1, 2, 3, 4, 5, 7, 8, 13, 16, 20, 30, 64, 400, 512, 1920 };

/* Error bound relative to the signal: |FFT - DFT| <= 2e-6 * sqrt(n) * peak, the float rounding
 * of a log-depth transform; a wrong twiddle or butterfly misses by O(peak). */
static double tolerance(int n, const float *ref)
{
    double peak = 0.0;
    for (int i = 0; i < 2 * n; i++)
        if (fabs(ref[i]) > peak)
            peak = fabs(ref[i]);
    return 2e-6 * sqrt((double)n) * (peak > 1.0 ? peak : 1.0);
}

static void check_c2c(int n, int inverse)
{
    uint64_t seed = 1000u + (uint64_t)n;
    float *in = malloc(sizeof(float) * 2 * n), *got = malloc(sizeof(float) * 2 * n);
    float *want = malloc(sizeof(float) * 2 * n);
    pn_fft_plan *plan = pn_fft_plan_new(n);
    double err;

    for (int i = 0; i < 2 * n; i++)
        in[i] = check_rand_f(&seed);
    CHECK(plan && pn_fft_plan_size(plan) == n, "plan n=%d", n);
    CHECK(pn_fft_c2c(plan, in, got, inverse) == 0, "c2c n=%d", n);
    pn_dft_direct(n, in, want, inverse);
    err = check_max_abs_diff(got, want, 2 * (size_t)n);
    CHECK(err <= tolerance(n, want), "c2c n=%d inverse=%d err %.3g", n, inverse, err);
    pn_fft_plan_free(plan);
    free(want);
    free(got);
    free(in);
}

static void check_real(int n)
{
    uint64_t seed = 77u + (uint64_t)n;
    int n_out = n / 2 + 1;
    float *x = malloc(sizeof(float) * n), *back = malloc(sizeof(float) * n);
    float *cx = malloc(sizeof(float) * 2 * n), *want = malloc(sizeof(float) * 2 * n);
    float *got = malloc(sizeof(float) * 2 * n_out);
    pn_fft_plan *plan = pn_fft_plan_new(n);
    double err;

    for (int i = 0; i < n; i++) {
        x[i] = check_rand_f(&seed);
        cx[2 * i] = x[i];
        cx[2 * i + 1] = 0.0f;
    }
    CHECK(pn_fft_r2c(plan, x, got) == 0, "r2c n=%d", n);
    pn_dft_direct(n, cx, want, 0);
    err = check_max_abs_diff(got, want, 2 * (size_t)n_out);
    CHECK(err <= tolerance(n, want), "r2c n=%d err %.3g", n, err);
    /* Imaginary DC / Nyquist garbage must be ignored, as irfft does. */
    got[1] = 123.0f;
    if (n % 2 == 0)
        got[2 * (n / 2) + 1] = -55.0f;
    CHECK(pn_fft_c2r(plan, got, back) == 0, "c2r n=%d", n);
    err = check_max_abs_diff(back, x, (size_t)n);
    CHECK(err <= 2e-6 * sqrt((double)n) + 1e-6, "c2r round trip n=%d err %.3g", n, err);
    pn_fft_plan_free(plan);
    free(got);
    free(want);
    free(cx);
    free(back);
    free(x);
}

/* A unit impulse at j0 transforms to exp(-2*pi*i*j0*k/n): exact closed form at n = 1920. */
static void check_impulse(void)
{
    int n = 1920, j0 = 7;
    float *in = calloc(2 * n, sizeof(float)), *out = malloc(sizeof(float) * 2 * n);
    pn_fft_plan *plan = pn_fft_plan_new(n);
    double worst = 0.0;

    in[2 * j0] = 1.0f;
    pn_fft_c2c(plan, in, out, 0);
    for (int k = 0; k < n; k++) {
        double phase = -2.0 * M_PI * (double)((j0 * k) % n) / n;
        double d = fabs(out[2 * k] - cos(phase)) + fabs(out[2 * k + 1] - sin(phase));
        if (d > worst)
            worst = d;
    }
    CHECK(worst < 1e-5, "impulse n=1920 err %.3g", worst);
    pn_fft_plan_free(plan);
    free(out);
    free(in);
}

int main(void)
{
    for (size_t i = 0; i < sizeof(SIZES) / sizeof(SIZES[0]); i++) {
        check_c2c(SIZES[i], 0);
        check_c2c(SIZES[i], 1);
        check_real(SIZES[i]);
    }
    check_impulse();
    CHECK(pn_fft_plan_new(0) == NULL, "n=0 refused");
    return check_report("test_audio_fft");
}
