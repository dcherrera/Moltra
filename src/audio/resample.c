/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   resample.c
 * @brief  Windowed-sinc resampler (see resample.h): out[j] = sum_i x[i] h(t_j - i), t_j = j * rate_in / rate_out,
 *         h a Kaiser-windowed sinc low-passed at the lower rate. Direct convolution in double.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "resample.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define ZERO_CROSSINGS 32
#define ROLLOFF 0.95
#define KAISER_BETA 8.6
#define TABLE_PER_CROSSING 512   /* kernel samples per zero crossing (linear interpolation between) */

static double bessel_i0(double x)
{
    double sum = 1.0, term = 1.0, q = x * x / 4.0;
    for (int k = 1; k < 64 && term > 1e-17 * sum; k++) {
        term *= q / ((double)k * (double)k);
        sum += term;
    }
    return sum;
}

int pn_resample(const float *in, size_t n, int rate_in, int rate_out, float **out, size_t *n_out)
{
    *out = NULL;
    *n_out = 0;
    if (rate_in <= 0 || rate_out <= 0 || (!in && n))
        return -1;
    size_t m = (size_t)llround((double)n * rate_out / rate_in);
    float *y = malloc((m ? m : 1) * sizeof(float));
    if (!y)
        return -1;
    if (rate_in == rate_out) {
        if (n)
            memcpy(y, in, n * sizeof(float));
        *out = y;
        *n_out = n;
        return 0;
    }
    double step = (double)rate_in / rate_out;                 /* input samples per output sample */
    double fc = ROLLOFF * (rate_out < rate_in ? (double)rate_out / rate_in : 1.0);   /* x Nyquist of the input */
    double half = ZERO_CROSSINGS / fc, i0b = bessel_i0(KAISER_BETA);
    size_t nt = (size_t)ZERO_CROSSINGS * TABLE_PER_CROSSING + 2;
    double *h = malloc(nt * sizeof(double)), scale = (double)(nt - 2) / half;
    if (!h) {
        free(y);
        return -1;
    }
    for (size_t k = 0; k < nt; k++) {   /* h(d) for d = k / scale in [0, half] */
        double d = (double)k / scale, r = d / half, x = M_PI * fc * d;
        double sinc = k == 0 ? 1.0 : sin(x) / x;
        h[k] = r >= 1.0 ? 0.0 : fc * sinc * bessel_i0(KAISER_BETA * sqrt(1.0 - r * r)) / i0b;
    }
    for (size_t j = 0; j < m; j++) {
        double t = (double)j * step, acc = 0.0;
        long lo = (long)ceil(t - half), hi = (long)floor(t + half);
        if (lo < 0)
            lo = 0;
        if (hi > (long)n - 1)
            hi = (long)n - 1;
        for (long i = lo; i <= hi; i++) {
            double pos = fabs(t - (double)i) * scale;
            size_t k = (size_t)pos;
            double frac = pos - (double)k;
            acc += in[i] * (h[k] + frac * (h[k + 1] - h[k]));
        }
        y[j] = (float)acc;
    }
    free(h);
    *out = y;
    *n_out = m;
    return 0;
}
