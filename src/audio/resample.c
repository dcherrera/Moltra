/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   resample.c
 * @brief  Windowed-sinc resampler (see resample.h): out[j] = sum_i x[i] h(t_j - i), t_j = j * rate_in / rate_out,
 *         h a Kaiser-windowed sinc low-passed at the lower rate. Direct convolution in double; each output reads
 *         only the input inside its window, so a growing signal keeps the outputs whose window it already held.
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

/* The kernel table and the step of one rate pair. */
struct pn_resampler {
    int rate_in, rate_out;
    double step, half, scale;
    double *h;
    float *y;                 /* outputs so far */
    size_t m, cap;            /* outputs held; capacity */
    size_t final;             /* leading outputs whose window lay inside the input (later input cannot change them) */
    size_t n;                 /* input samples at the last run */
};

pn_resampler *pn_resampler_new(int rate_in, int rate_out)
{
    if (rate_in <= 0 || rate_out <= 0)
        return NULL;
    pn_resampler *r = calloc(1, sizeof(*r));
    if (!r || rate_in == rate_out) {
        if (r) {
            r->rate_in = rate_in;
            r->rate_out = rate_out;
        }
        return r;
    }
    r->rate_in = rate_in;
    r->rate_out = rate_out;
    r->step = (double)rate_in / rate_out;                 /* input samples per output sample */
    double fc = ROLLOFF * (rate_out < rate_in ? (double)rate_out / rate_in : 1.0);   /* x Nyquist of the input */
    double i0b = bessel_i0(KAISER_BETA);
    r->half = ZERO_CROSSINGS / fc;
    size_t nt = (size_t)ZERO_CROSSINGS * TABLE_PER_CROSSING + 2;
    r->h = malloc(nt * sizeof(double));
    r->scale = (double)(nt - 2) / r->half;
    if (!r->h) {
        free(r);
        return NULL;
    }
    for (size_t k = 0; k < nt; k++) {   /* h(d) for d = k / scale in [0, half] */
        double d = (double)k / r->scale, q = d / r->half, x = M_PI * fc * d;
        double sinc = k == 0 ? 1.0 : sin(x) / x;
        r->h[k] = q >= 1.0 ? 0.0 : fc * sinc * bessel_i0(KAISER_BETA * sqrt(1.0 - q * q)) / i0b;
    }
    return r;
}

void pn_resampler_free(pn_resampler *r)
{
    if (!r)
        return;
    free(r->h);
    free(r->y);
    free(r);
}

void pn_resampler_reset(pn_resampler *r)
{
    if (r)
        r->m = r->final = r->n = 0;
}

/* Output j over in[0, n). */
static float out_at(const pn_resampler *r, const float *in, size_t n, size_t j)
{
    double t = (double)j * r->step, acc = 0.0;
    long lo = (long)ceil(t - r->half), hi = (long)floor(t + r->half);
    if (lo < 0)
        lo = 0;
    if (hi > (long)n - 1)
        hi = (long)n - 1;
    for (long i = lo; i <= hi; i++) {
        double pos = fabs(t - (double)i) * r->scale;
        size_t k = (size_t)pos;
        double frac = pos - (double)k;
        acc += in[i] * (r->h[k] + frac * (r->h[k + 1] - r->h[k]));
    }
    return (float)acc;
}

int pn_resampler_run(pn_resampler *r, const float *in, size_t n, const float **out, size_t *n_out)
{
    *out = NULL;
    *n_out = 0;
    if (!r || (!in && n) || n < r->n)
        return -1;
    size_t m = (size_t)llround((double)n * r->rate_out / r->rate_in);
    if (m > r->cap) {
        float *g = realloc(r->y, m * 2 * sizeof(float));
        if (!g)
            return -1;
        r->y = g;
        r->cap = m * 2;
    }
    if (!r->y && !(r->y = malloc(sizeof(float))))
        return -1;
    if (r->rate_in == r->rate_out) {
        memcpy(r->y + r->final, in + r->final, (n - r->final) * sizeof(float));
        r->final = n;
    } else {
        size_t j = r->final < m ? r->final : m, fin = j;
        for (; j < m; j++) {
            r->y[j] = out_at(r, in, n, j);
            if (fin == j && (long)floor((double)j * r->step + r->half) <= (long)n - 1)
                fin = j + 1;   /* its window is inside the input: final */
        }
        r->final = fin;
    }
    r->m = m;
    r->n = n;
    *out = r->y;
    *n_out = m;
    return 0;
}

int pn_resample(const float *in, size_t n, int rate_in, int rate_out, float **out, size_t *n_out)
{
    *out = NULL;
    *n_out = 0;
    if (rate_in <= 0 || rate_out <= 0 || (!in && n))
        return -1;
    pn_resampler *r = pn_resampler_new(rate_in, rate_out);
    const float *y = NULL;
    size_t m = 0;
    if (!r || pn_resampler_run(r, in, n, &y, &m) != 0) {
        pn_resampler_free(r);
        return -1;
    }
    *out = r->y;   /* the run's buffer becomes the caller's */
    *n_out = m;
    r->y = NULL;
    pn_resampler_free(r);
    return 0;
}
