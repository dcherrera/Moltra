/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fft.c
 * @brief  Implementation of the mixed-radix FFT (recursive decimation in time) and the direct DFT.
 *
 * n is factored as 4s first, then 2, 3, 5 and any remaining primes in ascending order. Each
 * stage runs a butterfly over p inputs spaced m apart with twiddles exp(-2*pi*i*j/n) taken from
 * one table of n entries (stride fstride). Radix 2 has its own butterfly; 3, 4, 5 and larger
 * primes use the generic one (p^2 complex multiplies per output group: cheap at the sizes the
 * audio code uses, n <= 1920). Inverse transforms conjugate in and out around a forward pass.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "fft.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define PN_FFT_MAX_FACTORS 32

typedef struct {
    float re, im;
} pn_cpx;

struct pn_fft_plan {
    int n;
    int factors[2 * PN_FFT_MAX_FACTORS]; /* (p, m) pairs, outermost first, ends with m == 1 */
    int max_radix;
    pn_cpx *twiddles;                    /* exp(-2*pi*i*j/n), j < n */
};

static void factor_size(pn_fft_plan *plan)
{
    int n = plan->n, p = 4, k = 0;
    double limit = floor(sqrt((double)n));

    plan->max_radix = 1;
    do {
        while (n % p) {
            switch (p) {
            case 4: p = 2; break;
            case 2: p = 3; break;
            default: p += 2; break;
            }
            if (p > limit)
                p = n;
        }
        n /= p;
        plan->factors[k++] = p;
        plan->factors[k++] = n;
        if (p > plan->max_radix)
            plan->max_radix = p;
    } while (n > 1);
}

pn_fft_plan *pn_fft_plan_new(int n)
{
    pn_fft_plan *plan;

    if (n < 1)
        return NULL;
    plan = calloc(1, sizeof(*plan));
    if (!plan)
        return NULL;
    plan->n = n;
    plan->twiddles = malloc(sizeof(pn_cpx) * (size_t)n);
    if (!plan->twiddles) {
        free(plan);
        return NULL;
    }
    for (int j = 0; j < n; j++) {
        double phase = -2.0 * M_PI * (double)j / (double)n;
        plan->twiddles[j].re = (float)cos(phase);
        plan->twiddles[j].im = (float)sin(phase);
    }
    if (n == 1) {
        plan->factors[0] = 1;
        plan->factors[1] = 1;
        plan->max_radix = 1;
    } else {
        factor_size(plan);
    }
    return plan;
}

void pn_fft_plan_free(pn_fft_plan *plan)
{
    if (!plan)
        return;
    free(plan->twiddles);
    free(plan);
}

int pn_fft_plan_size(const pn_fft_plan *plan)
{
    return plan ? plan->n : 0;
}

static inline pn_cpx cpx_mul(pn_cpx a, pn_cpx b)
{
    pn_cpx r = { a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re };
    return r;
}

static void butterfly_radix2(pn_cpx *out, size_t fstride, const pn_fft_plan *plan, int m)
{
    pn_cpx *second = out + m;

    for (int u = 0; u < m; u++) {
        pn_cpx t = cpx_mul(second[u], plan->twiddles[(size_t)u * fstride]);
        second[u].re = out[u].re - t.re;
        second[u].im = out[u].im - t.im;
        out[u].re += t.re;
        out[u].im += t.im;
    }
}

static void butterfly_generic(pn_cpx *out, size_t fstride, const pn_fft_plan *plan, int m, int p,
                              pn_cpx *scratch)
{
    size_t n = (size_t)plan->n;

    for (int u = 0; u < m; u++) {
        for (int q = 0; q < p; q++)
            scratch[q] = out[u + q * m];
        for (int q1 = 0; q1 < p; q1++) {
            size_t k = (size_t)u + (size_t)q1 * (size_t)m;
            size_t tw_index = 0;
            pn_cpx acc = scratch[0];

            for (int q = 1; q < p; q++) {
                pn_cpx t;

                tw_index += fstride * k;
                if (tw_index >= n)
                    tw_index %= n;
                t = cpx_mul(scratch[q], plan->twiddles[tw_index]);
                acc.re += t.re;
                acc.im += t.im;
            }
            out[k] = acc;
        }
    }
}

static void fft_stage(pn_cpx *out, const pn_cpx *in, size_t fstride, const int *factors,
                      const pn_fft_plan *plan, pn_cpx *scratch)
{
    int p = factors[0], m = factors[1];
    pn_cpx *out_end = out + (size_t)p * (size_t)m;
    pn_cpx *out_begin = out;

    if (m == 1) {
        for (; out != out_end; out++, in += fstride)
            *out = *in;
    } else {
        for (; out != out_end; out += m, in += fstride)
            fft_stage(out, in, fstride * (size_t)p, factors + 2, plan, scratch);
    }
    out = out_begin;
    if (p == 2)
        butterfly_radix2(out, fstride, plan, m);
    else if (p > 1)
        butterfly_generic(out, fstride, plan, m, p, scratch);
}

int pn_fft_c2c(const pn_fft_plan *plan, const float *in, float *out, int inverse)
{
    int n = plan->n;
    if (n < 1)   /* a plan never has one (pn_fft_plan_new refuses it); gcc cannot see that */
        return -1;
    pn_cpx *scratch = malloc(sizeof(pn_cpx) * (size_t)(plan->max_radix > 1 ? plan->max_radix : 1));
    pn_cpx *src = (pn_cpx *)in;
    pn_cpx *conj_in = NULL;

    if (!scratch)
        return -1;
    if (inverse) {
        conj_in = malloc(sizeof(pn_cpx) * (size_t)n);
        if (!conj_in) {
            free(scratch);
            return -1;
        }
        for (int j = 0; j < n; j++) {
            conj_in[j].re = in[2 * j];
            conj_in[j].im = -in[2 * j + 1];
        }
        src = conj_in;
    }
    fft_stage((pn_cpx *)out, src, 1, plan->factors, plan, scratch);
    if (inverse) {
        for (int j = 0; j < n; j++)
            out[2 * j + 1] = -out[2 * j + 1];
    }
    free(conj_in);
    free(scratch);
    return 0;
}

int pn_fft_r2c(const pn_fft_plan *plan, const float *x, float *out)
{
    int n = plan->n;
    float *buf = malloc(sizeof(float) * 4 * (size_t)n);
    int rc;

    if (!buf)
        return -1;
    for (int j = 0; j < n; j++) {
        buf[2 * j] = x[j];
        buf[2 * j + 1] = 0.0f;
    }
    rc = pn_fft_c2c(plan, buf, buf + 2 * n, 0);
    if (rc == 0)
        memcpy(out, buf + 2 * n, sizeof(float) * 2 * (size_t)(n / 2 + 1));
    free(buf);
    return rc;
}

int pn_fft_c2r(const pn_fft_plan *plan, const float *in, float *x)
{
    int n = plan->n, half = n / 2;
    float *buf = malloc(sizeof(float) * 4 * (size_t)n);
    float scale = 1.0f / (float)n;
    int rc;

    if (!buf)
        return -1;
    for (int k = 0; k <= half; k++) {
        buf[2 * k] = in[2 * k];
        buf[2 * k + 1] = in[2 * k + 1];
    }
    for (int k = half + 1; k < n; k++) {
        buf[2 * k] = in[2 * (n - k)];
        buf[2 * k + 1] = -in[2 * (n - k) + 1];
    }
    rc = pn_fft_c2c(plan, buf, buf + 2 * n, 1);
    if (rc == 0) {
        for (int j = 0; j < n; j++)
            x[j] = buf[2 * n + 2 * j] * scale;
    }
    free(buf);
    return rc;
}

void pn_dft_direct(int n, const float *in, float *out, int inverse)
{
    double sign = inverse ? 1.0 : -1.0;

    for (int k = 0; k < n; k++) {
        double acc_re = 0.0, acc_im = 0.0;

        for (int j = 0; j < n; j++) {
            double phase = sign * 2.0 * M_PI * (double)(((long long)j * k) % n) / (double)n;
            double c = cos(phase), s = sin(phase);

            acc_re += (double)in[2 * j] * c - (double)in[2 * j + 1] * s;
            acc_im += (double)in[2 * j] * s + (double)in[2 * j + 1] * c;
        }
        out[2 * k] = (float)acc_re;
        out[2 * k + 1] = (float)acc_im;
    }
}
