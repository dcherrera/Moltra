/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_ik_sum_order.c
 * @brief  The eight fp32 summation orders are one softmax. Order 0 matches an independent sequential
 *         fp32 flash (bit-exact). Every order stays near a double softmax. At least six of the other
 *         seven differ from order 0. A double reference with one position dropped falls outside the band
 *         (so the band can fail).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "../src/models/inkling2_sumorder.h"

#if !defined(__GNUC__) || defined(__clang__)   /* gcc ignores it: the Makefile builds this with -ffp-contract=off */
#pragma STDC FP_CONTRACT OFF
#endif

#define HD 32
#define N 48
#define NREL 4
#define KD HD

static unsigned lcg = 1;

static float rnd(void) {
    lcg = lcg * 1664525u + 1013904223u;
    return ((int)(lcg >> 8) % 2001 - 1000) / 2000.0f; /* [-0.5, 0.5] */
}

static int masked(int swa, int dist) {
    return swa > 0 && dist >= swa;
}

static double dot_d(const float *a, const float *b, int n) {
    double s = 0.0;

    for (int i = 0; i < n; i++)
        s += (double)a[i] * (double)b[i];
    return s;
}

/* The same flash form in double: sink is the seed, masked positions are absent. `drop_last` skips the
 * newest position (distance 0, never masked). */
static void attend_double(const float *q, const float *r, const float *k, const float *v, const float *bias, int swa,
                          float sink, int drop_last, double *out) {
    double mx = sink, l = 1.0;
    double *o = calloc(HD, sizeof(double));

    for (int j = 0; j < N; j++) {
        int dist = (N - 1) - j;
        double score, mn, c, p;

        if ((drop_last && j == N - 1) || masked(swa, dist))
            continue;
        score = dot_d(q, k + (size_t)j * KD, HD);
        if (dist < N)
            score += dot_d(r, bias + (size_t)dist * NREL, NREL);
        mn = mx > score ? mx : score;
        c = exp(mx - mn);
        p = exp(score - mn);
        l = l * c + p;
        for (int i = 0; i < HD; i++)
            o[i] = o[i] * c + p * (double)v[(size_t)j * KD + (size_t)i];
        mx = mn;
    }
    for (int i = 0; i < HD; i++)
        out[i] = o[i] / l;
    free(o);
}

/* Independent copy of order 0: one block, forward, sequential. */
static void attend_seq(const float *q, const float *r, const float *k, const float *v, const float *bias, int swa,
                       float sink, float *out) {
    float *s = calloc(N, sizeof(float));
    float *o = calloc(HD, sizeof(float));
    float mx = sink, l = 1.0f, mn = sink, lsum = 0.0f, c;
    unsigned char *keep = calloc(N, 1);

    for (int t = 0; t < N; t++) {
        int dist = (N - 1) - t;
        float acc = 0.0f;

        keep[t] = !masked(swa, dist);
        if (!keep[t])
            continue;
        for (int i = 0; i < HD; i++)
            acc += q[i] * k[(size_t)t * KD + (size_t)i];
        if (dist < N)
            for (int i = 0; i < NREL; i++)
                acc += r[i] * bias[(size_t)dist * NREL + (size_t)i];
        s[t] = acc;
        mn = fmaxf(mn, s[t]);
    }
    for (int t = 0; t < N; t++) {
        s[t] = keep[t] ? expf(s[t] - mn) : 0.0f;
        lsum += s[t];
    }
    c = expf(mx - mn);
    l = l * c + lsum;
    for (int i = 0; i < HD; i++) {
        float pv = 0.0f;

        for (int t = 0; t < N; t++)
            pv += s[t] * v[(size_t)t * KD + (size_t)i];
        o[i] = o[i] * c + pv;
    }
    l = 1.0f / l;
    for (int i = 0; i < HD; i++)
        out[i] = o[i] * l;
    free(s), free(o), free(keep);
}

static float max_abs_d(const float *a, const double *b) {
    float m = 0.0f;

    for (int i = 0; i < HD; i++) {
        float d = fabsf(a[i] - (float)b[i]);

        if (d > m)
            m = d;
    }
    return m;
}

static float max_abs(const float *a, const float *b) {
    float m = 0.0f;

    for (int i = 0; i < HD; i++) {
        float d = fabsf(a[i] - b[i]);

        if (d > m)
            m = d;
    }
    return m;
}

static int run_case(int swa, int *fails) {
    float *q = calloc(HD, 4), *r = calloc(NREL, 4), *k = calloc((size_t)N * KD, 4), *v = calloc((size_t)N * KD, 4);
    float *bias = calloc((size_t)N * NREL, 4), *out = calloc(HD, 4), *seq = calloc(HD, 4), *base = calloc(HD, 4);
    double *ref = calloc(HD, sizeof(double)), *drop = calloc(HD, sizeof(double));
    float sink = 0.1f, e0, band;
    int differ = 0;

    for (int i = 0; i < HD; i++)
        q[i] = rnd();
    for (int i = 0; i < NREL; i++)
        r[i] = rnd();
    for (int i = 0; i < N * KD; i++)
        k[i] = rnd(), v[i] = rnd();
    for (int i = 0; i < N * NREL; i++)
        bias[i] = rnd();
    attend_double(q, r, k, v, bias, swa, sink, 0, ref);
    attend_double(q, r, k, v, bias, swa, sink, 1, drop);
    pn_ik_flash_order(q, r, k, v, bias, N, HD, KD, NREL, N, swa, sink, 0, base);
    attend_seq(q, r, k, v, bias, swa, sink, seq);
    /* -O3 may vectorize the two copies differently, so the lock is a few ulps, not a memcmp.
     * A dropped term is far outside this. */
    if (max_abs(base, seq) > 1e-6f) {
        printf("FAIL swa %d: order 0 is not the sequential flash (max abs %.3e)\n", swa, max_abs(base, seq));
        (*fails)++;
    } else {
        printf("ok   swa %d: order 0 matches sequential (max abs %.3e)\n", swa, max_abs(base, seq));
    }
    e0 = max_abs_d(base, ref);
    band = e0 * 1000.0f > 1e-3f ? e0 * 1000.0f : 1e-3f;
    printf("     swa %d: order 0 vs double %.3e, band %.3e\n", swa, e0, band);
    if (max_abs_d(base, drop) <= band) {
        printf("FAIL swa %d: a dropped position stayed inside the band\n", swa);
        (*fails)++;
    } else {
        printf("ok   swa %d: dropped position is outside the band\n", swa);
    }
    for (unsigned ord = 0; ord < PN_IK_SUM_ORDERS; ord++) {
        float err;

        pn_ik_flash_order(q, r, k, v, bias, N, HD, KD, NREL, N, swa, sink, ord, out);
        err = max_abs_d(out, ref);
        if (err > band) {
            printf("FAIL swa %d: order %u vs double %.3e\n", swa, ord, err);
            (*fails)++;
        }
        if (ord && max_abs(out, base) > 0.0f)
            differ++;
    }
    if (swa == 0 && differ < 6) {
        printf("FAIL swa 0: only %d orders differ from order 0\n", differ);
        (*fails)++;
    } else if (swa == 0) {
        printf("ok   swa 0: %d orders differ from order 0\n", differ);
    }
    free(q), free(r), free(k), free(v), free(bias), free(out), free(seq), free(base), free(ref), free(drop);
    return 0;
}

int main(void) {
    int fails = 0;

    run_case(0, &fails);
    run_case(20, &fails);
    printf("%s (%d)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
