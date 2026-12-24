/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_acestep_dcw.c
 * @brief  ACE-Step DCW correction against its closed form per frame pair: a low-band push of s moves both frames of
 *         a pair by s/2 * ((a + b) - (c + d)), a high-band push by +-s/2 * ((a - b) - (c - d)); an odd last frame
 *         moves by (sL + sH)/2 * (x - y). Checked for every mode at several t, even and odd T, plus the turbo
 *         defaults, the zero / OFF cases and argument checks.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/models/acestep_dcw.h"

static int failures;
#define CHECK(cond, ...)                                                                                     \
    do {                                                                                                     \
        if (!(cond)) {                                                                                       \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                      \
            printf(__VA_ARGS__);                                                                             \
            printf("\n");                                                                                    \
            failures++;                                                                                      \
        }                                                                                                    \
    } while (0)

static unsigned rng_state = 12345u;
static float frand(void)
{
    rng_state = rng_state * 1664525u + 1013904223u;
    return (float)((rng_state >> 8) & 0xffff) / 32768.0f - 1.0f;
}

/* The expected result in double from the per-pair closed form. */
static void expect(const float *x, const float *y, int T, int C, double sl, double sh, double *out)
{
    for (int i = 0; 2 * i < T; i++)
        for (int c = 0; c < C; c++) {
            const int i0 = 2 * i * C + c, i1 = i0 + C;
            if (2 * i + 1 < T) {
                const double dl = (x[i0] + (double)x[i1]) - (y[i0] + (double)y[i1]);
                const double dh = (x[i0] - (double)x[i1]) - (y[i0] - (double)y[i1]);
                out[i0] = x[i0] + sl / 2 * dl + sh / 2 * dh;
                out[i1] = x[i1] + sl / 2 * dl - sh / 2 * dh;
            } else {
                out[i0] = x[i0] + (sl + sh) / 2 * ((double)x[i0] - y[i0]);
            }
        }
}

static void run_case(pn_ace_dcw_mode mode, float scaler, float high, float t, int T, int C)
{
    const int n = T * C;
    float *x = malloc(sizeof(float) * n), *y = malloc(sizeof(float) * n);
    float *s = malloc(sizeof(float) * pn_ace_dcw_scratch(T, C));
    double *want = malloc(sizeof(double) * n);
    for (int i = 0; i < n; i++) {
        x[i] = frand();
        y[i] = frand();
    }
    double sl = 0, sh = 0;
    if (mode == PN_ACE_DCW_LOW)
        sl = (double)(t * scaler);
    else if (mode == PN_ACE_DCW_HIGH)
        sh = (double)((1.0f - t) * scaler);
    else if (mode == PN_ACE_DCW_DOUBLE) {
        sl = (double)(t * scaler);
        sh = (double)((1.0f - t) * high);
    }
    if (mode == PN_ACE_DCW_PIX)
        for (int i = 0; i < n; i++)
            want[i] = x[i] + (double)scaler * ((double)x[i] - y[i]);
    else
        expect(x, y, T, C, sl, sh, want);
    pn_ace_dcw d = { mode, scaler, high, 1 };
    CHECK(pn_ace_dcw_apply(&d, x, y, T, C, t, s) == 0, "apply mode %d", mode);
    double worst = 0;
    for (int i = 0; i < n; i++)
        worst = fmax(worst, fabs(x[i] - want[i]));
    CHECK(worst < 2e-6, "mode %d t %.2f T %d C %d: max error %.3g", mode, t, T, C, worst);
    free(x);
    free(y);
    free(s);
    free(want);
}

static void test_modes(void)
{
    const float ts[] = { 1.0f, 0.75f, 0.3f, 0.0f };
    const int Ts[] = { 2, 9, 250, 251 };
    for (int a = 0; a < 4; a++)
        for (int b = 0; b < 4; b++) {
            run_case(PN_ACE_DCW_DOUBLE, 0.05f, 0.02f, ts[a], Ts[b], 64);
            run_case(PN_ACE_DCW_LOW, 0.1f, 0.0f, ts[a], Ts[b], 3);
            run_case(PN_ACE_DCW_HIGH, 0.1f, 0.0f, ts[a], Ts[b], 5);
            run_case(PN_ACE_DCW_PIX, 0.07f, 0.0f, ts[a], Ts[b], 2);
        }
    /* a large push so a wrong band split cannot hide inside the tolerance */
    run_case(PN_ACE_DCW_DOUBLE, 2.0f, 3.0f, 0.4f, 7, 4);
}

static void test_defaults_and_identity(void)
{
    pn_ace_dcw d;
    pn_ace_dcw_defaults(&d);
    CHECK(d.mode == PN_ACE_DCW_DOUBLE && d.scaler == 0.05f && d.high_scaler == 0.02f && d.on_final == 1,
          "defaults: mode %d scaler %g high %g final %d", d.mode, d.scaler, d.high_scaler, d.on_final);

    float x[6] = { 1, 2, 3, 4, 5, 6 }, y[6] = { 0 }, keep[6];
    memcpy(keep, x, sizeof(x));
    pn_ace_dcw off = { PN_ACE_DCW_OFF, 1.0f, 1.0f, 1 };
    CHECK(pn_ace_dcw_apply(&off, x, y, 3, 2, 0.5f, NULL) == 0 && memcmp(x, keep, sizeof(x)) == 0, "OFF changed x");
    /* double at t = 1 with no low scaler: both coefficients are 0, no scratch needed, x untouched */
    pn_ace_dcw zero = { PN_ACE_DCW_DOUBLE, 0.0f, 0.5f, 1 };
    CHECK(pn_ace_dcw_apply(&zero, x, y, 3, 2, 1.0f, NULL) == 0 && memcmp(x, keep, sizeof(x)) == 0,
          "zero coefficients changed x");
    CHECK(pn_ace_dcw_apply(&d, x, y, 3, 2, 0.5f, NULL) == -1, "missing scratch accepted");
    CHECK(pn_ace_dcw_apply(&d, x, y, 0, 2, 0.5f, NULL) == -1, "T = 0 accepted");
    CHECK(pn_ace_dcw_apply(NULL, x, y, 3, 2, 0.5f, NULL) == -1, "NULL config accepted");
    CHECK(pn_ace_dcw_scratch(251, 64) == 4L * 126 * 64, "scratch size %ld", pn_ace_dcw_scratch(251, 64));
}

int main(void)
{
    test_modes();
    test_defaults_and_identity();
    if (failures) {
        printf("test_acestep_dcw: %d FAILED\n", failures);
        return 1;
    }
    printf("test_acestep_dcw: all passed\n");
    return 0;
}
