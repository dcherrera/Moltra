/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * The CPU forward's sigmoid / SiLU stay finite and accurate for any input, in a vectorised loop
 * built with -ffast-math (CFLAGS): 1 / (1 + expf(-x)) is NaN there for x < -88 on x86 gcc
 * (reciprocal approximation of 1 / inf), which broke the real model's layer-14 HC mixer.
 * -DOLD_SIGMOID builds the old formula: the red proof (expected FAIL on x86 gcc; clang on arm64
 * keeps 1 / inf = 0 and passes it).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "../src/models/qwen4exp.h"
#include "qwen4exp_finite.h"

#define N 4096

#ifdef OLD_SIGMOID
#define SIG(x) (1.0f / (1.0f + expf(-(x))))
#else
#define SIG(x) pn_qwen4exp_sigmoidf(x)
#endif

int main(void) {
    float *x = malloc(N * sizeof(float)), *y = malloc(N * sizeof(float)), *z = malloc(N * sizeof(float));
    if (!x || !y || !z)
        return 2;
    for (int i = 0; i < N; i++)
        x[i] = -300.0f + 400.0f * (float)i / N;   /* -300 .. 100 */
    for (int i = 0; i < N; i++)
        y[i] = SIG(x[i]);
    for (int i = 0; i < N; i++)
        z[i] = x[i] * SIG(x[i]);
    int fails = 0;
    long bad = qwen4exp_first_nonfinite(y, N);
    if (bad >= 0) {
        printf("FAIL sigmoid non-finite at x = %g\n", (double)x[bad]);
        fails++;
    }
    bad = qwen4exp_first_nonfinite(z, N);
    if (bad >= 0) {
        printf("FAIL silu non-finite at x = %g\n", (double)x[bad]);
        fails++;
    }
    double worst = 0.0;
    for (int i = 0; i < N; i++) {
        const double ref = 1.0 / (1.0 + exp(-(double)x[i]));
        const double err = fabs((double)y[i] - ref) / (ref > 1e-30 ? ref : 1e-30);
        if (y[i] == y[i] && x[i] > -80.0f && err > worst)
            worst = err;
    }
    if (worst > 1e-5) {
        printf("FAIL sigmoid relative error %.3g\n", worst);
        fails++;
    }
    printf("test_qwen4exp_sigmoid: %s\n", fails ? "FAIL" : "PASS");
    free(x);
    free(y);
    free(z);
    return fails != 0;
}
