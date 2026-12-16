/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * The G3 non-finite guard finds NaN and Inf, also when built with -ffast-math (the test target
 * uses CFLAGS), and passes finite data (zero, subnormal, large).
 */
#include <stdio.h>
#include <stdlib.h>

#include "qwen4exp_finite.h"

static int fails;

static void expect(const char *what, long got, long want) {
    if (got != want) {
        printf("FAIL %s: got %ld, want %ld\n", what, got, want);
        fails++;
    }
}

int main(void) {
    volatile uint32_t nan_bits = 0x7fc00000u, inf_bits = 0xff800000u, sub_bits = 0x00000001u;
    float nanf, inff, subf;
    memcpy(&nanf, (const void *)&nan_bits, sizeof(nanf));
    memcpy(&inff, (const void *)&inf_bits, sizeof(inff));
    memcpy(&subf, (const void *)&sub_bits, sizeof(subf));

    float ok[6] = {0.0f, -1.5f, 3.0e38f, subf, 1.0f, -0.0f};
    expect("finite", qwen4exp_first_nonfinite(ok, 6), -1);
    float a[6] = {1, 2, 3, nanf, 5, 6};
    expect("nan at 3", qwen4exp_first_nonfinite(a, 6), 3);
    float b[6] = {1, 2, 3, 4, 5, inff};
    expect("-inf at 5", qwen4exp_first_nonfinite(b, 6), 5);
    float c[1] = {nanf};
    expect("nan only", qwen4exp_first_nonfinite(c, 1), 0);
    expect("empty", qwen4exp_first_nonfinite(c, 0), -1);

    printf("test_qwen4exp_finite: %s\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
