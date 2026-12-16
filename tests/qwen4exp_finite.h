/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Non-finite check for the qwen4exp tests. Bit test on the exponent field: isnan / isfinite and
 * float compares are folded away under -ffast-math (a NaN then compares as a tie), the bits are not.
 */
#ifndef QWEN4EXP_FINITE_H
#define QWEN4EXP_FINITE_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/** Index of the first NaN / Inf in x[0..n), or -1 when all are finite. */
static inline long qwen4exp_first_nonfinite(const float *x, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint32_t b;
        memcpy(&b, &x[i], sizeof(b));
        if ((b & 0x7f800000u) == 0x7f800000u)
            return (long)i;
    }
    return -1;
}

#endif /* QWEN4EXP_FINITE_H */
