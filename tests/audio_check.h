/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   audio_check.h
 * @brief  Shared helpers for the audio and text-core tests: CHECK counter, a fixed-seed
 *         generator and max-abs-difference.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_TESTS_AUDIO_CHECK_H
#define PN_TESTS_AUDIO_CHECK_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int g_failed = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL %s:%d: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        g_failed++; \
    } \
} while (0)

/* splitmix64: fixed, portable test data. */
static inline uint64_t check_rand_u64(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/* Uniform in [-1, 1). */
static inline float check_rand_f(uint64_t *state)
{
    return (float)((double)(check_rand_u64(state) >> 11) * (2.0 / 9007199254740992.0) - 1.0);
}

/* NaN test by bits: -ffast-math lets the compiler drop x != x. */
static inline int check_is_nan(double x)
{
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return ((bits >> 52) & 0x7FF) == 0x7FF && (bits & 0xFFFFFFFFFFFFFull) != 0;
}

static inline double check_max_abs_diff(const float *a, const float *b, size_t n)
{
    double worst = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (check_is_nan(d))
            return 1e300;
        if (d > worst)
            worst = d;
    }
    return worst;
}

static inline int check_report(const char *name)
{
    if (g_failed) {
        fprintf(stderr, "%s: %d check(s) FAILED\n", name, g_failed);
        return 1;
    }
    printf("%s: all checks passed\n", name);
    return 0;
}

#endif /* PN_TESTS_AUDIO_CHECK_H */
