/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_diff_rng.c
 * @brief  Philox4x32-10 counter-based generator and the Box-Muller transform (see pn_diff_rng.h).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "pn_diff_rng.h"

#include <math.h>
#include <string.h>

#define PHILOX_M0 0xD2511F53u
#define PHILOX_M1 0xCD9E8D57u
#define PHILOX_W0 0x9E3779B9u
#define PHILOX_W1 0xBB67AE85u

void pn_diff_rng_seed(pn_diff_rng *rng, uint64_t seed) {
    rng->seed = seed;
    rng->offset = 0;
}

/* Ten Philox4x32 rounds on one counter. */
static void philox4x32_10(uint32_t c[4], uint32_t k0, uint32_t k1) {
    for (int r = 0; r < 10; r++) {
        const uint64_t v1 = (uint64_t)c[0] * PHILOX_M0;
        const uint64_t v2 = (uint64_t)c[2] * PHILOX_M1;
        c[0] = (uint32_t)(v2 >> 32) ^ c[1] ^ k0;
        c[1] = (uint32_t)v2;
        c[2] = (uint32_t)(v1 >> 32) ^ c[3] ^ k1;
        c[3] = (uint32_t)v1;
        k0 += PHILOX_W0;
        k1 += PHILOX_W1;
    }
}

/* Box-Muller sine branch on two 32-bit draws in f32. The scale-and-offset is one fused multiply-add
 * (as a CUDA build and the arm64 reference build compute it), so the result does not depend on
 * whether this compiler would contract it. */
static float box_muller(uint32_t x, uint32_t y) {
    const float two_pow32_inv = 2.3283064e-10f;
    const float two_pow32_inv_2pi = 2.3283064e-10f * 6.2831855f;
    const float u = fmaf((float)x, two_pow32_inv, two_pow32_inv / 2);
    const float v = fmaf((float)y, two_pow32_inv_2pi, two_pow32_inv_2pi / 2);
    const float s = sqrtf(-2.0f * logf(u));
    return s * sinf(v);
}

static float round_bf16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    if ((x & 0x7f800000u) != 0x7f800000u)
        x = (x + 0x7fffu + ((x >> 16) & 1u)) & 0xffff0000u;
    memcpy(&f, &x, sizeof(f));
    return f;
}

void pn_diff_rng_randn(pn_diff_rng *rng, float *out, size_t n, int bf16_round) {
    const uint32_t k0 = (uint32_t)rng->seed, k1 = (uint32_t)(rng->seed >> 32);
    for (size_t k = 0; k < n; k++) {
        uint32_t c[4] = { rng->offset, 0u, (uint32_t)k, 0u };
        philox4x32_10(c, k0, k1);
        const float v = box_muller(c[0], c[1]);
        out[k] = bf16_round ? round_bf16(v) : v;
    }
    rng->offset++;
}
