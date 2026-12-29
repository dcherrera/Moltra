/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_fbits.h
 * @brief  -inf and NaN as float bit patterns, for code built with -ffast-math.
 *
 *         -ffast-math implies -ffinite-math-only: the INFINITY and NAN macros are then
 *         undefined behaviour (clang warns on each use) and a float compare against them may
 *         be folded away. The sparse-logits rows mark an absent entry with the -inf bit
 *         pattern and their readers test that pattern (PN_NEG_INF_BITS, engine.c), so a
 *         producer writes exactly those bits through pn_f32_neg_inf(); the value is the same
 *         one the macro gave. pn_f32_nan() is a quiet NaN for "not measured" slots that are
 *         only stored and printed.
 *
 * @status Complete
 * @issues None
 * @todo   None
 */
#ifndef PN_FBITS_H
#define PN_FBITS_H

#include <stdint.h>
#include <string.h>

/* Bit pattern of -inf as written by the sparse-logits producers. */
#define PN_NEG_INF_BITS 0xff800000u
/* A quiet NaN. */
#define PN_NAN_BITS 0x7fc00000u

_Static_assert(sizeof(float) == sizeof(uint32_t), "float bit patterns are 32 bits");

static inline float pn_f32_from_bits(uint32_t bits)
{
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline float pn_f32_neg_inf(void) { return pn_f32_from_bits(PN_NEG_INF_BITS); }
static inline float pn_f32_nan(void) { return pn_f32_from_bits(PN_NAN_BITS); }

#endif /* PN_FBITS_H */
