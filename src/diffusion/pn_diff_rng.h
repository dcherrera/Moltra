/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_diff_rng.h
 * @brief  Seeded Gaussian noise for diffusion samplers: the Philox4x32-10 + Box-Muller generator
 *         behind torch's CUDA `torch.randn(generator=...)`, on the host, so every backend starts
 *         from the same latent and a seed reproduces a CUDA reference run.
 *
 * Element k of a call is Philox(counter = {offset, 0, k, 0}, key = seed) followed by one
 * Box-Muller output (the sine branch); each call then advances the offset by one. Values are
 * computed in f32; the uniform scale-and-offset is one fused multiply-add (fmaf), so results are
 * the same whatever the compiler contracts.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_DIFF_RNG_H
#define PN_DIFF_RNG_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Generator state: the seed and the per-call offset. */
typedef struct {
    uint64_t seed;
    uint32_t offset;
} pn_diff_rng;

/** Seed a generator (offset 0), as torch.Generator().manual_seed(seed). */
void pn_diff_rng_seed(pn_diff_rng *rng, uint64_t seed);

/**
 * Fill out[0 .. n) with N(0, 1) samples (one torch.randn call of n elements) and advance the
 * offset. With `bf16_round`, each value is then rounded to bf16 (nearest even) and widened
 * back, as a reference that draws its noise in bf16.
 *
 * Thread-safe: no (the generator). Reentrant: yes. Signal-safe: yes
 */
void pn_diff_rng_randn(pn_diff_rng *rng, float *out, size_t n, int bf16_round);

#ifdef __cplusplus
}
#endif

#endif /* PN_DIFF_RNG_H */
