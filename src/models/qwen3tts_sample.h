/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_sample.h
 * @brief  Qwen3-TTS token sampling (talker codebook 0 and the code predictor's codebooks 1-15), in the order the
 *         reference's generate() applies it.
 * @status complete
 * @issues None
 * @todo   None
 *
 * Order: repetition penalty over the ids generated so far (logit > 0 divided, else multiplied), eos masked while
 * fewer than `min_new` were generated, ids [suppress_lo, suppress_hi) masked except eos, then temperature, top-k,
 * top-p, softmax and one draw from a seeded xorshift stream. temperature <= 0 is greedy (argmax after the masks
 * and the penalty; ties go to the lowest id).
 */
#ifndef PN_MODELS_QWEN3TTS_SAMPLE_H
#define PN_MODELS_QWEN3TTS_SAMPLE_H

#include <stdint.h>

typedef struct {
    float temperature, top_p, repetition_penalty;   /* 0.9, 1.0, 1.05 (talker); 0.9, 1.0, 1.0 (code predictor) */
    int top_k;                                      /* 50; 0 = off */
    int eos, min_new;                               /* eos 2150 masked before min_new (2); eos < 0: none */
    int suppress_lo, suppress_hi;                   /* [2048, 3072) on the talker; equal = none */
} pn_q3t_sampling;

/**
 * Pick the next id from `logits` (n values; modified in place). `hist` holds the n_hist ids generated so far.
 * Returns the id, or -1 when every id is masked.
 * Thread-safe: yes (the caller owns `rng`). Reentrant: yes. Signal-safe: no
 */
int pn_q3t_sample(float *logits, int n, const pn_q3t_sampling *s, const int *hist, int n_hist, uint64_t *rng);

#endif /* PN_MODELS_QWEN3TTS_SAMPLE_H */
