/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_cache.h
 * @brief  What one live dictation re-decode can keep from the one before: the raw log-mel of frames whose samples
 *         did not change, the encoder rows of whole attention windows (800 frames, 104 rows) whose clamped mel did
 *         not change, and the decoder rows of the prompt up to the last kept window when the state still holds them.
 *         Every kept value is the one a full re-feed computes (the encoder attends inside windows only; the decoder
 *         is causal), so a cached pass gives the uncached pass's transcript.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN3_ASR_CACHE_H
#define PN_QWEN3_ASR_CACHE_H

#include <stddef.h>
#include <stdint.h>

#include "qwen3_asr.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct pn_asr_cache pn_asr_cache;

/** A new, empty cache, or NULL. Free with pn_asr_cache_free. */
pn_asr_cache *pn_asr_cache_new(void);
void pn_asr_cache_free(pn_asr_cache *c);

/** Forget everything (a new dictation). */
void pn_asr_cache_clear(pn_asr_cache *c);

/**
 * The encoder rows of x[0, n) (16 kHz, more than n_fft / 2 samples): *emb gets n_audio x out_dim floats (the cache's,
 * valid until the next call) equal to pn_log_mel + pn_asr_encode over all of x; *stable the leading rows that are the
 * previous call's rows unchanged. 0, or -1 (the cache is then empty).
 *
 * Thread-safe: no (one caller per cache)  Reentrant: no  Signal-safe: no
 */
int pn_asr_cache_encode(pn_asr_cache *c, const pn_asr_ops *ops, const pn_asr_hparams *hp,
                        const pn_asr_encoder_weights *w, const float *x, size_t n, const float **emb, int *n_audio,
                        int *stable);

/**
 * Leading prompt rows the decoder may keep in `st` instead of prefilling them: audio_at + min(stable, the audio rows
 * of the last decode) when `st` still holds this cache's last decode (its asr_tag) and the prompt's first audio_at
 * tokens are that decode's; else 0.
 */
int pn_asr_cache_keep(pn_asr_cache *c, const struct pn_state *st, const uint32_t *tokens, int audio_at, int stable);

/** What the last pn_asr_cache_keep returned (the rows the last decode did not prefill). */
int pn_asr_cache_kept(const pn_asr_cache *c);

/** After a decode of a prompt whose audio rows start at audio_at: `st` now holds it (tags st). 0, or -1. */
int pn_asr_cache_decoded(pn_asr_cache *c, struct pn_state *st, const uint32_t *tokens, int audio_at, int n_audio);

#ifdef __cplusplus
}
#endif

#endif /* PN_QWEN3_ASR_CACHE_H */
