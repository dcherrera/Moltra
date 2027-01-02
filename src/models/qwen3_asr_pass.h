/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_pass.h
 * @brief  One Qwen3-ASR pass over prepared audio with an optional assistant prefix (qwen3_asr.c): the step the live
 *         stream (qwen3_asr_stream.c) repeats. Internal to the engine.
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN3_ASR_PASS_H
#define PN_QWEN3_ASR_PASS_H

#include <stddef.h>

#include "../../include/moltra.h"

struct pn_asr_cache;

/**
 * Transcribe `n` samples of 16 kHz mono float PCM, used as given (no resampling or peak normalisation; the caller
 * prepared them), in one pass. `prefix` (NULL or "" = none) is text appended after the prompt's assistant turn
 * (special tokens such as <asr_text> recognised), as the reference streaming re-feed does; the model continues it.
 * `out` gets the parsed transcript of prefix + generated text; `*raw` (when not NULL) that raw text (caller frees).
 * Audio shorter than 0.5 s is zero-padded to it. With `cache` (qwen3_asr_cache.h; NULL = none) the pass reuses what
 * the cache's previous pass computed and stays bit-identical to an uncached one. 0, or -1 with the reason logged.
 *
 * Thread-safe: no (one caller per state). Reentrant: no. Signal-safe: no
 */
int pn_asr_pass(pn_model *model, pn_state *state, const float *pcm16k, size_t n, const pn_asr_opts *opts,
                const char *prefix, struct pn_asr_cache *cache, pn_asr_result *out, char **raw);

/**
 * pn_asr_pass with a draft: the `nd` ids of `draft` (the raw text the pass likely writes from the prefix on, as
 * pn_asr_last_ids gives the last pass's) are checked in batched passes after the prefix when they start with the
 * prefix's ids (else no draft). The text is pn_asr_pass's up to the batched rows' arithmetic (a near tie). check:
 * nonzero checks the prefix as pn_asr_pass does (pn_asr_last_greedy); 0 skips that batched pass (-1 there).
 *
 * Thread-safe: no (one caller per state). Reentrant: no. Signal-safe: no
 */
int pn_asr_pass_draft(pn_model *model, pn_state *state, const float *pcm16k, size_t n, const pn_asr_opts *opts,
                      const char *prefix, struct pn_asr_cache *cache, const int *draft, int nd, int check,
                      pn_asr_result *out, char **raw);

/**
 * The live finish: pn_asr_transcribe's result on `n` samples at `sample_rate` (resampled, peak normalised, split
 * past the longest pass), but a one-piece clip reuses what `cache` (the stream's) computed and decodes with the `nd`
 * ids of `draft` (the live raw text's, pn_asr_last_ids; NULL = none) checked in batched passes: every kept token is
 * the greedy one, so the text is the offline decode's up to the batched rows' arithmetic (a near tie). 0, or -1
 * with the reason logged.
 *
 * Thread-safe: no (one caller per state). Reentrant: no. Signal-safe: no
 */
int pn_asr_finish(pn_model *model, pn_state *state, const float *pcm, size_t n, int sample_rate,
                  const pn_asr_opts *opts, struct pn_asr_cache *cache, const int *draft, int nd,
                  pn_asr_result *out);

/**
 * Put the prompt rows up to the end of the first `windows` whole encoder windows (800 frames, 104 rows each) of
 * `n` samples of 16 kHz audio in `state`: what pn_asr_finish with `cache` will keep instead of prefilling them.
 * The samples must reach past those windows' last frame (n >= windows * 800 * hop + n_fft / 2), and the later
 * finish must see the same samples there; rows the state already holds for the cache are not prefilled again.
 * No decode. 0, or -1 with the reason logged.
 *
 * Thread-safe: no (one caller per state). Reentrant: no. Signal-safe: no
 */
int pn_asr_prime(pn_model *model, pn_state *state, const float *pcm16k, size_t n, const pn_asr_opts *opts,
                 struct pn_asr_cache *cache, int windows);

/**
 * The live stream's segments (qwen3_asr_stream.c): the least seconds a segment runs before a pause may end it,
 * from PN_ASR_SEGMENTS (0 = off: every pass re-reads all the audio); unset: the default where `model`'s KV lives on
 * a die (its states' host rings are lazy pages), else 0 (a second state would hold a whole eager ring).
 * Thread-safe: yes.
 */
double pn_asr_segment_min_s(const pn_model *model);

/** A dictation's segments (tests and the trace): how many ended, the live one's first sample (at the stream's rate,
 * from its dictation start), where the last ended one's audio ends, the whole encoder windows primed, and the rows
 * the last decode on the whole audio's state kept (pn_asr_cache_kept). */
typedef struct {
    int segs;
    size_t seg_at, ended_at;
    int primed, kept;
} pn_asr_stream_segs;
void pn_asr_stream_segs_get(const pn_asr_stream *s, pn_asr_stream_segs *out);

/** Tokens the last pass on this thread took from its draft (0 without one): tests and the trace. */
int pn_asr_last_drafted(void);

/** Where a draft goes on after a prefix: the index p whose draft[0, p) reads the same bytes as the prefix's np ids
 * (0 for no prefix), or -1 when no draft token ends there. Thread-safe: yes. */
int pn_asr_draft_after_prefix(pn_model *m, const int *draft, int nd, const uint32_t *pre, int np);

/** Batched draft passes the last pass on this thread ran after its prefill's own (0 when the prefill's pass took the
 * whole draft): tests and the trace. */
int pn_asr_last_verify_passes(void);

/** The last pass on this thread: 1 when its raw text is what the plain greedy decode of its audio writes (no
 * prefix, or every prefix token the greedy one after the rows before it), 0 when a prefix token is not, -1 when
 * that was not checked. */
int pn_asr_last_greedy(void);

/** The last pass's raw text as token ids on this thread (the prefix it was fed, then what it generated): *n of
 * them, valid until the next pass on this thread. */
const int *pn_asr_last_ids(int *n);

/**
 * The live stream's prefix for chunk `chunk_id` (qwen3_asr_stream.c), the reference rule: "" for the first 2 chunks,
 * else `raw`'s tokens (special tokens recognised) minus the last 5, one more while their decode is not whole UTF-8.
 * New string (caller frees), or NULL.
 *
 * Thread-safe: yes (the tokenizer is read only). Reentrant: yes. Signal-safe: no
 */
char *pn_asr_rollback_prefix(pn_model *model, const char *raw, int chunk_id);

/**
 * Transcript text as the model's token ids, the way the reference tokenizer encodes it: <|...|> names and the
 * transcript tag (the asr_text token's own text, <asr_text>) as their special tokens, the rest through the BPE.
 * *n ids, new array (caller frees), or NULL.
 *
 * Thread-safe: yes (the tokenizer is read only). Reentrant: yes. Signal-safe: no
 */
int *pn_asr_text_ids(pn_model *model, const char *text, int *n);

#endif /* PN_QWEN3_ASR_PASS_H */
