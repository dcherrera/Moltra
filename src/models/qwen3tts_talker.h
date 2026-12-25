/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_talker.h
 * @brief  Qwen3-TTS generation: text (+ a speaker x-vector) -> codec frames ([frames][16] codes).
 * @status complete
 * @issues None
 * @todo   - [ ] ICL prompts (reference text + reference codes: needs the codec encoder)
 *
 * The talker runs on the dense Qwen3 path through the decoder table (prefill rows with embedding overrides,
 * final-normed hidden out); the code predictor runs here on the op table with its own KV (16 positions, new each
 * frame). Prompt, per reference `generate()` with the x-vector-only voice and streaming text (spec §4h): role rows,
 * the codec prefix (think / language / x-vector / pad / bos) added to tts_pad / tts_bos text rows, the first text
 * token + codec bos; the rest of the text (+ tts_eos) is added to the frames' input rows one per frame.
 */
#ifndef PN_MODELS_QWEN3TTS_TALKER_H
#define PN_MODELS_QWEN3TTS_TALKER_H

#include <stddef.h>
#include <stdint.h>

struct pn_model;

typedef struct {
    const char *text;
    const char *lang;          /* "english", ... or NULL / "auto" */
    const float *xvec;         /* speaker x-vector (d floats), or NULL: no speaker row */
    uint64_t seed;             /* the draw stream; same seed, same codes */
    int max_frames;            /* 0 = the model's default */
    int greedy;                /* 1: argmax for both the talker and the code predictor */
    int non_streaming;         /* 1: the whole text in the prompt (the reference's non_streaming_mode; llama.cpp) */
    float repetition_penalty;  /* talker penalty; 0 = the model's (1.05) */
    /* Teacher forcing (G1a / G1c): frame f is fed force_codes[f * 16 ..] instead of our draws (the code
     * predictor's steps too), for n_force_frames frames, then one more talker step; *codes then holds our own picks
     * under that forcing. */
    const int *force_codes;
    int n_force_frames;
    /* Per step (NULL = off): frame, k = 0 the talker (raw codec logits, n_vocab of them) or k = 1..15 the code
     * predictor's step for codebook k, and our pick there (-1 on the forced run's closing talker step). */
    void (*on_step)(void *user, int frame, int k, const float *logits, int n_vocab, int picked);
    void *step_user;
} pn_q3tts_gen_opts;

/**
 * Generate codec frames. *codes (malloc'd, [*frames][16]) on success. 0, or -1 with a reason in err.
 * Thread-safe: no (one call per model at a time). Reentrant: no. Signal-safe: no
 */
int pn_q3tts_generate(struct pn_model *model, const pn_q3tts_gen_opts *o, int **codes, int *frames, char *err,
                      size_t err_cap);

#endif /* PN_MODELS_QWEN3TTS_TALKER_H */
