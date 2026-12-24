/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep.h
 * @brief  ACE-Step 1.5 turbo, the DiT side of a song on the CPU op table: the caption and lyric prompts, the text
 *         encoder, the condition encoder, the context (LM codes detokenized, or silence), the turbo sampler -> the
 *         clean latent x0 [T][64] at 25 Hz. T = 5 per code, else int(duration * 25), rounded up to the DiT patch
 *         (the C reference's rule), so an odd length runs one more frame.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ACESTEP_H
#define PN_ACESTEP_H

#include "acestep_cond.h"
#include "acestep_dit.h"
#include "acestep_prompt.h"
#include "acestep_sample.h"
#include "acestep_te.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PN_ACE_CAPTION_MAX_TOKENS 256
#define PN_ACE_LYRIC_MAX_TOKENS 2048
#define PN_ACE_FRAMES_PER_SECOND 25
#define PN_ACE_FRAMES_PER_CODE 5

/** One song request (DiT side). */
typedef struct {
    pn_ace_prompt_in prompt;  /* from_codes is set from `codes` */
    const int *codes;         /* the LM's 5 Hz codes (0 .. 63,999), or NULL: text2music from silence */
    int n_codes;
    pn_ace_sample_opts sample;
} pn_acestep_req;

typedef struct pn_acestep {
    pn_gguf_file *dit_f, *te_f;
    pn_ace_dit dit;
    pn_ace_cond cond;
    pn_ace_te te;
} pn_acestep;

/** Open the DiT GGUF (acestep-dit) and the text encoder GGUF (qwen3) on the CPU (threads 0 = all). 0 or -1. */
int pn_acestep_open(pn_acestep *a, const char *dit_path, const char *te_path, int threads);
void pn_acestep_close(pn_acestep *a);

/** Latent frames the request runs (see the file comment), or -1 (no length, or beyond the silence latent). */
int pn_acestep_frames(const pn_acestep *a, const pn_acestep_req *r);

/**
 * The song's clean latent into x0[pn_acestep_frames][64]. `on_step` gets the sampler's steps (nonzero cancels),
 * `dump` every named stage: "text_hidden", "lyric_embed", the condition encoder's, "detok_output", "context" and the
 * sampler's / DiT's. PN_DIFF_OK, PN_DIFF_CANCELLED or PN_DIFF_ERROR.
 */
int pn_acestep_latents(pn_acestep *a, const pn_acestep_req *r, float *x0, pn_diff_step_fn on_step, void *user,
                       pn_ace_dump_fn dump, void *duser);

#ifdef __cplusplus
}
#endif

#endif /* PN_ACESTEP_H */
