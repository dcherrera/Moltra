/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_lm_prompt.h
 * @brief  The ACE-Step 5 Hz LM's prompts (Qwen3 chat template, built as token ids: the special tokens by id, the
 *         text by BPE), the chain-of-thought YAML the codes phase is conditioned on, and the parse of a generated
 *         CoT back into song metadata (gap fill: a field the user gave is never overwritten).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ACESTEP_LM_PROMPT_H
#define PN_ACESTEP_LM_PROMPT_H

#include "acestep_prompt.h"
#include "tokenizer/tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

/** The negative prompt of the codes phase's unconditional row (the original's default). */
#define PN_ACE_LM_NEGATIVE "NO USER INPUT"

/** Song metadata the LM reads and fills (owned strings; NULL / 0 = not given). */
typedef struct {
    char *caption, *lyrics, *keyscale, *timesig, *language;
    int bpm;
    double duration_s;
} pn_ace_lm_meta;

typedef enum {
    PN_ACE_LM_PLAN,          /* the plan phase: caption + lyrics, the assistant turn open (the LM writes <think>...) */
    PN_ACE_LM_PLAN_UNCOND,   /* the plan phase's unconditional row: lyrics only */
    PN_ACE_LM_CODES,         /* the codes phase: the plan phase's prompt + <think>\n<CoT YAML></think>\n\n */
    PN_ACE_LM_CODES_UNCOND   /* the codes phase's unconditional row: the negative prompt, an empty think block */
} pn_ace_lm_prompt_kind;

/** Copy the request's fields (instrumental: lyrics "[Instrumental]", language "unknown"). 0 or -1. */
int pn_ace_lm_meta_from(pn_ace_lm_meta *m, const pn_ace_prompt_in *in);
void pn_ace_lm_meta_free(pn_ace_lm_meta *m);

/** The DiT request fields of m (borrowed pointers; from_codes left 0). */
pn_ace_prompt_in pn_ace_lm_meta_prompt(const pn_ace_lm_meta *m);

/** The CoT YAML (keys sorted, caption wrapped as yaml.dump does at column 80, each line ending "\n"); malloc'd. */
char *pn_ace_lm_cot_yaml(const pn_ace_lm_meta *m);

/** Prompt token ids of `kind` into *ids (malloc'd), count in *n. 0 or -1. */
int pn_ace_lm_prompt(ft_tokenizer *tok, const pn_ace_lm_meta *m, pn_ace_lm_prompt_kind kind, int **ids, int *n);

/**
 * Parse a generated CoT ("<think>\n...</think>...", the tags as text) into `out`, filling only the fields `out` does
 * not have (the caption is taken when use_cot_caption). Duration: 120 s when none, at most 600 s.
 * 1 when a bpm or a duration was read, else 0.
 */
int pn_ace_lm_parse_cot(const char *text, pn_ace_lm_meta *out, int use_cot_caption);

#ifdef __cplusplus
}
#endif

#endif /* PN_ACESTEP_LM_PROMPT_H */
