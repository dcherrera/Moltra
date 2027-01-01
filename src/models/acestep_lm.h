/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_lm.h
 * @brief  The ACE-Step 5 Hz LM planner on the CPU (Qwen3 dense through llama.c, F32 view of the BF16 file): the
 *         plan phase writes the chain of thought when a song field is missing (bpm, duration, key, time signature),
 *         under the CoT state machine with the given fields injected; the codes phase writes the song's audio codes,
 *         two rows per token (the conditioned prompt and the negative one, l = u + cfg * (c - u)), the head computed
 *         only for the rows the codes phase may pick (end + codes 0..63,999), exactly int(duration * 5) codes then
 *         the end.
 *         Sampling: temperature, then top-k, then top-p (nucleus), on a seeded generator of our own.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ACESTEP_LM_H
#define PN_ACESTEP_LM_H

#include <stdint.h>

#include "../core/engine.h"
#include "../formats/gguf.h"
#include "llama_view.h"
#include "acestep_lm_fsm.h"
#include "acestep_lm_prompt.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PN_ACE_LM_CODES_ALLOWED 64000   /* the codes phase picks codes 0 .. 63,999 (the original's processor) */
#define PN_ACE_LM_CODES_PER_SECOND 5
#define PN_ACE_LM_PLAN_BUDGET 2048      /* plan-phase tokens at most */

typedef struct {
    float temperature, top_p, cfg;
    int top_k;              /* 0 = off */
    uint64_t seed;
    int use_cot_caption;    /* 1: the CoT's caption replaces the request's (the reference's default) */
    int use_fsm;            /* 1: the plan phase under the CoT state machine */
    int full_head;          /* on an accelerator, 1: the codes phase reads the full head (tests) */
    int no_pair;            /* on an accelerator, 1: each CFG row stepped alone, not both at once (tests) */
} pn_ace_lm_opts;

/** Defaults: temperature 0.85, top-p 0.9, top-k off, CFG 2.0, seed 0, CoT caption on, state machine on. */
void pn_ace_lm_defaults(pn_ace_lm_opts *o);

typedef struct pn_ace_lm {
    pn_model *model;                 /* the F32 view, llama.c */
    ft_tokenizer *tok;
    const pn_gguf_tensor_info *head_ti;
    const void *head;                /* token_embd [vocab][hidden] of the source file (tied head), BF16 / F32 */
    int vocab, hidden, max_seq;
    int on_die;                      /* the model runs on an accelerator: its head there, full logits back */
    int codes_head;                  /* the accelerator's logits are the codes' rows only (the codes phase) */
} pn_ace_lm;

/** Load from the LM GGUF (arch qwen3); `f` must stay open while the LM is used. max_seq sizes each row's KV; fmt
 *  as the text encoder's (F32 or BF16 matrices). */
int pn_ace_lm_load(pn_ace_lm *lm, pn_gguf_file *f, int max_seq, pn_llama_view_format fmt);
/** pn_ace_lm_load; attach non-NULL: a lazy view moved onto an accelerator by attach (its forward and head
 *  there; the codes phase picks its rows from the full logits). */
int pn_ace_lm_load_ex(pn_ace_lm *lm, pn_gguf_file *f, int max_seq, pn_llama_view_format fmt,
                      int (*attach)(pn_model *));
void pn_ace_lm_free(pn_ace_lm *lm);

/** out[i] = head row rows[i] . h (h = the final-normed hidden). */
void pn_ace_lm_head(const pn_ace_lm *lm, const float *h, const int *rows, int n_rows, float *out);

/** The full-vocabulary logits after the prompt ids[n] (one fresh row). 0 or -1. */
int pn_ace_lm_prompt_logits(pn_ace_lm *lm, const int *ids, int n, float *logits);

/** Seeded generator for sampling. */
typedef struct {
    uint64_t s;
} pn_ace_rng;
void pn_ace_rng_seed(pn_ace_rng *r, uint64_t seed);

/** Sample from logits[V] (modified in place): temperature <= 0 is greedy. Returns the index. */
int pn_ace_lm_sample(float *logits, int V, float temperature, float top_p, int top_k, pn_ace_rng *r);

/** Tests: 1 makes the nucleus sort every candidate (the reference its bucket shortcut must equal), 0 restores it. */
void pn_ace_lm_sample_sort_all(int on);

/**
 * Plan a song: the plan phase when bpm, duration, key or time signature is missing (fills `meta`, gap fill), then
 * the codes phase into *codes (malloc'd, values 0 .. 63,999), *n_codes = int(duration * 5). `cancel` (may be NULL)
 * is asked once per token; nonzero stops with -2. 0, -1 or -2.
 */
int pn_ace_lm_plan(pn_ace_lm *lm, pn_ace_lm_meta *meta, const pn_ace_lm_opts *o, int **codes, int *n_codes,
                   int (*cancel)(void *), void *user);

/**
 * Teacher forcing for the gate: after the codes prompt of `meta` (cond row only), feed codes[n] and write the
 * restricted logits before each code into out[(n + 1)][1 + PN_ACE_LM_CODES_ALLOWED] (column 0 = end). 0 or -1.
 */
int pn_ace_lm_teacher(pn_ace_lm *lm, const pn_ace_lm_meta *meta, const int *codes, int n, float *out);

#ifdef __cplusplus
}
#endif

#endif /* PN_ACESTEP_LM_H */
