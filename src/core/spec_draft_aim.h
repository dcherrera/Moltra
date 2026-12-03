/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file spec_draft_aim.h
 * @brief Aimed MTP drafts for speculative SAMPLING under the shared-randomness rule: each draft
 *        is the argmax of the head's top-N after the request's repeat penalty over the window the
 *        verify row will be drawn under.
 *
 * @status Complete. CPU code; the card hands the head's (index, value) pairs.
 * @issues None
 * @todo None
 *
 * Why: a sampled verify row draws from p AFTER the repeat penalty (greedy rows take none: a pure
 * argmax), and a draft d is accepted with probability p(d), so the best single draft is the
 * penalised argmax. The head's raw argmax misses it whenever its top token sits in the last
 * repeat_last_n tokens and the penalty demotes it. Under the shared-randomness rule every
 * emitted token is the plain sampler's own draw (pn_spec_sample_choose), so which tokens are
 * drafted moves the acceptance only, never a byte of output; no uniform is drawn here.
 * Not used with true speculative sampling (c->q, spec_sampling_chooser.h), whose drafts are
 * drawn from q. `PN_TT_SPEC_AIM=0` off. Red `PN_TT_RED=aim_wrong_pair`: the runner-up is drafted.
 */
#ifndef PN_SPEC_DRAFT_AIM_H
#define PN_SPEC_DRAFT_AIM_H

#include <stdbool.h>
#include <stdint.h>

#include "engine.h"

/** Drafts one cycle can hold (the verify's 15 drafts). */
#define PN_SPEC_AIM_MAX_DRAFTS 15

/** One cycle's aiming state: the window the first draft's row is drawn under and the drafts
 *  chosen so far (each later row's window is that window followed by the drafts before it). */
typedef struct pn_spec_draft_aim {
    const pn_sampling_params *params;
    const uint32_t *recent;   /**< the cycle's base window, the seed included */
    int n_recent, max_recent;
    int n_vocab;
    uint32_t drafts[PN_SPEC_AIM_MAX_DRAFTS];
    unsigned long drafted;    /**< drafts chosen (all cycles) */
    unsigned long moved;      /**< of them, drafts that differ from the head's raw argmax */
} pn_spec_draft_aim;

/** Does this request aim its drafts? Sampled (temperature > 0), a repeat penalty other than 1
 *  over a window, and `PN_TT_SPEC_AIM` not 0. */
bool pn_spec_aim_applies(const pn_sampling_params *params);

/** Before a cycle's drafts: the window the first draft's row is drawn under. */
void pn_spec_aim_begin(pn_spec_draft_aim *a, const pn_sampling_params *params,
                       const uint32_t *recent, int n_recent, int max_recent, int n_vocab);

/**
 * A pn_spec_draft_fn: draft `draft_index`'s top-N (index, value) pairs -> the best pair after the
 * repeat penalty over this draft's window (largest value, lowest id on a tie; pairs past the
 * vocabulary skipped). @return the draft
 */
uint32_t pn_spec_aimed_draft(void *ctx, int draft_index, const uint32_t *index, const float *value,
                             uint32_t count);

#endif /* PN_SPEC_DRAFT_AIM_H */
