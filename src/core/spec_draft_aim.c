/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file spec_draft_aim.c
 * @brief Implementation of aimed MTP drafts (spec_draft_aim.h).
 *
 * @status Complete.
 * @issues None
 * @todo None
 */
#include "spec_draft_aim.h"

#include <stdlib.h>
#include <string.h>

bool pn_spec_aim_applies(const pn_sampling_params *params)
{
    static int on = -1;

    if (on < 0) {
        const char *env = getenv("PN_TT_SPEC_AIM");
        on = !(env && *env && atoi(env) == 0);
    }
    return on && params && params->temperature > 0.0f && params->repeat_penalty != 1.0f &&
           params->repeat_last_n > 0;
}

void pn_spec_aim_begin(pn_spec_draft_aim *a, const pn_sampling_params *params,
                       const uint32_t *recent, int n_recent, int max_recent, int n_vocab)
{
    a->params = params;
    a->recent = recent;
    a->n_recent = n_recent;
    a->max_recent = max_recent;
    a->n_vocab = n_vocab;
}

/* How many times `token` occurs in the window draft `i`'s row is drawn under: the last
 * max_recent tokens of the base window followed by drafts 0..i-1 (the sampler's sliding window,
 * as the emit loop slides it over accepted drafts). The sampler penalises once per occurrence. */
static int aim_in_window(const pn_spec_draft_aim *a, int i, uint32_t token)
{
    const int total = a->n_recent + i;
    const int len = total < a->max_recent ? total : a->max_recent;
    int j, from, n = 0;

    for (j = i - 1; j >= 0 && j >= i - len; j--)
        n += a->drafts[j] == token;
    from = a->n_recent - (len - i);
    for (j = from < 0 ? 0 : from; j < a->n_recent; j++)
        n += a->recent[j] == token;
    return n;
}

/* RED `aim_wrong_pair` (PN_TT_RED): every draft is the runner-up after the penalty, so the
 * verify must accept fewer drafts (and the output must stay the sampler's own draws). */
static bool aim_red_wrong_pair(void)
{
    static int red = -1;

    if (red < 0)
        red = getenv("PN_TT_RED") && strcmp(getenv("PN_TT_RED"), "aim_wrong_pair") == 0;
    return red != 0;
}

uint32_t pn_spec_aimed_draft(void *ctx, int draft_index, const uint32_t *index, const float *value,
                             uint32_t count)
{
    pn_spec_draft_aim *a = (pn_spec_draft_aim *)ctx;
    const float rp = a->params->repeat_penalty;
    uint32_t i, best = 0u, raw = 0u, second = 0u;
    float bv = 0.0f, rv = 0.0f, sv = 0.0f;
    bool found = false, raw_found = false, second_found = false;

    for (i = 0; i < count; i++) {
        const uint32_t id = index[i];
        float v = value[i];

        if (id >= (uint32_t)a->n_vocab)
            continue;
        if (!raw_found || v > rv || (v == rv && id < raw)) {
            raw = id;
            rv = v;
            raw_found = true;
        }
        /* sampler_apply_repeat_penalty's rule, on the pair: once per occurrence, in order. */
        for (int hits = aim_in_window(a, draft_index, id); hits > 0; hits--)
            v = v > 0.0f ? v / rp : v * rp;
        if (!found || v > bv || (v == bv && id < best)) {
            if (found) {
                second = best;
                sv = bv;
                second_found = true;
            }
            best = id;
            bv = v;
            found = true;
        } else if (!second_found || v > sv || (v == sv && id < second)) {
            second = id;
            sv = v;
            second_found = true;
        }
    }
    if (second_found && aim_red_wrong_pair())
        best = second;
    if (draft_index >= 0 && draft_index < PN_SPEC_AIM_MAX_DRAFTS)
        a->drafts[draft_index] = best;
    a->drafted++;
    if (best != raw)
        a->moved++;
    return best;
}
