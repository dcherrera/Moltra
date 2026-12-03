/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen35moe_prefill_embed.c
 * @brief  The batched prefill's host embedding gathers (see the header).
 *
 * @status U.3 levers 2 and 3.
 * @issues None
 * @todo   None
 */
#include "qwen35moe_prefill_embed.h"

void pn_prefill_embed_gather(pn_prefill_embed_fn fn, void *ctx, size_t width,
                             const uint32_t *tokens, int rows, float *dst)
{
    for (int r = 0; r < rows; r++)
        fn(ctx, tokens[r], dst + (size_t)r * width);
}

const float *pn_prefill_embed_next_rows(pn_prefill_embed_fn fn, void *ctx, size_t width,
                                        float *trunk, int rows, uint32_t next_last)
{
    fn(ctx, next_last, trunk + (size_t)rows * width);
#ifdef PN_PREFILL_EMBED_RED_SHIFT
    /* RED: the trunk rows unshifted — row r embeds tokens[r], not tokens[r + 1]. */
    return trunk;
#else
    return trunk + width;
#endif
}

static void *embed_ahead_run(void *arg)
{
    pn_prefill_embed_ahead *a = (pn_prefill_embed_ahead *)arg;

    pn_prefill_embed_gather(a->fn, a->ctx, a->width, a->tokens, a->rows, a->spare);
    return NULL;
}

static void embed_ahead_join(pn_prefill_embed_ahead *a)
{
    if (a->running) {
        (void)pthread_join(a->thread, NULL);
        a->running = false;
    }
}

int pn_prefill_embed_ahead_start(pn_prefill_embed_ahead *a, const uint32_t *tokens, int rows)
{
    if (!a || !a->fn || !a->spare || !tokens || rows < 1)
        return -1;
    embed_ahead_join(a);
    a->tokens = tokens;
    a->rows = rows;
    if (pthread_create(&a->thread, NULL, embed_ahead_run, a) != 0) {
        a->tokens = NULL;
        a->rows = 0;
        return -1;
    }
    a->running = true;
    return 0;
}

bool pn_prefill_embed_ahead_take(pn_prefill_embed_ahead *a, const uint32_t *tokens, int rows,
                                 float **live)
{
    bool hit;

    if (!a || !live)
        return false;
#ifndef PN_PREFILL_EMBED_RED_NO_JOIN
    embed_ahead_join(a);
#endif
    hit = a->tokens && a->tokens == tokens && a->rows == rows;
    if (hit) {
        float *gathered = a->spare;

        a->spare = *live;
        *live = gathered;
    }
    a->tokens = NULL;
    a->rows = 0;
    return hit;
}

void pn_prefill_embed_ahead_cancel(pn_prefill_embed_ahead *a)
{
    if (!a)
        return;
    embed_ahead_join(a);
    a->tokens = NULL;
    a->rows = 0;
}
