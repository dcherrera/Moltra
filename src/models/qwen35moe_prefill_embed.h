/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen35moe_prefill_embed.h
 * @brief  The batched prefill's host embedding gathers, off the critical path.
 *
 * Two exact levers (U.3), each on its own knob in qwen35moe_prefill_tt.c:
 *
 *   EMBED AHEAD (`PN_TT_PREFILL_EMBED_AHEAD`, lever 3). Each pass gathered its rows' embeddings
 *   on the host before its stage (1.50 s at 28k, 14 passes, U.2): the card idle. A worker
 *   thread now gathers pass n+1's rows into a second buffer while pass n runs; pass n+1 swaps
 *   it in. The same rows through the same function: the same floats.
 *
 *   MTP ROWS FROM THE TRUNK (`PN_TT_MTP_EMBED_REUSE`, lever 2). The MTP prompt layer embeds
 *   `next[r] = tokens[r + 1]` for the pass's rows: rows 1..rows-1 of the trunk's own gather,
 *   plus one token. So it embeds that one token into the row past the trunk's last and uploads
 *   from the trunk buffer one row in (1.6 s of the MTP layer's 4.6 s at 28k k3, U.2).
 *
 * Pure: no device. The embedding function is the caller's (pn_qwen35moe_model_embed_row).
 *
 * @status U.3 levers 2 and 3.
 * @issues None
 * @todo   None
 */
#ifndef QWEN35MOE_PREFILL_EMBED_H
#define QWEN35MOE_PREFILL_EMBED_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** One token's embedding row, `width` floats, into `dst`. Must be safe off the main thread. */
typedef void (*pn_prefill_embed_fn)(void *ctx, uint32_t token, float *dst);

/** Rows `tokens[0..rows)` into `dst`, row r at `dst + r * width`. */
void pn_prefill_embed_gather(pn_prefill_embed_fn fn, void *ctx, size_t width,
                             const uint32_t *tokens, int rows, float *dst);

/**
 * Lever 2: given `trunk` = the gather of `tokens[0..rows)` with room for one row past it,
 * embed `next_last` (= tokens[rows]) at row `rows` and return `trunk + width`: the gather of
 * `tokens[1..rows]`, row for row.
 */
const float *pn_prefill_embed_next_rows(pn_prefill_embed_fn fn, void *ctx, size_t width,
                                        float *trunk, int rows, uint32_t next_last);

/** Lever 3: one gather on a worker thread, into `spare`. */
typedef struct {
    pn_prefill_embed_fn fn;
    void *ctx;
    size_t width;
    float *spare;          /**< what the worker fills; traded for the live buffer on a take */
    const uint32_t *tokens; /**< the rows `spare` holds or will hold */
    int rows;
    bool running;
    pthread_t thread;
} pn_prefill_embed_ahead;

/** Start gathering `tokens[0..rows)` into `a->spare`. A gather still running is joined first.
 *  @return 0, or -1 when no thread started (nothing recorded: the pass gathers inline). */
int pn_prefill_embed_ahead_start(pn_prefill_embed_ahead *a, const uint32_t *tokens, int rows);

/** Join the worker. When it gathered exactly `tokens[0..rows)` (same pointer, same count),
 *  trade `*live` for the gathered buffer and return true; else false with `*live` untouched.
 *  The record is cleared either way. */
bool pn_prefill_embed_ahead_take(pn_prefill_embed_ahead *a, const uint32_t *tokens, int rows,
                                 float **live);

/** Join the worker (if any) and clear the record. */
void pn_prefill_embed_ahead_cancel(pn_prefill_embed_ahead *a);

#ifdef __cplusplus
}
#endif

#endif /* QWEN35MOE_PREFILL_EMBED_H */
