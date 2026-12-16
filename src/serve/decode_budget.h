/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   decode_budget.h
 * @brief  How many decode steps a batched slot may run: its max_tokens, but never
 *         past the session's context cap.
 *
 *         The driver steps a slot until EOS or its budget runs out; each step writes
 *         the KV of the position it consumes. A slot bound at `pos` with budget B
 *         writes positions pos .. pos + B - 1, so B may not exceed ctx_cap - pos. The
 *         budget used to be max_tokens - 1 alone, so a seat that reached its cap kept
 *         stepping past its KV row and the whole step failed for every slot in it.
 *
 * @status Complete
 * @issues None
 * @todo   None
 */

#ifndef PN_SERVE_DECODE_BUDGET_H
#define PN_SERVE_DECODE_BUDGET_H

/* Decode steps after the first token for a slot whose prompt ends at `pos`.
 * `max_tokens` counts the first token, which the prefill produced; ctx_cap <= 0
 * means no cap. Never negative. */
static inline int sg_decode_budget(int max_tokens, int ctx_cap, int pos)
{
    int budget = max_tokens - 1;
    if (ctx_cap > 0 && ctx_cap - pos < budget)
        budget = ctx_cap - pos;
    return budget > 0 ? budget : 0;
}

#endif /* PN_SERVE_DECODE_BUDGET_H */
