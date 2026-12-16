/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   batch_sched_turn_order.h
 * @brief  Shortest-first among the prefills waiting for the GPU turn.
 *
 *         The turnstile is FIFO by ticket. A prefill that hands the turn over
 *         because a much shorter prefill waits (bs_pd_shorter_waiting) then
 *         gave it to the OLDEST waiter, often another long prompt queued
 *         earlier: a 474-token compaction turn sat behind four 30k prefills
 *         for ~16 min and the client gave up.
 *
 *         Now, whenever the turn passes on, the waiting prefills' tickets are
 *         permuted among themselves so the shortest fresh prefill (one that
 *         has not started, with an estimate) holds the earliest of them, when
 *         the prefill that would otherwise go is longer by more than `margin`
 *         tokens. Decode steps and finalizes keep their tickets. A prefill
 *         that yielded mid-range never jumps: equal long prompts stay FIFO and
 *         so keep advancing in turn (QWEN35_BS_PREFILL_RR_MS).
 *
 *         Gate: QWEN35_BS_TURN_SHORTEST, on unless =0. Scheduling only: every
 *         prefill that gave the turn up saved its state first (the protocol
 *         every yield uses) and a fresh one has touched nothing, so the order
 *         changes no session's tokens.
 *
 * @status Complete
 * @issues None
 * @todo   None
 */

#ifndef PN_SERVE_BATCH_SCHED_TURN_ORDER_H
#define PN_SERVE_BATCH_SCHED_TURN_ORDER_H

#include <limits.h>
#include <stdbool.h>

/* One waiting prefill, in ticket order. */
typedef struct {
    int  left;    /* tokens it has left to prefill; <= 0 = unknown */
    bool fresh;   /* has not started: may move ahead */
} bs_turn_prefill;

/* Parse QWEN35_BS_TURN_SHORTEST: on unless the value is "0". */
static inline bool bs_turn_shortest_parse(const char *value)
{
    return !(value && value[0] == '0' && value[1] == '\0');
}

/* Which of the `n` waiting prefills `p` (ticket order) should take the
 * earliest prefill ticket: the fresh one with the fewest tokens left (the
 * earliest on a tie), when p[0] is longer than it by more than `margin`
 * (unknown counts as longest). Returns 0 when the order stands. */
static inline int bs_turn_pick(const bs_turn_prefill *p, int n, int margin)
{
    if (!p || n < 2)
        return 0;
    int best = -1;
    for (int i = 0; i < n; i++)
        if (p[i].fresh && p[i].left > 0 && (best < 0 || p[i].left < p[best].left))
            best = i;
    if (best <= 0)
        return 0;
    const long head = p[0].left > 0 ? p[0].left : INT_MAX;
    return (long)p[best].left + margin < head ? best : 0;
}

#endif /* PN_SERVE_BATCH_SCHED_TURN_ORDER_H */
