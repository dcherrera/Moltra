/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   batch_sched_prefill_rr.h
 * @brief  Round-robin prefill across sessions: how long a prefill may hold the
 *         GPU turn while another session's prefill waits for it.
 *
 *         Without it a prefill keeps the turn until its range ends unless a
 *         decode step, a finished reply or a clearly shorter prefill needs it:
 *         a prefill that starts alone runs its whole range in the wide
 *         pipeline, an overlap prefill hands over only to one 512+ tokens
 *         shorter, and the chunk loop never yields to a prefill. With every
 *         seat filling at once the seats therefore prefill one after another
 *         (a long prompt behind two others waits for both).
 *
 *         With a quantum of `quantum_ms` (QWEN35_BS_PREFILL_RR_MS, 0 = off),
 *         a prefill that has held the turn that long hands it over at its
 *         next quiet point (a chunk boundary, a drained wide pipeline, a
 *         quiesced overlap cursor) whenever another prefill waits. The FIFO
 *         turnstile then serves the waiters in order and the yielder queues
 *         behind them, so N filling seats advance in turn, with decode steps
 *         between as before.
 *
 *         Scheduling only: the hand-over saves the prefill into the slot's
 *         own block and the next chunk re-seeds from it (the protocol every
 *         existing yield uses), so each session's tokens are bit-identical at
 *         any quantum.
 *
 * @status Complete
 * @issues None
 * @todo   None
 */

#ifndef PN_SERVE_BATCH_SCHED_PREFILL_RR_H
#define PN_SERVE_BATCH_SCHED_PREFILL_RR_H

#include <stdbool.h>
#include <stdlib.h>

/* Off by default; the cap keeps a typo from meaning "never hand over". */
#define BS_PREFILL_RR_MS_DEFAULT 0
#define BS_PREFILL_RR_MS_MAX     600000

/* Parse a QWEN35_BS_PREFILL_RR_MS value: NULL/empty = the default, negative =
 * off, otherwise clamped to BS_PREFILL_RR_MS_MAX. */
static inline int bs_prefill_rr_ms_parse(const char *value)
{
    if (!value || !value[0])
        return BS_PREFILL_RR_MS_DEFAULT;
    int ms = atoi(value);
    if (ms < 0)
        ms = 0;
    if (ms > BS_PREFILL_RR_MS_MAX)
        ms = BS_PREFILL_RR_MS_MAX;
    return ms;
}

/* Should the prefill that has held the turn `held_ms` hand it to one of
 * `prefills_waiting` queued prefills? */
static inline bool bs_prefill_rr_should_yield(int quantum_ms, double held_ms,
                                              int prefills_waiting)
{
    return quantum_ms > 0 && prefills_waiting > 0 && held_ms >= (double)quantum_ms;
}

/* May the wide pipeline pause before injecting chunk `step` of a range it
 * splits into at least `n_chunks` chunks? Not before the first chunk (nothing
 * would be gained) and never once every chunk is in: a range that ends in a
 * pause skips its head, and the last position's logits would be lost. */
static inline bool bs_prefill_rr_pause_ok(int step, int n_chunks)
{
    return step >= 1 && step < n_chunks;
}

#endif /* PN_SERVE_BATCH_SCHED_PREFILL_RR_H */
