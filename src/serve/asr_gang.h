/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   asr_gang.h
 * @brief  Pass rounds: several live sessions' passes on one model run at once, their decoder rows stacked into one
 *         forward (pn_llama_rows_multi), each session's result the one it gets alone.
 * @status complete
 * @issues None
 * @todo   None
 *
 * A thread that would take the model's turn for a pass enters the model's gang instead: it joins the running round
 * between two of its steps while that round is young (2 s), else waits for the next one, then runs its pass on its
 * own thread while the round's other members run theirs. Every device call of a member goes to the round's runner
 * (the thread's ASR device hook): the runner waits until each member has a call waiting or has left, then runs the
 * waiting decoder rows in one stacked call and the other device work one call at a time, and wakes them. The runner
 * holds the model's turn for the whole round (the caller's lock callbacks), so nothing else runs on the model
 * meanwhile.
 */
#ifndef PN_ASR_GANG_H
#define PN_ASR_GANG_H

#include <pthread.h>

#include "../core/engine.h"

typedef struct asr_gang asr_gang;

/** How the runner takes and gives back the model's turn (called on the runner's thread, with lock). */
typedef void (*asr_gang_lock_fn)(pthread_mutex_t *lock);

/**
 * The gang of the model behind `lock` (made on first use), or NULL when passes there cannot stack (the model does
 * not run the stacked rows: not on the die). take / give: the model's turn, taken by the runner for each round.
 *
 * Thread-safe: yes. Reentrant: no. Signal-safe: no
 */
asr_gang *asr_gang_for(pn_model *model, pthread_mutex_t *lock, asr_gang_lock_fn take, asr_gang_lock_fn give);

/** Join the running round while it is young, else the next one (blocks until in); the thread's device calls go to
 * its runner until asr_gang_leave. */
void asr_gang_enter(asr_gang *g);

/** Leave the round (the thread's device hook is cleared). */
void asr_gang_leave(asr_gang *g);

/** How long posted calls wait for members busy on the host (PN_ASR_GANG_WAIT_US at creation; tests). */
void asr_gang_set_wait_us(asr_gang *g, long us);

/** Rounds run and the largest stacked call so far: steps, prompt rows or encoders of that many sessions (tests). */
void asr_gang_stats(const asr_gang *g, unsigned long *rounds, int *most_stacked);

#endif /* PN_ASR_GANG_H */
