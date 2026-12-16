/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   oracle_pool.h
 * @brief  A small fixed thread pool that splits an index range into contiguous slices.
 *
 * The oracle uses it for matvec rows only: each row is still one thread's dot in ggml's
 * order, so the result does not depend on the thread count.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PANTHEON_ORACLE_POOL_H
#define PANTHEON_ORACLE_POOL_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct pn_oracle_pool pn_oracle_pool;

/** Work on [lo, hi) of a range. */
typedef void (*pn_oracle_range_fn)(void *ctx, int lo, int hi);

/**
 * A pool of n_threads (the caller counts as one), or NULL when n_threads <= 1 or the
 * threads cannot be started (callers then run serially).
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
pn_oracle_pool *pn_oracle_pool_new(int n_threads);

/** Stop and free the pool. NULL-safe. */
void pn_oracle_pool_free(pn_oracle_pool *p);

/**
 * Run fn over [0, n) split into one contiguous slice per thread, and return when all are
 * done. A NULL pool runs fn(ctx, 0, n) on the caller.
 * Thread-safe: no (one caller per pool). Reentrant: no. Signal-safe: no
 */
void pn_oracle_pool_for(pn_oracle_pool *p, int n, pn_oracle_range_fn fn, void *ctx);

#ifdef __cplusplus
}
#endif

#endif /* PANTHEON_ORACLE_POOL_H */
