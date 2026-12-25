/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   engine_pool.h
 * @brief  The process-wide CPU thread pool every loaded model shares (USE_THREADS builds), counted by the loaded
 *         models: created by the first load (size: pn_engine_pool_threads, else PN_THREADS, else all cores),
 *         freed by the last free. The quantized matvec uses the same pool (pn_qmv_set_pool).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ENGINE_POOL_H
#define PN_ENGINE_POOL_H

struct fw_pool;

/** The shared pool with one more user, or NULL (no USE_THREADS, or creation failed). */
struct fw_pool *pn_engine_pool_acquire(void);

/** One user fewer; the last one frees the pool. NULL-safe. */
void pn_engine_pool_release(struct fw_pool *pool);

/** Models holding the pool now (tests). */
int pn_engine_pool_users(void);

/** Threads for the pool the next first load creates (0 = PN_THREADS or all cores). */
void pn_engine_pool_threads(int threads);

#endif /* PN_ENGINE_POOL_H */
