/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_log.h
 * @brief  The engine's log sink: library code logs through pn_logf, which goes to the function the embedding
 *         program set with pn_set_log_fn (default: stderr). The last message logged on a thread is kept so a
 *         failed call can hand its reason back (pn_log_last).
 *
 * @status Done.
 * @issues Modules outside the load / inference path (serve, local, TT, CUDA bring-up tools) still write stderr.
 * @todo   None
 */
#ifndef PN_LOG_H
#define PN_LOG_H

#ifdef __cplusplus
extern "C" {
#endif

/** printf-style log line through the sink (a trailing newline is optional). */
void pn_logf(const char *fmt, ...) __attribute__((format(printf, 1, 2)));

/** The last message pn_logf produced on this thread ("" when none), without its newline. */
const char *pn_log_last(void);

/** Forget this thread's last message. */
void pn_log_clear(void);

#ifdef __cplusplus
}
#endif

#endif /* PN_LOG_H */
