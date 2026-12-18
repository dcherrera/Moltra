/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   state_root.h
 * @brief  The root of the default state and store dirs: <home>/.moltra, or
 *         <home>/.pantheon when only that one exists (an install from before the
 *         rename). The old dir is used in place: nothing is copied, linked or
 *         migrated, so a Pantheon build reads the same files after a rollback.
 *
 * @status Complete
 * @issues None
 * @todo   Drop the .pantheon fallback when the transition period ends.
 */

#ifndef PN_LOCAL_STATE_ROOT_H
#define PN_LOCAL_STATE_ROOT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Write the root for `home` into out: "<home>/.moltra" when it exists or when
 * "<home>/.pantheon" is not a directory, else "<home>/.pantheon".
 * @param old_out  set to 1 when the old root was picked, else 0; may be NULL
 * @return 0, or -1 when the path does not fit in cap
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
int pn_local_state_root(const char *home, char *out, size_t cap, int *old_out);

#ifdef __cplusplus
}
#endif

#endif /* PN_LOCAL_STATE_ROOT_H */
