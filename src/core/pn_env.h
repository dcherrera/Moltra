/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_env.h
 * @brief  Product environment variables under the new name with the old one as a fallback.
 *
 *         pn_env("NO_THINK") reads MOLTRA_NO_THINK; when that is not set it reads
 *         PANTHEON_NO_THINK (the name before the rename) and says once on stderr that the
 *         old name is in use. PN_* knobs are not product names and are read directly.
 *
 * @status Complete
 * @issues The once-per-name note is per translation unit, so a name read from two files
 *         can be noted twice.
 * @todo   Drop the PANTHEON_ fallback when the transition period ends.
 */

#ifndef PN_ENV_H
#define PN_ENV_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PN_ENV_PREFIX     "MOLTRA_"
#define PN_ENV_OLD_PREFIX "PANTHEON_"

/** @brief MOLTRA_<name>, else PANTHEON_<name> (noted once), else NULL. */
static inline const char *pn_env(const char *name)
{
    static const char *noted[16];
    char key[96];
    snprintf(key, sizeof key, PN_ENV_PREFIX "%s", name);
    const char *v = getenv(key);
    if (v) return v;
    snprintf(key, sizeof key, PN_ENV_OLD_PREFIX "%s", name);
    v = getenv(key);
    if (!v) return NULL;
    for (size_t i = 0; i < sizeof noted / sizeof noted[0]; i++) {
        if (noted[i] && strcmp(noted[i], name) == 0) return v;
        if (!noted[i]) {
            noted[i] = name;
            fprintf(stderr, "note: %s is now " PN_ENV_PREFIX "%s; the old name still works\n", key, name);
            return v;
        }
    }
    return v;
}

#endif /* PN_ENV_H */
