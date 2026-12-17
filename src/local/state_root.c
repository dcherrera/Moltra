/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   state_root.c
 * @brief  Implementation of the default state root (see state_root.h).
 *
 * @status Complete
 * @issues None
 * @todo   None
 */

#include "state_root.h"

#include <stdio.h>
#include <sys/stat.h>

int pn_local_state_root(const char *home, char *out, size_t cap, int *old_out)
{
    struct stat sb;
    int old = 0;

    if (old_out)
        *old_out = 0;
    if (snprintf(out, cap, "%s/.moltra", home) >= (int)cap)
        return -1;
    if (stat(out, &sb) != 0) {
        char prev[1024];
        if (snprintf(prev, sizeof(prev), "%s/.pantheon", home) < (int)sizeof(prev) &&
            stat(prev, &sb) == 0 && S_ISDIR(sb.st_mode)) {
            if (snprintf(out, cap, "%s", prev) >= (int)cap)
                return -1;
            old = 1;
        }
    }
    if (old_out)
        *old_out = old;
    return 0;
}
