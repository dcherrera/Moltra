/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_diff_sched.c
 * @brief  Flow-matching schedules (see pn_diff_sched.h).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "pn_diff_sched.h"

#include <math.h>
#include <string.h>

double pn_diff_shift(double t, double shift) {
    return shift * t / (1.0 + (shift - 1.0) * t);
}

int pn_diff_sched_flow(int steps, double shift, pn_diff_sigmas *out) {
    if (!out || steps < 1 || steps > PN_DIFF_MAX_STEPS || !(shift > 0))
        return -1;
    memset(out, 0, sizeof(*out));
    out->n = steps;
    for (int i = 0; i < steps; i++)
        out->sigma[i] = (float)pn_diff_shift(1.0 - (double)i / steps, shift);
    out->sigma[steps] = 0.0f;
    return 0;
}

int pn_diff_sched_table(const float *table, int n, pn_diff_sigmas *out) {
    if (!table || !out || n < 1 || n > PN_DIFF_MAX_STEPS)
        return -1;
    for (int i = 0; i < n; i++)
        if (!(table[i] > 0.0f && table[i] <= 1.0f) || (i && !(table[i] < table[i - 1])))
            return -1;
    memset(out, 0, sizeof(*out));
    out->n = n;
    memcpy(out->sigma, table, (size_t)n * sizeof(float));
    out->sigma[n] = 0.0f;
    return 0;
}

int pn_diff_sched_snap(const float *valid, int n_valid, const float *want, int n, float *out) {
    if (!valid || !want || !out || n_valid < 1 || n < 1)
        return -1;
    for (int i = 0; i < n; i++) {
        int best = 0;
        for (int j = 1; j < n_valid; j++) {
            const float dj = fabsf(valid[j] - want[i]), db = fabsf(valid[best] - want[i]);
            if (dj < db || (dj == db && valid[j] > valid[best]))
                best = j;
        }
        out[i] = valid[best];
    }
    return 0;
}
