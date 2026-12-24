/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_dit_host.c
 * @brief  Timestep embedding and RoPE tables (see pn_dit_host.h).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "pn_dit_host.h"

#include <math.h>
#include <stddef.h>

int pn_dit_timestep_embed(float t, int dim, float max_period, float *out) {
    if (!out || dim < 2 || dim % 2 || !(max_period > 0))
        return -1;
    const int half = dim / 2;
    const float c = (float)(-log((double)max_period));
    for (int k = 0; k < half; k++) {
        const float f = expf(c * (float)k / (float)half);
        const float a = t * f;
        out[k] = cosf(a);
        out[half + k] = sinf(a);
    }
    return 0;
}

int pn_dit_rope_table_axes(const int *pos, int rows, int n_axes, const int *axes_dims, double theta,
                           float *cos_out, float *sin_out) {
    if (!pos || !axes_dims || !cos_out || !sin_out || rows < 1 || n_axes < 1 || !(theta > 0))
        return -1;
    int half = 0;
    for (int a = 0; a < n_axes; a++) {
        if (axes_dims[a] < 2 || axes_dims[a] % 2)
            return -1;
        half += axes_dims[a] / 2;
    }
    for (int r = 0; r < rows; r++) {
        int p = 0;
        for (int a = 0; a < n_axes; a++) {
            const int d = axes_dims[a];
            for (int j = 0; j < d / 2; j++, p++) {
                const double freq = 1.0 / pow(theta, (double)(2 * j) / d);
                const float ang = (float)((double)pos[r * n_axes + a] * freq);
                cos_out[(size_t)r * half + p] = cosf(ang);
                sin_out[(size_t)r * half + p] = sinf(ang);
            }
        }
    }
    return 0;
}

int pn_dit_rope_table_1d(const int *pos, int rows, int head_dim, float theta, float *cos_out, float *sin_out) {
    if (!pos || !cos_out || !sin_out || rows < 1 || head_dim < 2 || head_dim % 2 || !(theta > 0))
        return -1;
    const int half = head_dim / 2;
    for (int r = 0; r < rows; r++) {
        for (int j = 0; j < half; j++) {
            const float inv = 1.0f / powf(theta, (float)(2 * j) / (float)head_dim);
            const float ang = (float)pos[r] * inv;
            cos_out[(size_t)r * half + j] = cosf(ang);
            sin_out[(size_t)r * half + j] = sinf(ang);
        }
    }
    return 0;
}
