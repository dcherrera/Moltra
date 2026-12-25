/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_ops_cpu_seq.c
 * @brief  CPU reference ops for the codec transformers: RMSNorm, NEOX RoPE, embedding-row gather.
 *
 * RMSNorm sums squares in double (one fixed order), then scales in f32. RoPE follows the reference's default
 * init: inv_freq[i] = 1 / theta^(2i / dim) in f32, angle = position * inv_freq in f32, rotate-half pairs (i, i + dim/2).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "vocoder_ops_cpu_internal.h"

#include <math.h>
#include <string.h>

void pn_voc_cpu_rms_norm(int rows, int dim, float eps, const pn_vbuf *x, const pn_vbuf *w, pn_vbuf *y)
{
    for (int r = 0; r < rows; r++) {
        const float *xr = x->ptr + (size_t)r * dim;
        float *yr = y->ptr + (size_t)r * dim;
        double ss = 0.0;

        for (int i = 0; i < dim; i++)
            ss += (double)xr[i] * xr[i];
        float inv = 1.0f / sqrtf((float)(ss / dim) + eps);
        for (int i = 0; i < dim; i++)
            yr[i] = w->ptr[i] * (xr[i] * inv);
    }
}

void pn_voc_cpu_rope_neox(int rows, int heads, int dim, int pos0, float theta, pn_vbuf *x)
{
    int half = dim / 2;
    float inv_freq[256];

    if (half > 256)
        return;
    for (int i = 0; i < half; i++)
        inv_freq[i] = 1.0f / powf(theta, (float)(2 * i) / (float)dim);
    for (int r = 0; r < rows; r++) {
        float pos = (float)(pos0 + r);

        for (int i = 0; i < half; i++) {
            float a = pos * inv_freq[i], c = cosf(a), s = sinf(a);

            for (int h = 0; h < heads; h++) {
                float *v = x->ptr + ((size_t)r * heads + h) * dim;
                float x1 = v[i], x2 = v[i + half];

                v[i] = x1 * c - x2 * s;
                v[i + half] = x2 * c + x1 * s;
            }
        }
    }
}

void pn_voc_cpu_gather_rows(int rows, int dim, const pn_vbuf *table, const int *ids, int accumulate, pn_vbuf *y)
{
    for (int r = 0; r < rows; r++) {
        const float *src = table->ptr + (size_t)ids[r] * dim;
        float *dst = y->ptr + (size_t)r * dim;

        if (!accumulate) {
            memcpy(dst, src, sizeof(float) * (size_t)dim);
            continue;
        }
        for (int i = 0; i < dim; i++)
            dst[i] += src[i];
    }
}
