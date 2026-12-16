/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_ops.c
 * @brief  Inkling 2 Mini CPU ops: RMSNorm, L2 clip, attention over the depth, short convolution.
 * Sums run in double where the reference graph's CPU kernels do (norm and softmax sums), so the
 * fp32 results stay within rounding of the oracle's.
 * @status New 2026-12-15.
 * @issues None
 * @todo   None
 */
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "inkling2.h"

void pn_ik_rmsnorm(const float *x, const float *w, int n, float eps, float *out) {
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        sum += (double)(x[i] * x[i]);
    const float scale = 1.0f / sqrtf((float)(sum / n) + eps);
    for (int i = 0; i < n; i++)
        out[i] = w ? (x[i] * scale) * w[i] : x[i] * scale;
}

void pn_ik_clip(float *v, const float *scale, int n, float thr) {
    double sum = 0.0;
    if (scale)
        for (int i = 0; i < n; i++)
            v[i] *= scale[i];
    for (int i = 0; i < n; i++)
        sum += (double)(v[i] * v[i]);
    const float inv = 1.0f / fmaxf(sqrtf((float)sum), thr);
    for (int i = 0; i < n; i++)
        v[i] = (v[i] * inv) * thr;
}

/* softmax(x * scale) in place, max-subtracted, double sum */
static void softmax_scaled(float *x, int n, float scale) {
    float mx = -FLT_MAX;
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        mx = fmaxf(mx, x[i] * scale);
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] * scale - mx);
        sum += x[i];
    }
    for (int i = 0; i < n; i++)
        x[i] = (float)(x[i] / sum);
}

void pn_ik_mix(const float *const *blocks, int n_blocks, const float *cur, const float *queries, int nq, int n,
               float *out) {
    const int rows = n_blocks + 1;
    float *states = malloc((size_t)rows * (size_t)n * sizeof(float));
    float scores[PN_IK_MAX_LAYERS + 1];
    if (!states)
        abort();
    /* the oracle's order: newest block first, then the oldest, then cur */
    for (int r = 0; r < n_blocks; r++)
        pn_ik_rmsnorm(blocks[n_blocks - 1 - r], NULL, n, 1e-6f, states + (size_t)r * (size_t)n);
    pn_ik_rmsnorm(cur, NULL, n, 1e-6f, states + (size_t)n_blocks * (size_t)n);
    for (int q = 0; q < nq; q++) {
        const float *query = queries + (size_t)q * (size_t)n;
        for (int r = 0; r < rows; r++) {
            float dot = 0.0f;
            for (int i = 0; i < n; i++)
                dot += states[(size_t)r * (size_t)n + (size_t)i] * query[i];
            scores[r] = dot;
        }
        softmax_scaled(scores, rows, 1.0f / sqrtf((float)n));
        for (int i = 0; i < n; i++) {
            float acc = 0.0f;
            for (int r = 0; r < rows; r++)
                acc += scores[r] * states[(size_t)r * (size_t)n + (size_t)i];
            out[(size_t)q * (size_t)n + (size_t)i] = acc;
        }
    }
    free(states);
}

void pn_ik_conv(const float *cur, const float *w, float *hist, int conv, int channels, const float *taps,
                int heads, float *out) {
    const int past = conv - 1, per_head = taps ? channels / heads : 1;
    const float scale = 1.0f / sqrtf((float)((taps ? 2 : 1) * conv + 1));
    for (int c = 0; c < channels; c++) {
        float acc = 0.0f;
        for (int k = 0; k < past; k++)
            acc += hist[(size_t)k * (size_t)channels + (size_t)c] * w[(size_t)c * (size_t)conv + (size_t)k];
        acc += cur[c] * w[(size_t)c * (size_t)conv + (size_t)past];
        if (taps) {
            const float *t = taps + (size_t)(c / per_head) * (size_t)conv;
            for (int lag = 0; lag < conv; lag++) {
                const float x = lag == 0 ? cur[c] : hist[(size_t)(past - lag) * (size_t)channels + (size_t)c];
                acc += x * t[lag];
            }
        }
        out[c] = (cur[c] + acc) * scale;
    }
    /* history: drop the oldest row, append cur (the pre-conv input) */
    memmove(hist, hist + channels, (size_t)(past - 1) * (size_t)channels * sizeof(float));
    memcpy(hist + (size_t)(past - 1) * (size_t)channels, cur, (size_t)channels * sizeof(float));
}
