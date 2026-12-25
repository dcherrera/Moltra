/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_sample.c
 * @brief  Qwen3-TTS sampling chain (qwen3tts_sample.h): penalty, masks, temperature, top-k, top-p, one draw.
 *
 * Top-k keeps every id whose logit is >= the k-th largest (ties at the edge stay, as the reference's warper);
 * top-p (only when < 1) drops the ids whose ascending cumulative probability is <= 1 - top_p, always keeping the
 * most likely one.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "qwen3tts_sample.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../core/sampling_modifiers.h"

/* A finite sentinel: the tree builds with -ffast-math, where infinities are undefined. */
#define MASKED (-1e30f)

static int is_masked(float v)
{
    return v <= -1e29f;
}

static int cmp_desc(const void *a, const void *b)
{
    float x = *(const float *)a, y = *(const float *)b;
    return x < y ? 1 : x > y ? -1 : 0;
}

/* The k-th largest of the unmasked values (k >= 1), or MASKED when fewer exist. */
static float kth_largest(const float *v, int n, int k, float *tmp)
{
    int m = 0;
    for (int i = 0; i < n; i++)
        if (!is_masked(v[i]))
            tmp[m++] = v[i];
    if (m == 0)
        return MASKED;
    qsort(tmp, (size_t)m, sizeof(float), cmp_desc);
    return tmp[(k < m ? k : m) - 1];
}

static void top_p_mask(float *v, int n, float top_p, float *tmp)
{
    int m = 0;
    for (int i = 0; i < n; i++)
        if (!is_masked(v[i]))
            tmp[m++] = v[i];
    qsort(tmp, (size_t)m, sizeof(float), cmp_desc);
    double z = 0.0;
    for (int i = 0; i < m; i++)
        z += exp((double)tmp[i] - tmp[0]);
    /* keep the most likely values until their mass reaches top_p (= drop the ascending tail <= 1 - top_p) */
    double mass = 0.0;
    float cut = tmp[0];
    for (int i = 0; i < m; i++) {
        cut = tmp[i];
        mass += exp((double)tmp[i] - tmp[0]) / z;
        if (mass >= top_p)
            break;
    }
    for (int i = 0; i < n; i++)
        if (!is_masked(v[i]) && v[i] < cut)
            v[i] = MASKED;
}

int pn_q3t_sample(float *logits, int n, const pn_q3t_sampling *s, const int *hist, int n_hist, uint64_t *rng)
{
    unsigned char *seen = calloc((size_t)n, 1);
    float *tmp = malloc(sizeof(float) * (size_t)n);
    int pick = -1;

    if (!seen || !tmp)
        goto out;
    if (s->repetition_penalty != 1.0f)
        for (int h = 0; h < n_hist; h++) {
            int id = hist[h];
            if (id < 0 || id >= n || seen[id])
                continue;
            seen[id] = 1;
            logits[id] = logits[id] > 0.0f ? logits[id] / s->repetition_penalty : logits[id] * s->repetition_penalty;
        }
    if (s->eos >= 0 && s->eos < n && n_hist < s->min_new)
        logits[s->eos] = MASKED;
    for (int i = s->suppress_lo; i < s->suppress_hi && i < n; i++)
        if (i != s->eos)
            logits[i] = MASKED;
    if (s->temperature <= 0.0f) {
        for (int i = 0; i < n; i++)
            if (!is_masked(logits[i]) && (pick < 0 || logits[i] > logits[pick]))
                pick = i;
        goto out;
    }
    for (int i = 0; i < n; i++)
        if (!is_masked(logits[i]))
            logits[i] /= s->temperature;
    if (s->top_k > 0) {
        float kth = kth_largest(logits, n, s->top_k, tmp);
        for (int i = 0; i < n; i++)
            if (logits[i] < kth)
                logits[i] = MASKED;
    }
    if (s->top_p > 0.0f && s->top_p < 1.0f)
        top_p_mask(logits, n, s->top_p, tmp);
    float mx = MASKED;
    for (int i = 0; i < n; i++)
        mx = logits[i] > mx ? logits[i] : mx;
    if (is_masked(mx))
        goto out;
    double z = 0.0;
    for (int i = 0; i < n; i++)
        z += is_masked(logits[i]) ? 0.0 : exp((double)logits[i] - mx);
    double u = (double)pn_seeded_rng_next_float(rng) * z, acc = 0.0;
    for (int i = 0; i < n; i++) {
        if (is_masked(logits[i]))
            continue;
        pick = i;
        acc += exp((double)logits[i] - mx);
        if (u < acc)
            break;
    }
out:
    free(seen);
    free(tmp);
    return pick;
}
