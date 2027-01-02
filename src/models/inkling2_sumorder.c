/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_sumorder.c
 * @brief  fp32 flash-form attention under one registered summation order (inkling2_sumorder.h).
 * Compiled without fast-math reassociation: an order is an association, and a contraction would
 * silently pick another one.
 * @status New 2026-12-19 (the fp32 summation-order null ensemble).
 * @issues None
 * @todo None
 */
#include "inkling2_sumorder.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-fast-math")
#pragma GCC optimize("no-tree-vectorize")
#pragma GCC optimize("fp-contract=off")   /* gcc ignores the STDC pragma; -ffast-math would fuse */
#else
#pragma STDC FP_CONTRACT OFF
#endif

static float tree_sum(float *v, int n) {
    while (n > 1) {
        int m = 0;

        for (int i = 0; i + 1 < n; i += 2)
            v[m++] = v[i] + v[i + 1];
        if (n & 1)
            v[m++] = v[n - 1];
        n = m;
    }
    return n ? v[0] : 0.0f;
}

static int order_block(unsigned order) {
    switch (order) {
    case 4: return 8;
    case 5: return 16;
    case 6: return 32;
    default: return 256;
    }
}

/* The dot of q with key row j, sequential or (order 2) a tree of the products. `prod` holds hd floats. */
static float dot_q(const float *q, const float *krow, int hd, int tree, float *prod) {
    if (!tree) {
        float acc = 0.0f;

        for (int i = 0; i < hd; i++)
            acc += q[i] * krow[i];
        return acc;
    }
    for (int i = 0; i < hd; i++)
        prod[i] = q[i] * krow[i];
    return tree_sum(prod, hd);
}

static float dot_bias(const float *r, const float *brow, int n_rel, int tree, float *prod) {
    if (!tree) {
        float acc = 0.0f;

        for (int i = 0; i < n_rel; i++)
            acc += r[i] * brow[i];
        return acc;
    }
    for (int i = 0; i < n_rel; i++)
        prod[i] = r[i] * brow[i];
    return tree_sum(prod, n_rel);
}

static int masked(int swa, int dist) {
    return swa > 0 && dist >= swa;
}

/* One online step at position j: rescale the running state onto max(mx, score) and add the position. */
static void online_add(float *o, float *mx, float *l, const float *vrow, int hd, float score) {
    float mn = fmaxf(*mx, score);
    float c = expf(*mx - mn);
    float p = expf(score - mn);

    *l = *l * c + p;
    for (int i = 0; i < hd; i++)
        o[i] = o[i] * c + p * vrow[i];
    *mx = mn;
}

void pn_ik_flash_order(const float *q, const float *r, const float *k, const float *v, const float *bias, int n,
                       int hd, int kd, int n_rel, int rel_rows, int swa, float sink, unsigned order, float *out) {
    const int tree_dot = order == 2u;
    const int tree_pv = order == 3u;
    const int scratch_n = hd > 256 ? hd : 256;
    float *o = calloc((size_t)hd, sizeof(float));
    float *prod = calloc((size_t)scratch_n, sizeof(float));
    float *s = calloc(256, sizeof(float));
    unsigned char *keep = calloc(256, 1);
    float mx = sink, l = 1.0f;

    if (!o || !prod || !s || !keep || n <= 0 || hd <= 0) {
        free(o), free(prod), free(s), free(keep);
        abort();
    }
    if (order >= PN_IK_SUM_ORDERS)
        order = 0;
    if (order == 1u || order == 7u) { /* online: the encounter order is the association */
        const int passes = order == 7u ? 2 : 1;

        for (int pass = 0; pass < passes; pass++) {
            const int forward = order == 7u;
            const int begin = forward ? pass : n - 1;
            const int step = forward ? 2 : -1;

            for (int j = begin; forward ? j < n : j >= 0; j += step) {
                int dist = (n - 1) - j;
                float score;

                if (masked(swa, dist))
                    continue;
                score = dot_q(q, k + (size_t)j * (size_t)kd, hd, 0, prod);
                if (bias && r && dist < rel_rows)
                    score += dot_bias(r, bias + (size_t)dist * (size_t)n_rel, n_rel, 0, prod);
                online_add(o, &mx, &l, v + (size_t)j * (size_t)kd, hd, score);
            }
        }
    } else {
        const int B = order_block(order);

        for (int b0 = 0; b0 < n; b0 += B) {
            const int nb = n - b0 < B ? n - b0 : B;
            float mn = mx, lsum = 0.0f, c;

            memset(keep, 0, (size_t)nb);
            for (int t = 0; t < nb; t++) {
                const int j = b0 + t, dist = (n - 1) - j;
                float acc;

                keep[t] = !masked(swa, dist);
                if (!keep[t])
                    continue;
                acc = dot_q(q, k + (size_t)j * (size_t)kd, hd, tree_dot, prod);
                if (bias && r && dist < rel_rows)
                    acc += dot_bias(r, bias + (size_t)dist * (size_t)n_rel, n_rel, tree_dot, prod);
                s[t] = acc;
                mn = fmaxf(mn, s[t]);
            }
            for (int t = 0; t < nb; t++) {
                s[t] = keep[t] ? expf(s[t] - mn) : 0.0f;
                if (!tree_pv)
                    lsum += s[t];
            }
            if (tree_pv) {
                memcpy(prod, s, (size_t)nb * sizeof(float));
                lsum = tree_sum(prod, nb);
            }
            c = expf(mx - mn);
            l = l * c + lsum;
            for (int i = 0; i < hd; i++) {
                float pv = 0.0f;

                if (tree_pv) {
                    for (int t = 0; t < nb; t++)
                        prod[t] = s[t] * v[(size_t)(b0 + t) * (size_t)kd + (size_t)i];
                    pv = tree_sum(prod, nb);
                } else {
                    for (int t = 0; t < nb; t++)
                        pv += s[t] * v[(size_t)(b0 + t) * (size_t)kd + (size_t)i];
                }
                o[i] = o[i] * c + pv;
            }
            mx = mn;
        }
    }
    l = 1.0f / l;
    for (int i = 0; i < hd; i++)
        out[i] = o[i] * l;
    free(o), free(prod), free(s), free(keep);
}
