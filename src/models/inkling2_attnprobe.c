/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_attnprobe.c
 * @brief  One attention head under a chosen arithmetic (inkling2_attnprobe.h).
 * @status New 2026-12-22 (Inkling p150 build 12).
 * @issues None
 * @todo None
 * Compiled without fast-math reassociation or contraction: the association is part of the arithmetic.
 */
#include "inkling2_attnprobe.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-fast-math")
#pragma GCC optimize("no-tree-vectorize")
#endif
#pragma STDC FP_CONTRACT OFF

static float bf16_rne(float x) {
    uint32_t u;

    memcpy(&u, &x, sizeof u);
    if ((u & 0x7f800000u) == 0x7f800000u)
        return x;
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    memcpy(&x, &u, sizeof x);
    return x;
}

/* hi + lo, each bf16: the card's fp32 carry (ft_tensix_sfpu_ikattn.h), about 2^-17 relative. */
static float hilo(float x) {
    const float h = bf16_rne(x);

    return h + bf16_rne(x - h);
}

/* three bf16: hi + mid + lo, 24 bits of mantissa (fp32 but for its rounding) */
static float hilo3(float x) {
    const float h = bf16_rne(x), m = bf16_rne(x - h);

    return h + m + bf16_rne(x - h - m);
}

static float rnd(unsigned flags, unsigned bit, float x) {
    if (!(flags & bit))
        return x;
    if (flags & (bit << 15))
        return hilo3(x);
    return (flags & (bit << 11)) ? hilo(x) : bf16_rne(x);
}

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

static float sum_prod(const float *a, const float *b, int n, int tree, float *tmp) {
    float acc = 0.0f;

    if (tree) {
        for (int i = 0; i < n; i++)
            tmp[i] = a[i] * b[i];
        return tree_sum(tmp, n);
    }
    for (int i = 0; i < n; i++)
        acc += a[i] * b[i];
    return acc;
}

static int live(const pn_ik_probe *pb, int j) {
    return !(pb->swa > 0 && (pb->n - 1) - j >= pb->swa);
}

static void attend_f64(const pn_ik_probe *pb, float *out, double *s, double *w) {
    const int n = pb->n, hd = pb->hd;
    double *p = calloc((size_t)n + 1, sizeof(double)), mx = pb->sink, l = 0.0;

    if (!p)
        abort();
    for (int j = 0; j < n; j++) {
        const int dist = (n - 1) - j;
        double dot = 0.0, b = 0.0;

        if (!live(pb, j)) {
            if (s)
                s[j] = 0.0;
            continue;
        }
        for (int i = 0; i < hd; i++)
            dot += (double)pb->q[i] * (double)pb->k[(size_t)j * (size_t)pb->kd + (size_t)i];
        if (pb->bias && dist < pb->rel_rows)
            for (int t = 0; t < pb->n_rel; t++)
                b += (double)pb->r[t] * (double)pb->bias[(size_t)dist * (size_t)pb->n_rel + (size_t)t];
        p[j] = dot * (1.0 / sqrt((double)hd)) + b;
        if (s)
            s[j] = p[j];
        if (p[j] > mx)
            mx = p[j];
    }
    for (int j = 0; j < n; j++) {
        p[j] = live(pb, j) ? exp(p[j] - mx) : 0.0;
        l += p[j];
    }
    p[n] = exp((double)pb->sink - mx);
    l += p[n];
    for (int i = 0; i < hd; i++) {
        double acc = 0.0;

        for (int j = 0; j < n; j++)
            acc += p[j] * (double)pb->v[(size_t)j * (size_t)pb->kd + (size_t)i];
        out[i] = (float)(acc / l);
    }
    if (w)
        for (int j = 0; j <= n; j++)
            w[j] = p[j] / l;
    free(p);
}

void pn_ik_probe_attend(const pn_ik_probe *pb, unsigned f, int block, float *out, double *s, double *w) {
    const int n = pb->n, hd = pb->hd, nr = pb->n_rel;
    const int tdot = (f & PN_IK_PROBE_TREE_DOT) != 0, tsum = (f & PN_IK_PROBE_TREE_SUM) != 0;
    const int scratch = (hd > 256 ? hd : 256) + nr + n;
    float *qs, *rr, *kr, *o, *sc, *tmp, *col;
    double *wacc;
    unsigned char *keep;
    float mx, l, ws;

    if (f & PN_IK_PROBE_F64) {
        attend_f64(pb, out, s, w);
        return;
    }
    if (block <= 0)
        block = 256;
    qs = calloc((size_t)hd, sizeof(float)), rr = calloc((size_t)nr + 1, sizeof(float));
    kr = calloc((size_t)hd, sizeof(float)), o = calloc((size_t)hd, sizeof(float));
    sc = calloc((size_t)block, sizeof(float)), tmp = calloc((size_t)scratch, sizeof(float));
    col = calloc((size_t)block, sizeof(float)), wacc = calloc((size_t)n + 1, sizeof(double));
    keep = calloc((size_t)block, 1);
    if (!qs || !rr || !kr || !o || !sc || !tmp || !col || !wacc || !keep)
        abort();
    /* The query and its scale: the card multiplies bf16 Q by a bf16 scale and packs Qs; at hi / lo or three
     * bf16 the scale is folded in fp32 first (the reader's softfloat), then split. */
    if ((f & PN_IK_PROBE_IN) && !(f & (PN_IK_PROBE_HL_IN | PN_IK_PROBE_H3_IN))) {
        const float sc16 = bf16_rne(pb->scale);

        for (int i = 0; i < hd; i++)
            qs[i] = bf16_rne(bf16_rne(pb->q[i]) * sc16);
    } else {
        for (int i = 0; i < hd; i++)
            qs[i] = rnd(f, PN_IK_PROBE_IN, pb->q[i] * pb->scale);
    }
    for (int t = 0; t < nr; t++)
        rr[t] = rnd(f, PN_IK_PROBE_IN, pb->r[t]);
    mx = rnd(f, PN_IK_PROBE_IN, pb->sink);
    l = (f & PN_IK_PROBE_SINKX) ? expf(pb->sink - mx) : 1.0f;
    ws = l;
    for (int i = 0; i < hd; i++)
        o[i] = 0.0f;
    for (int b0 = 0; b0 < n; b0 += block) {
        const int nb = n - b0 < block ? n - b0 : block;
        float mn = mx, lsum, c;

        for (int t = 0; t < nb; t++) {
            const int j = b0 + t, dist = (n - 1) - j;
            float acc;

            keep[t] = (unsigned char)live(pb, j);
            sc[t] = 0.0f;
            if (!keep[t])
                continue;
            for (int i = 0; i < hd; i++)
                kr[i] = rnd(f, PN_IK_PROBE_KV, pb->k[(size_t)j * (size_t)pb->kd + (size_t)i]);
            acc = sum_prod(qs, kr, hd, tdot, tmp);
            if (pb->bias && dist < pb->rel_rows) {
                float *bt = tmp + hd;

                for (int t2 = 0; t2 < nr; t2++)
                    bt[t2] = rnd(f, PN_IK_PROBE_IN, pb->bias[(size_t)dist * (size_t)nr + (size_t)t2]);
                if (f & PN_IK_PROBE_BIAS_SEQ)
                    for (int t2 = 0; t2 < nr; t2++)
                        acc += rr[t2] * bt[t2];
                else
                    acc += sum_prod(rr, bt, nr, tdot, tmp + hd + nr);
            }
            sc[t] = rnd(f, PN_IK_PROBE_S, acc);
            if (s)
                s[j] = sc[t];
            mn = fmaxf(mn, sc[t]);
        }
        for (int t = 0; t < nb; t++)
            if (!keep[t] && s)
                s[b0 + t] = 0.0;
        for (int t = 0; t < nb; t++)
            sc[t] = keep[t] ? rnd(f, PN_IK_PROBE_P, expf(sc[t] - mn)) : 0.0f;
        if (tsum) {
            memcpy(tmp, sc, (size_t)nb * sizeof(float));
            lsum = tree_sum(tmp, nb);
        } else {
            lsum = 0.0f;
            for (int t = 0; t < nb; t++)
                lsum += sc[t];
        }
        c = expf(mx - mn);
        l = l * c + lsum;
        if (f & PN_IK_PROBE_CARRY)
            l = hilo(l);
        for (int i = 0; i < hd; i++) {
            float pv;

            for (int t = 0; t < nb; t++)
                col[t] = rnd(f, PN_IK_PROBE_KV, pb->v[(size_t)(b0 + t) * (size_t)pb->kd + (size_t)i]);
            pv = sum_prod(sc, col, nb, tsum, tmp);
            o[i] = o[i] * c + pv;
            if (f & PN_IK_PROBE_CARRY)
                o[i] = hilo(o[i]);
        }
        for (int j = 0; j < b0; j++)
            wacc[j] *= (double)c;
        for (int t = 0; t < nb; t++)
            wacc[b0 + t] = (double)sc[t];
        ws *= c;
        mx = mn;
    }
    {
        const float inv = 1.0f / l;

        for (int i = 0; i < hd; i++)
            out[i] = o[i] * inv;
    }
    if (w) {
        for (int j = 0; j < n; j++)
            w[j] = wacc[j] / (double)l;
        w[n] = (double)ws / (double)l;
    }
    free(qs), free(rr), free(kr), free(o), free(sc), free(tmp), free(col), free(wacc), free(keep);
}
