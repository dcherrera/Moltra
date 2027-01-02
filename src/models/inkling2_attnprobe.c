/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_attnprobe.c
 * @brief  One attention head under a chosen arithmetic (inkling2_attnprobe.h).
 * @status New 2026-12-22; the card's hi / lo form (PN_IK_PROBE_LL) 2026-12-23; the three-piece form (PN_IK_PROBE_C3)
 *         2026-12-24.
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
#pragma GCC optimize("fp-contract=off")   /* gcc ignores the STDC pragma; -ffast-math would fuse */
#else
#pragma STDC FP_CONTRACT OFF
#endif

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

/* x at point `bit` as the card's pair: hi / lo with the point's HL bit, hi = bf16 and lo 0 at bf16, x and 0 when the
 * point is not rounded. */
static void split(unsigned flags, unsigned bit, float x, float *h, float *l) {
    if (!(flags & bit)) {
        *h = x, *l = 0.0f;
        return;
    }
    *h = bf16_rne(x);
    *l = (flags & ((bit << 11) | (bit << 15))) ? bf16_rne(x - *h) : 0.0f;
}

/* sum ah.bh + ah.bl + al.bh, each 32-wide chunk's three passes in turn (the card's matmul accumulation) */
static float dot_ll(const float *ah, const float *al, const float *bh, const float *bl, int n) {
    float acc = 0.0f;

    for (int c0 = 0; c0 < n; c0 += 32) {
        const int c1 = c0 + 32 < n ? c0 + 32 : n;

        for (int i = c0; i < c1; i++)
            acc += ah[i] * bh[i];
        for (int i = c0; i < c1; i++)
            acc += ah[i] * bl[i];
        for (int i = c0; i < c1; i++)
            acc += al[i] * bh[i];
    }
    return acc;
}

/* PN_IK_PROBE_LL: the card's hi / lo form (inkling2_attnprobe.h). */
static void attend_ll(const pn_ik_probe *pb, unsigned f, int block, float *out, double *s, double *w) {
    const int n = pb->n, hd = pb->hd, nr = pb->n_rel;
    float *qh = calloc((size_t)hd, sizeof(float)), *ql = calloc((size_t)hd, sizeof(float));
    float *kh = calloc((size_t)hd, sizeof(float)), *kl = calloc((size_t)hd, sizeof(float));
    float *rh = calloc((size_t)nr + 1, sizeof(float)), *rl = calloc((size_t)nr + 1, sizeof(float));
    float *bh = calloc((size_t)nr + 1, sizeof(float)), *bl = calloc((size_t)nr + 1, sizeof(float));
    float *oh = calloc((size_t)hd, sizeof(float)), *ph = calloc((size_t)block, sizeof(float));
    float *pl = calloc((size_t)block, sizeof(float)), *vh = calloc((size_t)block, sizeof(float));
    float *vl = calloc((size_t)block, sizeof(float));
    double *wacc = calloc((size_t)n + 1, sizeof(double));
    unsigned char *keep = calloc((size_t)block, 1);
    float mx, sh, l, ws;

    if (!qh || !ql || !kh || !kl || !rh || !rl || !bh || !bl || !oh || !ph || !pl || !vh || !vl || !wacc || !keep)
        abort();
    if ((f & PN_IK_PROBE_IN) && !(f & (PN_IK_PROBE_HL_IN | PN_IK_PROBE_H3_IN))) {
        const float sc16 = bf16_rne(pb->scale);

        for (int i = 0; i < hd; i++)
            qh[i] = bf16_rne(bf16_rne(pb->q[i]) * sc16);
    } else {
        for (int i = 0; i < hd; i++)
            split(f, PN_IK_PROBE_IN, pb->q[i] * pb->scale, &qh[i], &ql[i]);
    }
    for (int t = 0; t < nr; t++)
        split(f, PN_IK_PROBE_IN, pb->r[t], &rh[t], &rl[t]);
    split(f, PN_IK_PROBE_IN, pb->sink, &mx, &sh);
    l = (f & PN_IK_PROBE_SINKX) ? expf(pb->sink - mx) : 1.0f;
    ws = l;
    for (int b0 = 0; b0 < n; b0 += block) {
        const int nb = n - b0 < block ? n - b0 : block;
        float mn = mx, lsum = 0.0f, c;

        for (int t = 0; t < nb; t++) {
            const int j = b0 + t, dist = (n - 1) - j;
            float acc, lo;

            keep[t] = (unsigned char)live(pb, j);
            ph[t] = pl[t] = 0.0f;
            if (!keep[t])
                continue;
            for (int i = 0; i < hd; i++)
                split(f, PN_IK_PROBE_KV, pb->k[(size_t)j * (size_t)pb->kd + (size_t)i], &kh[i], &kl[i]);
            acc = dot_ll(qh, ql, kh, kl, hd);
            if (pb->bias && dist < pb->rel_rows) {
                for (int t2 = 0; t2 < nr; t2++)
                    split(f, PN_IK_PROBE_IN, pb->bias[(size_t)dist * (size_t)nr + (size_t)t2], &bh[t2], &bl[t2]);
                acc += dot_ll(rh, rl, bh, bl, nr);
            }
            split(f, PN_IK_PROBE_S, acc, &ph[t], &lo);
            pl[t] = lo;
            if (s)
                s[j] = (double)ph[t] + (double)lo;
            mn = fmaxf(mn, ph[t]);
        }
        for (int t = 0; t < nb; t++) {
            if (!keep[t]) {
                if (s)
                    s[b0 + t] = 0.0;
                continue;
            }
            split(f, PN_IK_PROBE_P, expf((ph[t] - mn) + pl[t]), &ph[t], &pl[t]);
        }
        for (int t0 = 0; t0 < nb; t0 += 32) {
            const int t1 = t0 + 32 < nb ? t0 + 32 : nb;

            for (int t = t0; t < t1; t++)
                lsum += ph[t];
            for (int t = t0; t < t1; t++)
                lsum += pl[t];
        }
        c = expf(mx - mn);
        l = l * c + lsum;
        if (f & PN_IK_PROBE_CARRY)
            l = hilo(l);
        for (int i = 0; i < hd; i++) {
            float pv = 0.0f;

            for (int t = 0; t < nb; t++)
                split(f, PN_IK_PROBE_KV, pb->v[(size_t)(b0 + t) * (size_t)pb->kd + (size_t)i], &vh[t], &vl[t]);
            for (int t0 = 0; t0 < nb; t0 += 32) {
                const int t1 = t0 + 32 < nb ? t0 + 32 : nb;

                for (int t = t0; t < t1; t++)
                    pv += ph[t] * vh[t];
                for (int t = t0; t < t1; t++)
                    pv += ph[t] * vl[t];
                for (int t = t0; t < t1; t++)
                    pv += pl[t] * vh[t];
            }
            oh[i] = oh[i] * c + pv;
            if (f & PN_IK_PROBE_CARRY)
                oh[i] = hilo(oh[i]);
        }
        for (int j = 0; j < b0; j++)
            wacc[j] *= (double)c;
        for (int t = 0; t < nb; t++)
            wacc[b0 + t] = (double)ph[t] + (double)pl[t];
        ws *= c;
        mx = mn;
    }
    {
        const float inv = 1.0f / l;

        for (int i = 0; i < hd; i++)
            out[i] = oh[i] * inv;
    }
    if (w) {
        for (int j = 0; j < n; j++)
            w[j] = wacc[j] / (double)l;
        w[n] = (double)ws / (double)l;
    }
    free(qh), free(ql), free(kh), free(kl), free(rh), free(rl), free(bh), free(bl), free(oh), free(ph), free(pl);
    free(vh), free(vl), free(wacc), free(keep);
}

/* x as three bf16 (exact for a normal fp32 x): p[0] h, p[1] m, p[2] l */
static void split3(float x, float *p) {
    p[0] = bf16_rne(x);
    p[1] = bf16_rne(x - p[0]);
    p[2] = bf16_rne((x - p[0]) - p[1]);
}

/* One MVMUL 16-term sum of exact products `pr` (n <= 16): exact, or each product on the grid `bits` below the largest
 * (truncated toward zero, or nearest-even with `rne`); the sum then rounded once to fp32. */
static float blk16(const double *pr, int n, int bits, int rne) {
    double mx = 0.0, acc = 0.0;
    int e;

    for (int i = 0; i < n; i++)
        mx = fmax(mx, fabs(pr[i]));
    if (bits <= 0 || mx == 0.0) {
        for (int i = 0; i < n; i++)
            acc += pr[i];
        return (float)acc;
    }
    (void)frexp(mx, &e); /* mx in [2^(e-1), 2^e) */
    {
        const double g = ldexp(1.0, e - bits);

        for (int i = 0; i < n; i++)
            acc += (rne ? nearbyint(pr[i] / g) : trunc(pr[i] / g)) * g;
    }
    return (float)acc;
}

/* The six products of split values a . b (three pieces a term, a[3 i + p]) over n terms onto acc in the card's order:
 * each 32-wide chunk takes the six piece pairs in turn, each pair's two 16-term sums in turn. */
static float dot_c3(const float *a, const float *b, int n, int bits, int rne, float acc) {
    static const int pa[6] = {0, 0, 1, 0, 1, 2}, pbi[6] = {0, 1, 0, 2, 1, 0};
    double pr[16];

    for (int c0 = 0; c0 < n; c0 += 32)
        for (int t = 0; t < 6; t++)
            for (int k0 = c0; k0 < c0 + 32 && k0 < n; k0 += 16) {
                const int k1 = k0 + 16 < n ? k0 + 16 : n;

                for (int i = k0; i < k1; i++)
                    pr[i - k0] = (double)a[3 * i + pa[t]] * (double)b[3 * i + pbi[t]];
                acc += blk16(pr, k1 - k0, bits, rne);
            }
    return acc;
}

/* PN_IK_PROBE_C3: the three-piece card form (inkling2_attnprobe.h). */
static void attend_c3(const pn_ik_probe *pb, unsigned f, int block, float *out, double *s, double *w) {
    const int n = pb->n, hd = pb->hd, nr = pb->n_rel, bits = (int)((f >> PN_IK_PROBE_FPU_SHIFT) & 31u);
    const int rne = (f & PN_IK_PROBE_FPU_RNE) != 0;
    float *q3 = calloc((size_t)hd * 3, sizeof(float)), *k3 = calloc((size_t)hd * 3, sizeof(float));
    float *r3 = calloc((size_t)nr * 3 + 3, sizeof(float)), *b3 = calloc((size_t)nr * 3 + 3, sizeof(float));
    float *o = calloc((size_t)hd, sizeof(float)), *p3 = calloc((size_t)block * 3, sizeof(float));
    float *v3 = calloc((size_t)block * 3, sizeof(float)), *one3 = calloc((size_t)block * 3, sizeof(float));
    float *sc = calloc((size_t)block, sizeof(float));
    double *wacc = calloc((size_t)n + 1, sizeof(double));
    unsigned char *keep = calloc((size_t)block, 1);
    float sk[3], mx, l, ws;

    if (!q3 || !k3 || !r3 || !b3 || !o || !p3 || !v3 || !one3 || !sc || !wacc || !keep)
        abort();
    for (int i = 0; i < hd; i++)
        split3(pb->q[i] * pb->scale, q3 + 3 * i);
    for (int t = 0; t < nr; t++)
        split3(pb->r[t], r3 + 3 * t);
    for (int t = 0; t < block; t++)
        one3[3 * t] = 1.0f;
    split3(pb->sink, sk);
    mx = sk[0];
    l = expf(pb->sink - sk[0]);
    ws = l;
    for (int b0 = 0; b0 < n; b0 += block) {
        const int nb = n - b0 < block ? n - b0 : block;
        float mn = mx, lsum, c;

        for (int t = 0; t < nb; t++) {
            const int j = b0 + t, dist = (n - 1) - j;
            float acc;

            keep[t] = (unsigned char)live(pb, j);
            p3[3 * t] = p3[3 * t + 1] = p3[3 * t + 2] = 0.0f;
            sc[t] = 0.0f;
            if (!keep[t])
                continue;
            for (int i = 0; i < hd; i++)
                split3(pb->k[(size_t)j * (size_t)pb->kd + (size_t)i], k3 + 3 * i);
            acc = dot_c3(q3, k3, hd, bits, rne, 0.0f);
            if (pb->bias && dist < pb->rel_rows) {
                for (int t2 = 0; t2 < nr; t2++)
                    split3(pb->bias[(size_t)dist * (size_t)nr + (size_t)t2], b3 + 3 * t2);
                acc = dot_c3(r3, b3, nr, bits, rne, acc);
            }
            sc[t] = acc;
            if (s)
                s[j] = acc;
            mn = fmaxf(mn, bf16_rne(acc));
        }
        for (int t = 0; t < nb; t++) {
            float sp[3];

            if (!keep[t]) {
                if (s)
                    s[b0 + t] = 0.0;
                continue;
            }
            split3(sc[t], sp);
            split3(expf(((sp[0] - mn) + sp[1]) + sp[2]), p3 + 3 * t);
        }
        lsum = dot_c3(p3, one3, nb, bits, rne, 0.0f);
        c = expf(mx - mn);
        l = l * c + lsum;
        for (int i = 0; i < hd; i++) {
            for (int t = 0; t < nb; t++)
                split3(pb->v[(size_t)(b0 + t) * (size_t)pb->kd + (size_t)i], v3 + 3 * t);
            o[i] = o[i] * c + dot_c3(p3, v3, nb, bits, rne, 0.0f);
        }
        for (int j = 0; j < b0; j++)
            wacc[j] *= (double)c;
        for (int t = 0; t < nb; t++)
            wacc[b0 + t] = (double)p3[3 * t] + (double)p3[3 * t + 1] + (double)p3[3 * t + 2];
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
    free(q3), free(k3), free(r3), free(b3), free(o), free(p3), free(v3), free(one3), free(sc), free(wacc), free(keep);
}

/* the SFPU's 16-row reduce of the residues (resident_ikattn_compute.c's order): each lane row's four register groups
 * in turn, then the lane rows ((0 + 1) + 2) + 3 */
static float reduce16(const float *res) {
    float lr[4];

    for (int r = 0; r < 4; r++) {
        lr[r] = res[r];
        for (int g = 1; g < 4; g++)
            lr[r] += res[4 * g + r];
    }
    return ((lr[0] + lr[1]) + lr[2]) + lr[3];
}

/* The six products of split values a . b over n terms, term i onto residue i % 16 in fp32 (one product a 16-term sum,
 * exact; Dst += it), in the card's order: each 32-wide chunk, the six piece pairs, the two 16-term halves. */
static void dot_c3s(const float *a, const float *b, int n, float *res) {
    static const int pa[6] = {0, 0, 1, 0, 1, 2}, pbi[6] = {0, 1, 0, 2, 1, 0};

    for (int c0 = 0; c0 < n; c0 += 32)
        for (int t = 0; t < 6; t++)
            for (int i = c0; i < c0 + 32 && i < n; i++)
                res[i % 16] += a[3 * i + pa[t]] * b[3 * i + pbi[t]];
}

/* PN_IK_PROBE_C3 | PN_IK_PROBE_C3S: the three-piece card form with spread sums (inkling2_attnprobe.h). */
static void attend_c3s(const pn_ik_probe *pb, int block, float *out, double *s, double *w) {
    const int n = pb->n, hd = pb->hd, nr = pb->n_rel;
    float *q3 = calloc((size_t)hd * 3, sizeof(float)), *k3 = calloc((size_t)hd * 3, sizeof(float));
    float *r3 = calloc((size_t)nr * 3 + 3, sizeof(float)), *b3 = calloc((size_t)nr * 3 + 3, sizeof(float));
    float *ores = calloc((size_t)hd * 16, sizeof(float)), *p3 = calloc((size_t)block * 3, sizeof(float));
    float *v3 = calloc((size_t)block * 3, sizeof(float)), *one3 = calloc((size_t)block * 3, sizeof(float));
    float *sc = calloc((size_t)block, sizeof(float));
    double *wacc = calloc((size_t)n + 1, sizeof(double));
    unsigned char *keep = calloc((size_t)block, 1);
    float sk[3], lres[16] = {0}, mx, ws;

    if (!q3 || !k3 || !r3 || !b3 || !ores || !p3 || !v3 || !one3 || !sc || !wacc || !keep)
        abort();
    for (int i = 0; i < hd; i++)
        split3(pb->q[i] * pb->scale, q3 + 3 * i);
    for (int t = 0; t < nr; t++)
        split3(pb->r[t], r3 + 3 * t);
    for (int t = 0; t < block; t++)
        one3[3 * t] = 1.0f;
    split3(pb->sink, sk);
    mx = sk[0];
    lres[0] = expf(pb->sink - sk[0]); /* the seed: residue 0 of the sum */
    ws = lres[0];
    for (int b0 = 0; b0 < n; b0 += block) {
        const int nb = n - b0 < block ? n - b0 : block;
        float mn = mx, c, part[16];

        for (int t = 0; t < nb; t++) {
            const int j = b0 + t, dist = (n - 1) - j;
            float res[16] = {0};

            keep[t] = (unsigned char)live(pb, j);
            p3[3 * t] = p3[3 * t + 1] = p3[3 * t + 2] = 0.0f;
            sc[t] = 0.0f;
            if (!keep[t])
                continue;
            for (int i = 0; i < hd; i++)
                split3(pb->k[(size_t)j * (size_t)pb->kd + (size_t)i], k3 + 3 * i);
            dot_c3s(q3, k3, hd, res);
            if (pb->bias && dist < pb->rel_rows) {
                for (int t2 = 0; t2 < nr; t2++)
                    split3(pb->bias[(size_t)dist * (size_t)nr + (size_t)t2], b3 + 3 * t2);
                dot_c3s(r3, b3, nr, res);
            }
            sc[t] = reduce16(res);
            if (s)
                s[j] = sc[t];
            mn = fmaxf(mn, bf16_rne(sc[t]));
        }
        for (int t = 0; t < nb; t++) {
            float sp[3];

            if (!keep[t]) {
                if (s)
                    s[b0 + t] = 0.0;
                continue;
            }
            split3(sc[t], sp);
            split3(expf(((sp[0] - mn) + sp[1]) + sp[2]), p3 + 3 * t);
        }
        c = expf(mx - mn);
        memset(part, 0, sizeof part);
        dot_c3s(p3, one3, nb, part);
        for (int k = 0; k < 16; k++)
            lres[k] = lres[k] * c + part[k];
        for (int i = 0; i < hd; i++) {
            for (int t = 0; t < nb; t++)
                split3(pb->v[(size_t)(b0 + t) * (size_t)pb->kd + (size_t)i], v3 + 3 * t);
            memset(part, 0, sizeof part);
            dot_c3s(p3, v3, nb, part);
            for (int k = 0; k < 16; k++)
                ores[16 * i + k] = ores[16 * i + k] * c + part[k];
        }
        for (int j = 0; j < b0; j++)
            wacc[j] *= (double)c;
        for (int t = 0; t < nb; t++)
            wacc[b0 + t] = (double)p3[3 * t] + (double)p3[3 * t + 1] + (double)p3[3 * t + 2];
        ws *= c;
        mx = mn;
    }
    {
        const float l = reduce16(lres), inv = 1.0f / l;

        for (int i = 0; i < hd; i++)
            out[i] = reduce16(ores + 16 * i) * inv;
        if (w) {
            for (int j = 0; j < n; j++)
                w[j] = wacc[j] / (double)l;
            w[n] = (double)ws / (double)l;
        }
    }
    free(q3), free(k3), free(r3), free(b3), free(ores), free(p3), free(v3), free(one3), free(sc), free(wacc), free(keep);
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
    if (f & PN_IK_PROBE_LL) {
        attend_ll(pb, f, block, out, s, w);
        return;
    }
    if ((f & PN_IK_PROBE_C3) && (f & PN_IK_PROBE_C3S)) {
        attend_c3s(pb, block, out, s, w);
        return;
    }
    if (f & PN_IK_PROBE_C3) {
        attend_c3(pb, f, block, out, s, w);
        return;
    }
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
