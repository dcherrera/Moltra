/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_ik_mix_card.c
 * @brief  The card stream's depth mix (foundry tt/tests/ft_tt_ikres_model.h, the CPU forward's --mix-card) against
 *         the CPU reference's pn_ik_mix (+ its RMS norm): within 2^-14 of it on every value, not equal to it (it is a
 *         different arithmetic), and a red (the norm dropped) far off. The conv model equals pn_ik_conv bit for bit.
 *         The fp32 card mix (ft_ikr_mix_x FT_IKR_X_ALL, build 18) is within 2^-19 of pn_ik_mix and at least 8x
 *         nearer it than the hi / lo mix.
 * @status New 2026-12-24.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/models/inkling2.h"
#include "tt/tests/ft_tt_ikres_model.h"

#define E 2304
#define NQ 4

static unsigned g_seed = 12345u;

static float uni(void) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return (float)((g_seed >> 8) & 0xFFFFFFu) / 16777216.0f * 2.0f - 1.0f;
}

/* max over the outputs of |a - b| / (1 + |b|) */
static double rel(const float *a, const float *b, int n) {
    double w = 0.0;

    for (int i = 0; i < n; i++)
        w = fmax(w, fabs((double)a[i] - (double)b[i]) / (1.0 + fabs((double)b[i])));
    return w;
}

int main(void) {
    static float rows[7][E], q[NQ * E], gamma[E], ref[NQ * E], card[NQ * E], red[NQ * E], c32[NQ * E];
    const float *rp[7];
    int failed = 0;

    for (int r = 0; r < 7; r++) {
        const float s = 0.2f + 3.0f * (float)r;

        for (int i = 0; i < E; i++)
            rows[r][i] = s * uni();
        rp[r] = rows[r];
    }
    for (int i = 0; i < NQ * E; i++)
        q[i] = 0.5f * uni();
    for (int i = 0; i < E; i++)
        gamma[i] = 1.0f + 0.25f * uni();
    for (int nr = 1; nr <= 7; nr += 3)
        for (int norm = 0; norm < 2; norm++) {
            double d, dr, d32;
            int same = 1;

            pn_ik_mix(rp, nr - 1, rp[nr - 1], q, NQ, E, ref);
            for (int j = 0; norm && j < NQ; j++)
                pn_ik_rmsnorm(ref + j * E, gamma, E, 1e-6f, ref + j * E);
            ft_ikr_mix(rp, nr, q, NQ, E, norm ? gamma : NULL, 1e-6f, card);
            ft_ikr_mix(rp, nr, q, NQ, E, NULL, 1e-6f, red);
            d = rel(card, ref, NQ * E);
            dr = rel(red, ref, NQ * E);
            for (int i = 0; i < NQ * E; i++)
                same &= card[i] == ref[i];
            printf("rows %d norm %d: max rel %.3g (bar 2^-14), equal %d (must be 0), red (no norm) %.3g\n", nr, norm, d,
                   same, dr);
            failed |= d > 1.0 / 16384.0 || same || (norm && dr < 1e-2);
            ft_ikr_mix_x(rp, nr, q, NQ, E, norm ? gamma : NULL, 1e-6f, FT_IKR_X_ALL, c32);
            d32 = rel(c32, ref, NQ * E);
            printf("rows %d norm %d: the fp32 card mix max rel %.3g (bar 2^-19), %.0fx nearer than hi / lo (bar 8x)\n", nr,
                   norm, d32, d32 > 0.0 ? d / d32 : INFINITY);
            failed |= d32 > 1.0 / 524288.0 || d32 * 8.0 > d;
        }
    {
        float hist[3 * E], h2[3 * E], w[E * 4], x[E], out[E], cur[E];
        int bad = 0;

        for (int i = 0; i < 3 * E; i++)
            hist[i] = h2[i] = ft_ikm_bf(uni());
        for (int i = 0; i < 4 * E; i++)
            w[i] = 0.3f * uni();
        for (int i = 0; i < E; i++)
            x[i] = ft_ikm_bf(uni()), cur[i] = 4.0f * uni();
        pn_ik_conv(x, w, hist, 4, E, NULL, 0, out);
        for (int c = 0; c < E; c++) {
            const float hk[3] = {h2[c], h2[E + c], h2[2 * E + c]};
            const float y = ft_ikr_conv(x[c], hk, w + 4 * c, 1.0f / sqrtf(5.0f), &cur[c]);

            bad += y != cur[c] + out[c];
        }
        printf("conv + residual vs pn_ik_conv + add: %d of %d differ (must be 0)\n", bad, E);
        failed |= bad != 0;
    }
    {
        int bad = 0;

        for (int i = 0; i < 100000; i++) {
            const float x = ldexpf(uni(), (int)(uni() * 40.0f));
            float h, m, l;

            ft_ikr_split3(x, &h, &m, &l);
            bad += (h + m) + l != x || ft_ikm_bf(h) != h || ft_ikm_bf(m) != m || ft_ikm_bf(l) != l;
        }
        printf("three-piece split: %d of 100000 inexact (must be 0)\n", bad);
        failed |= bad != 0;
    }
    printf("%s\n", failed ? "FAILED" : "PASSED");
    return failed;
}
