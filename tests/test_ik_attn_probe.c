/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_ik_attn_probe.c
 * @brief  The attention probe (inkling2_attnprobe.h). fp32 with no point rounded equals pn_ik_flash_order
 *         orders 0, 2, 3, 4, 5, 6 bit for bit (block and tree flags), and differs from order 1 (so the
 *         comparison can fail). Every arithmetic stays near the double reference, and the weights sum to 1.
 *         The card model is far from it (each point rounds), and hi / lo is at least 30x closer than bf16 at
 *         every point, and three bf16 at least 4x closer than hi / lo. The exact sink seed moves the sink weight
 *         toward the reference. The card's hi / lo form (PN_IK_PROBE_LL) equals the plain probe bit for bit when no
 *         point is hi / lo, and with the fix's points differs from it yet stays within 1.5x of the fix's own error.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/models/inkling2_attnprobe.h"
#include "../src/models/inkling2_sumorder.h"

#if !defined(__GNUC__) || defined(__clang__)   /* gcc ignores it: the Makefile builds this with -ffp-contract=off */
#pragma STDC FP_CONTRACT OFF
#endif

#define HD 64
#define N 61
#define NREL 8

static unsigned lcg = 7;
static int failures;

static float urand(float a) {
    lcg = lcg * 1664525u + 1013904223u;
    return a * (((int)(lcg >> 8) % 20001 - 10000) / 10000.0f);
}

static void check(int ok, const char *what) {
    printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    failures += !ok;
}

static double rel(const float *a, const float *b, int n) {
    double d = 0.0, s = 0.0;

    for (int i = 0; i < n; i++)
        d += (double)(a[i] - b[i]) * (double)(a[i] - b[i]), s += (double)b[i] * (double)b[i];
    return sqrt(d / s);
}

int main(void) {
    static float q[HD], r[NREL], k[N * HD], v[N * HD], bias[N * NREL], qs[HD];
    static float ref[HD], out[HD], ord[HD];
    static double w[N + 1];
    const int swa_cases[2] = {0, 40};
    double worst_fp32 = 0.0, e_card = 0.0, e_bf[4] = {0}, e_hl[4] = {0}, e_h3[4] = {0}, sink_bf = 0.0, sink_x = 0.0;
    double ll_fix = 0.0, fix_ref = 0.0, llfix_ref = 0.0;
    double e_fp32 = 0.0, e_c3[5] = {0}, e_c3s = 0.0;
    int differ1 = 0, bitexact = 1, ll_same = 1, ll_moves = 0;

    for (int trial = 0; trial < 40; trial++) {
        const int swa = swa_cases[trial & 1];
        pn_ik_probe pb;
        double wref[N + 1], sum;

        for (int i = 0; i < HD; i++)
            q[i] = urand(3.0f);
        for (int i = 0; i < NREL; i++)
            r[i] = urand(1.0f);
        for (int i = 0; i < N * HD; i++)
            k[i] = urand(1.0f), v[i] = urand(1.0f);
        for (int i = 0; i < N * NREL; i++)
            bias[i] = urand(2.0f);
        pb = (pn_ik_probe){q, r, k, v, bias, N, HD, HD, NREL, N, swa, urand(4.0f) + 2.0f, 1.0f / sqrtf((float)HD)};
        for (int i = 0; i < HD; i++)
            qs[i] = q[i] * pb.scale;
        pn_ik_probe_attend(&pb, PN_IK_PROBE_F64, 256, ref, NULL, wref);

        /* fp32, the flash orders' shapes */
        {
            const struct { int order, block; unsigned flags; } same[] = {
                {0, 256, 0}, {2, 256, PN_IK_PROBE_TREE_DOT}, {3, 256, PN_IK_PROBE_TREE_SUM},
                {4, 8, 0}, {5, 16, 0}, {6, 32, 0}};

            for (unsigned c = 0; c < sizeof same / sizeof same[0]; c++) {
                pn_ik_probe_attend(&pb, same[c].flags, same[c].block, out, NULL, w);
                pn_ik_flash_order(qs, r, k, v, bias, N, HD, HD, NREL, N, swa, pb.sink, (unsigned)same[c].order, ord);
                bitexact &= memcmp(out, ord, sizeof out) == 0;
                if (rel(out, ref, HD) > worst_fp32)
                    worst_fp32 = rel(out, ref, HD);
                sum = 0.0;
                for (int j = 0; j <= N; j++)
                    sum += w[j];
                bitexact &= fabs(sum - 1.0) < 1e-5;
            }
            pn_ik_probe_attend(&pb, 0, 256, out, NULL, NULL);
            pn_ik_flash_order(qs, r, k, v, bias, N, HD, HD, NREL, N, swa, pb.sink, 1u, ord);
            differ1 += memcmp(out, ord, sizeof out) != 0;
        }
        /* the card and each point at bf16 / hi-lo */
        pn_ik_probe_attend(&pb, PN_IK_PROBE_POINTS | PN_IK_PROBE_CARRY, 256, out, NULL, NULL);
        e_card += rel(out, ref, HD);
        for (int p = 0; p < 4; p++) {
            const unsigned bit = 1u << p;

            pn_ik_probe_attend(&pb, bit, 256, out, NULL, NULL);
            e_bf[p] += rel(out, ref, HD);
            pn_ik_probe_attend(&pb, bit | (bit << 11), 256, out, NULL, NULL);
            e_hl[p] += rel(out, ref, HD);
            pn_ik_probe_attend(&pb, bit | (bit << 15), 256, out, NULL, NULL);
            e_h3[p] += rel(out, ref, HD);
        }
        /* the card's hi / lo form */
        {
            static float a[HD], b[HD];
            const unsigned fix = PN_IK_PROBE_POINTS | PN_IK_PROBE_CARRY | PN_IK_PROBE_HILO | PN_IK_PROBE_SINKX;
            const unsigned plain[3] = {0u, PN_IK_PROBE_POINTS | PN_IK_PROBE_CARRY, PN_IK_PROBE_KV | PN_IK_PROBE_S};

            for (int c = 0; c < 3; c++) {
                pn_ik_probe_attend(&pb, plain[c], 256, a, NULL, NULL);
                pn_ik_probe_attend(&pb, plain[c] | PN_IK_PROBE_LL, 256, b, NULL, NULL);
                ll_same &= memcmp(a, b, sizeof a) == 0;
            }
            pn_ik_probe_attend(&pb, fix, 256, a, NULL, NULL);
            pn_ik_probe_attend(&pb, fix | PN_IK_PROBE_LL, 256, b, NULL, NULL);
            ll_moves += memcmp(a, b, sizeof a) != 0;
            if (rel(b, a, HD) > ll_fix)
                ll_fix = rel(b, a, HD);
            fix_ref += rel(a, ref, HD);
            llfix_ref += rel(b, ref, HD);
        }
        /* the three-piece card form: exact 16-term sums, then the FPU at 24 / 20 / 16 / 12 bits */
        {
            static const int bits[5] = {0, 24, 20, 16, 12};

            pn_ik_probe_attend(&pb, 0, 256, out, NULL, NULL);
            e_fp32 += rel(out, ref, HD);
            for (int c = 0; c < 5; c++) {
                pn_ik_probe_attend(&pb, PN_IK_PROBE_C3 | PN_IK_PROBE_FPU(bits[c]), 256, out, NULL, NULL);
                e_c3[c] += rel(out, ref, HD);
            }
            pn_ik_probe_attend(&pb, PN_IK_PROBE_C3 | PN_IK_PROBE_C3S, 256, out, NULL, NULL);
            e_c3s += rel(out, ref, HD);
        }
        pn_ik_probe_attend(&pb, PN_IK_PROBE_IN, 256, out, NULL, w);
        sink_bf += fabs(w[N] - wref[N]);
        pn_ik_probe_attend(&pb, PN_IK_PROBE_IN | PN_IK_PROBE_SINKX, 256, out, NULL, w);
        sink_x += fabs(w[N] - wref[N]);
    }
    printf("fp32 worst rel %.3g; card mean rel %.3g\n", worst_fp32, e_card / 40);
    for (int p = 0; p < 4; p++)
        printf("point %d: bf16 %.3g, hi/lo %.3g, three bf16 %.3g\n", p, e_bf[p] / 40, e_hl[p] / 40, e_h3[p] / 40);
    printf("sink weight error: bf16 seed %.3g, exact seed %.3g\n", sink_bf / 40, sink_x / 40);
    check(bitexact, "fp32 probe == flash orders 0, 2-6 bit for bit; weights sum to 1");
    check(differ1 >= 30, "order 1 differs from the probe's order 0 (the comparison can fail)");
    check(worst_fp32 < 2e-6, "fp32 within 2e-6 of the double reference");
    check(e_card / 40 > 100.0 * worst_fp32, "the card model is far from fp32 (its points round)");
    for (int p = 0; p < 4; p++)
        check(e_bf[p] > 30.0 * e_hl[p] && e_bf[p] / 40 > 10.0 * worst_fp32, "a point: hi / lo >= 30x closer than bf16");
    for (int p = 0; p < 4; p++)
        check(e_hl[p] > 4.0 * e_h3[p], "a point: three bf16 >= 4x closer than hi / lo");
    check(sink_x < 0.5 * sink_bf, "the exact sink seed halves the sink weight's error");
    printf("card hi / lo form: worst rel to the fix %.3g; fix %.3g and card form %.3g from the reference\n", ll_fix,
           fix_ref / 40, llfix_ref / 40);
    check(ll_same, "the card's form == the plain probe bit for bit with no hi / lo point");
    check(ll_moves >= 30 && llfix_ref < 1.5 * fix_ref,
          "the card's form moves the fix, and stays within 1.5x of its error (the lo x lo products cost little)");
    printf("three-piece card form vs the reference: fp32 %.3g; exact sums %.3g, B=24 %.3g, 20 %.3g, 16 %.3g, 12 %.3g\n",
           e_fp32 / 40, e_c3[0] / 40, e_c3[1] / 40, e_c3[2] / 40, e_c3[3] / 40, e_c3[4] / 40);
    check(e_c3[0] < 1.5 * e_fp32, "the three-piece form with exact sums is fp32 (within 1.5x of the fp32 probe)");
    printf("three-piece card form, spread sums: %.3g\n", e_c3s / 40);
    check(e_c3s < 1.5 * e_fp32, "the spread three-piece form is fp32 (within 1.5x of the fp32 probe)");
    check(e_c3[4] > 30.0 * e_c3[0] && e_c3[3] > 3.0 * e_c3[0], "16- and 12-bit FPU sums move it (the knob can fail)");
    printf("%s\n", failures ? "FAIL" : "PASS");
    return failures != 0;
}
