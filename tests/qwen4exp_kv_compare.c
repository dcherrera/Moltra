/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 KV formats on the real model: one K80 run against another on the same teacher-forced
 * ids (qwen4exp_g3 ref with G3_LOGPROBS; rows: gen, id1, logprob1, id2, logprob2, logprob at the
 * reference id), typically f16 or Q8_0 KV against fp32 KV.
 *
 *   qwen4exp_kv_compare <ref k80 tsv> <other k80 tsv> [label [prompt_len first_body_pos]]
 *
 * Prints one line: positions, argmax differences split into near-tie flips (the reference's
 * top-2 log-prob gap < TIE_GAP) and other flips, |logprob at the reference id| max / mean and
 * the count over LP_TOL (the G3 1e-4 rule), and the worst position; then the same numbers as
 * "KVSTAT lp_max=.. lp_mean=.. flips=.. near_tie=.. over_tol=.." for scripts. Exit 0 when the ids are
 * identical at every position and every delta is within LP_TOL (the G3 rule applied to the
 * format), 1 otherwise (reported, the formats are David's call), 2 on bad input.
 * With prompt_len and first_body_pos (Q4: sink + win, the first query position that reads the
 * 4-bit body) also "KVSPLIT": the same numbers for the rows whose query position (prompt_len - 1
 * + gen) is below first_body_pos (fp16 shadow only) and for the rest.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXG 4096
#define TIE_GAP 1e-3
#define LP_TOL 1e-4

typedef struct {
    int have[MAXG], id1[MAXG], id2[MAXG];
    double lp1[MAXG], lp2[MAXG], lpref[MAXG];
} table;

static int read_table(const char *path, table *t) {
    FILE *f = fopen(path, "r");
    if (!f) {
        perror(path);
        return -1;
    }
    char line[512];
    int rows = 0;
    while (fgets(line, sizeof(line), f)) {
        int g, i1, i2;
        double l1, l2, lr;
        if (sscanf(line, "%d %d %lf %d %lf %lf", &g, &i1, &l1, &i2, &l2, &lr) == 6 && g >= 0 &&
            g < MAXG) {
            t->have[g] = 1;
            t->id1[g] = i1;
            t->id2[g] = i2;
            t->lp1[g] = l1;
            t->lp2[g] = l2;
            t->lpref[g] = lr;
            rows++;
        }
    }
    fclose(f);
    return rows;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <ref k80 tsv> <other k80 tsv> [label]\n", argv[0]);
        return 2;
    }
    static table a, b;
    if (read_table(argv[1], &a) <= 0 || read_table(argv[2], &b) <= 0)
        return 2;
    int n = 0, miss = 0, ties = 0, flips = 0, over = 0, worst = -1;
    double mx = 0.0, sum = 0.0;
    for (int g = 0; g < MAXG; g++) {
        if (a.have[g] != b.have[g]) {
            miss++;
            continue;
        }
        if (!a.have[g])
            continue;
        n++;
        if (a.id1[g] != b.id1[g])
            *(a.lp1[g] - a.lp2[g] < TIE_GAP ? &ties : &flips) += 1;
        const double d = fabs(a.lpref[g] - b.lpref[g]);
        sum += d;
        over += d > LP_TOL;
        if (d > mx) {
            mx = d;
            worst = g;
        }
    }
    printf("KVCMP %s positions %d (rows in one file only %d): ids differ %d (near-tie %d, other %d) "
           "|lp| max %.3e mean %.3e over %.0e: %d; worst gen %d (ref gap %.3g)\n",
           argc > 3 ? argv[3] : "", n, miss, ties + flips, ties, flips, mx, n ? sum / n : 0.0,
           LP_TOL, over, worst, worst >= 0 ? a.lp1[worst] - a.lp2[worst] : 0.0);
    printf("KVSTAT lp_max=%.3e lp_mean=%.3e flips=%d near_tie=%d over_tol=%d\n", mx, n ? sum / n : 0.0,
           flips, ties, over);
    if (argc > 5) {   /* rows that read only the fp16 shadow vs rows that read the Q4 body */
        const int plen = atoi(argv[4]), first = atoi(argv[5]);
        int cnt[2] = { 0 }, fl[2] = { 0 }, ov[2] = { 0 }, wst[2] = { -1, -1 };
        double m2[2] = { 0 };
        for (int g = 0; g < MAXG; g++) {
            if (!a.have[g] || !b.have[g])
                continue;
            const int k = plen - 1 + g >= first;
            const double d = fabs(a.lpref[g] - b.lpref[g]);
            cnt[k]++;
            fl[k] += a.id1[g] != b.id1[g];
            ov[k] += d > LP_TOL;
            if (d > m2[k]) {
                m2[k] = d;
                wst[k] = g;
            }
        }
        printf("KVSPLIT %s first body gen %d: shadow-only rows %d |lp| max %.3e ids differ %d over %d "
               "(worst gen %d); body rows %d |lp| max %.3e ids differ %d over %d (worst gen %d)\n",
               argc > 3 ? argv[3] : "", first - plen + 1, cnt[0], m2[0], fl[0], ov[0], wst[0],
               cnt[1], m2[1], fl[1], ov[1], wst[1]);
    }
    return n > 0 && !miss && !ties && !flips && !over ? 0 : 1;
}
