/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 G3 on the real model (plan 6.1, rule decided by David): the K80 against the fp32 CPU reference,
 * teacher-forced on a G1 prompt's ids: the argmax identical at every generated position and
 * |logprob at llama.cpp's id, K80 - CPU| <= TOL. llama.cpp is reported as a logprob delta, not gated.
 *
 *   qwen4exp_g3_compare <cpu table> <k80 tsv> [top2.tsv]
 *     cpu table: stdout of qwen4exp_numdiff (rows: gen, ref id, llama lp1, fp32 id, fp32 lp at ref, ...)
 *     k80 tsv:   qwen4exp_g3 ref with G3_LOGPROBS (gen, id1, logprob1, id2, logprob2, logprob at ref id)
 *     top2.tsv:  llama.cpp's dump (gen, chosen id, id1, logprob1, id2, logprob2), for the delta lines
 * Exit 0 only when every position agrees (ids identical, within TOL) and the files have the same rows.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXG 4096
#define TOL 1e-4

static int cpu_id[MAXG], k_id[MAXG], l_id[MAXG];
static double cpu_lp[MAXG], k_lp[MAXG], l_lp[MAXG];
static int have_cpu[MAXG], have_k[MAXG], have_l[MAXG];

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <cpu table> <k80 tsv> [top2.tsv]\n", argv[0]);
        return 2;
    }
    char line[1024];
    FILE *f = fopen(argv[1], "r");
    if (!f) {
        perror(argv[1]);
        return 2;
    }
    while (fgets(line, sizeof(line), f)) {   /* gen ref llama_lp1 fp32_id fp32_lp@ref ... */
        int g, ref, id;
        double l1, lp;
        if (sscanf(line, "%d %d %lf %d %lf", &g, &ref, &l1, &id, &lp) == 5 && g >= 0 && g < MAXG) {
            cpu_id[g] = id;
            cpu_lp[g] = lp;
            have_cpu[g] = 1;
        }
    }
    fclose(f);
    f = fopen(argv[2], "r");
    if (!f) {
        perror(argv[2]);
        return 2;
    }
    while (fgets(line, sizeof(line), f)) {   /* gen id1 lp1 id2 lp2 lp@ref */
        int g, i1, i2;
        double l1, l2, lr;
        if (sscanf(line, "%d %d %lf %d %lf %lf", &g, &i1, &l1, &i2, &l2, &lr) == 6 && g >= 0 && g < MAXG) {
            k_id[g] = i1;
            k_lp[g] = lr;
            have_k[g] = 1;
        }
    }
    fclose(f);
    if (argc > 3 && (f = fopen(argv[3], "r"))) {   /* gen chosen id1 lp1 id2 lp2 */
        int g, ch, i1, i2;
        double l1, l2;
        while (fgets(line, sizeof(line), f))
            if (sscanf(line, "%d %d %d %lf %d %lf", &g, &ch, &i1, &l1, &i2, &l2) == 6 && g >= 0 && g < MAXG) {
                l_id[g] = i1;
                l_lp[g] = l1;
                have_l[g] = 1;
            }
        fclose(f);
    }
    int n = 0, miss = 0, id_diff = 0, tol_diff = 0, nl = 0, k_vs_l = 0, c_vs_l = 0;
    double mx = 0, sum = 0, dk = 0, dc = 0, mk = 0, mc = 0;
    for (int g = 0; g < MAXG; g++) {
        if (have_cpu[g] != have_k[g]) {
            miss++;
            continue;
        }
        if (!have_cpu[g])
            continue;
        n++;
        const double d = fabs(k_lp[g] - cpu_lp[g]);
        id_diff += k_id[g] != cpu_id[g];
        tol_diff += d > TOL;
        mx = fmax(mx, d);
        sum += d;
        if (have_l[g]) {
            nl++;
            dk += fabs(k_lp[g] - l_lp[g]);
            dc += fabs(cpu_lp[g] - l_lp[g]);
            mk = fmax(mk, fabs(k_lp[g] - l_lp[g]));
            mc = fmax(mc, fabs(cpu_lp[g] - l_lp[g]));
            k_vs_l += k_id[g] != l_id[g];
            c_vs_l += cpu_id[g] != l_id[g];
        }
    }
    printf("positions %d (rows in one file only: %d)\n", n, miss);
    printf("K80 vs fp32 CPU: argmax differs %d, |logprob| max %.3g mean %.3g, over tolerance %d (TOL %.0e)\n",
           id_diff, mx, n ? sum / n : 0.0, tol_diff, TOL);
    if (nl)
        printf("llama.cpp delta (info): K80 argmax differs %d, |logprob| mean %.3g max %.3g; fp32 CPU differs %d, mean %.3g max %.3g (%d rows)\n",
               k_vs_l, dk / nl, mk, c_vs_l, dc / nl, mc, nl);
    const int ok = n > 0 && !miss && !id_diff && !tol_diff;
    printf("qwen4exp_g3_compare: %s\n", ok ? "PASS" : "FAIL");
    return !ok;
}
