/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Inkling 2 Mini on p150, gate G5 (Nex-n2 inkling2_p150 plan 3.11): a candidate forward against the CPU oracle over
 * several docs, from inkling2_g5_dump's files (OUT.pos.bin, OUT.logits.f32, OUT.routing.bin), under bars given on
 * the command line (registered before the candidate is measured, results/inkling2_p150/g5_bars.md).
 *
 *   inkling2_g5_gate [bars] [--noise SIGMA] ORACLE:CANDIDATE ...
 *
 * Every metric is computed from the whole-vocabulary logits (the candidate's after the noise, if any):
 *   argmax    teacher-forced argmax agreement, pooled over every doc's positions;
 *   kl        KL(oracle || candidate) a position: median (pooled), mean, max;
 *   ratio     exp(mean NLL candidate - mean NLL oracle) of the next prompt token, pooled; worst = the largest
 *             doc ratio; t = paired t of the per-position NLL differences, pooled;
 *   nonfinite candidate logits that are not finite;
 *   route     top-k SET agreement per visit record, pooled; at visit 0 (the first visit of a token); the share of
 *             flips at an oracle selection margin (k-th key minus the best unchosen) below 1e-3.
 * Bars (each optional; a bar given and missed is a FAIL line): --min-argmax F --max-median-kl X --max-ratio R
 *   (|ratio - 1| <= R and |worst - 1| <= R... worst checked against --max-worst) --max-worst W --max-t T
 *   --min-route F --min-route-v0 F --min-near F. Non-finite must be 0 always.
 * --noise SIGMA adds N(0, SIGMA) to every candidate logit (fixed seed): the sigma-noise control, which must FAIL.
 * --visits N: MoE visits a token (48; the tiny model 16).
 * Exit 0 when every bar holds ("G5 PASS"), 1 when one fails ("G5 FAIL"), 2 on bad input.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TOP 16
#define MAX_DOCS 16
#define MAX_K 16
#define VISITS_MAX 256

typedef struct {
    int32_t position, input_token, target_token, argmax;
    float logsumexp, target_logit;
    int32_t top_ids[TOP];
    float top_logits[TOP];
} pos_record;

static long file_bytes(const char *path) {
    FILE *f = fopen(path, "rb");
    long n = -1;
    if (f && fseek(f, 0, SEEK_END) == 0)
        n = ftell(f);
    if (f)
        fclose(f);
    return n;
}

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static double gauss(void) { /* Box-Muller over a 64-bit LCG: deterministic */
    double u1, u2;
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    u1 = ((double)(g_rng >> 11) + 0.5) / 9007199254740992.0;
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    u2 = ((double)(g_rng >> 11) + 0.5) / 9007199254740992.0;
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

static int cmp_double(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* log softmax normaliser and argmax (lowest id on a tie) of one row */
static void row_stats(const float *v, long n, double *lse, long *arg, long *nonfinite) {
    double m = -INFINITY, s = 0.0;
    *arg = 0;
    for (long i = 0; i < n; i++) {
        if (!isfinite(v[i])) {
            (*nonfinite)++;
            continue;
        }
        if (v[i] > m)
            m = v[i], *arg = i;
    }
    for (long i = 0; i < n; i++)
        if (isfinite(v[i]))
            s += exp((double)v[i] - m);
    *lse = m + log(s);
}

int main(int argc, char **argv) {
    double min_argmax = -1, max_mkl = -1, max_ratio = -1, max_worst = -1, max_t = -1, min_route = -1,
           min_route_v0 = -1, min_near = -1, noise = 0.0;
    const char *pairs[MAX_DOCS];
    int n_pairs = 0, k = 0, visits = 48, fails = 0;
    double *kls = NULL, *dnll = NULL, worst = 0.0, sum_dnll = 0.0, sum_nll_o = 0.0, sum_nll_c = 0.0;
    long n_pos = 0, cap = 0, same_arg = 0, nonfinite = 0, route_calls = 0, route_same = 0, v0_calls = 0, v0_same = 0,
         flips_near = 0;

    for (int a = 1; a < argc; a++) {
        double *bar = NULL;
        if (strcmp(argv[a], "--min-argmax") == 0) bar = &min_argmax;
        else if (strcmp(argv[a], "--max-median-kl") == 0) bar = &max_mkl;
        else if (strcmp(argv[a], "--max-ratio") == 0) bar = &max_ratio;
        else if (strcmp(argv[a], "--max-worst") == 0) bar = &max_worst;
        else if (strcmp(argv[a], "--max-t") == 0) bar = &max_t;
        else if (strcmp(argv[a], "--min-route") == 0) bar = &min_route;
        else if (strcmp(argv[a], "--min-route-v0") == 0) bar = &min_route_v0;
        else if (strcmp(argv[a], "--min-near") == 0) bar = &min_near;
        else if (strcmp(argv[a], "--noise") == 0) bar = &noise;
        if (strcmp(argv[a], "--visits") == 0 && a + 1 < argc) {
            visits = atoi(argv[++a]);
            continue;
        }
        if (bar) {
            if (++a == argc)
                return fprintf(stderr, "%s needs a value\n", argv[a - 1]), 2;
            *bar = atof(argv[a]);
        } else if (strchr(argv[a], ':') && n_pairs < MAX_DOCS) {
            pairs[n_pairs++] = argv[a];
        } else {
            return fprintf(stderr, "usage: %s [bars] [--noise SIGMA] ORACLE:CANDIDATE ...\n", argv[0]), 2;
        }
    }
    if (!n_pairs)
        return fprintf(stderr, "no ORACLE:CANDIDATE pairs\n"), 2;
    for (int d = 0; d < n_pairs; d++) {
        char o[2048], c[2048], path[4096];
        const char *colon = strchr(pairs[d], ':');
        long pos_o, pos_c, vocab, rb_o, rb_c;
        float *lo, *lc;
        FILE *fo, *fc, *ro, *rc;
        double doc_o = 0.0, doc_c = 0.0, ratio;
        long doc_n = 0;

        snprintf(o, sizeof o, "%.*s", (int)(colon - pairs[d]), pairs[d]);
        snprintf(c, sizeof c, "%s", colon + 1);
        snprintf(path, sizeof path, "%s.pos.bin", o);
        pos_o = file_bytes(path) / (long)sizeof(pos_record);
        snprintf(path, sizeof path, "%s.pos.bin", c);
        pos_c = file_bytes(path) / (long)sizeof(pos_record);
        snprintf(path, sizeof path, "%s.logits.f32", o);
        vocab = pos_o > 0 ? file_bytes(path) / 4 / pos_o : 0;
        snprintf(path, sizeof path, "%s.logits.f32", c);
        if (pos_o <= 0 || pos_o != pos_c || vocab <= 0 || file_bytes(path) != vocab * 4 * pos_c)
            return fprintf(stderr, "%s: %ld vs %ld positions or a logits size mismatch\n", pairs[d], pos_o, pos_c), 2;
        snprintf(path, sizeof path, "%s.logits.f32", o);
        fo = fopen(path, "rb");
        snprintf(path, sizeof path, "%s.logits.f32", c);
        fc = fopen(path, "rb");
        snprintf(path, sizeof path, "%s.pos.bin", o);
        { /* the target tokens come from the oracle's records */
            FILE *fp = fopen(path, "rb");
            pos_record *recs = malloc((size_t)pos_o * sizeof(*recs));
            lo = malloc((size_t)vocab * sizeof(float));
            lc = malloc((size_t)vocab * sizeof(float));
            if (!fp || !recs || !lo || !lc || !fo || !fc ||
                fread(recs, sizeof(*recs), (size_t)pos_o, fp) != (size_t)pos_o)
                return fprintf(stderr, "%s: read failed\n", pairs[d]), 2;
            fclose(fp);
            if (n_pos + pos_o > cap) {
                cap = (n_pos + pos_o) * 2;
                kls = realloc(kls, (size_t)cap * sizeof(double));
                dnll = realloc(dnll, (size_t)cap * sizeof(double));
                if (!kls || !dnll)
                    return 2;
            }
            for (long p = 0; p < pos_o; p++) {
                double lse_o, lse_c, kl = 0.0;
                long arg_o, arg_c, nf = 0;
                if (fread(lo, 4, (size_t)vocab, fo) != (size_t)vocab || fread(lc, 4, (size_t)vocab, fc) != (size_t)vocab)
                    return fprintf(stderr, "%s: short logits\n", pairs[d]), 2;
                if (noise > 0.0)
                    for (long v = 0; v < vocab; v++)
                        lc[v] = (float)(lc[v] + noise * gauss());
                row_stats(lo, vocab, &lse_o, &arg_o, &nf);
                row_stats(lc, vocab, &lse_c, &arg_c, &nonfinite);
                same_arg += arg_o == arg_c;
                for (long v = 0; v < vocab; v++)
                    if (isfinite(lc[v])) {
                        const double a_ = lo[v] - lse_o, b_ = lc[v] - lse_c;
                        kl += exp(a_) * (a_ - b_);
                    }
                kls[n_pos] = kl;
                dnll[n_pos] = 0.0;
                if (recs[p].target_token >= 0 && recs[p].target_token < vocab) {
                    const double no = lse_o - lo[recs[p].target_token], nc = lse_c - lc[recs[p].target_token];
                    dnll[n_pos] = nc - no;
                    doc_o += no, doc_c += nc, doc_n++;
                }
                n_pos++;
            }
            free(recs);
        }
        fclose(fo), fclose(fc), free(lo), free(lc);
        sum_nll_o += doc_o, sum_nll_c += doc_c;
        ratio = doc_n ? exp((doc_c - doc_o) / (double)doc_n) : 1.0;
        if (fabs(ratio - 1.0) > fabs(worst - 1.0) || d == 0)
            worst = ratio;
        /* routing */
        snprintf(path, sizeof path, "%s.routing.bin", o);
        rb_o = file_bytes(path);
        snprintf(path, sizeof path, "%s.routing.bin", c);
        rb_c = file_bytes(path);
        for (int kk = 1; kk <= MAX_K && !k; kk++) /* k from the record size: (8k + 4) bytes x visits x positions */
            if (rb_o % ((8L * kk + 4) * pos_o) == 0 && rb_o / ((8L * kk + 4) * pos_o) == visits)
                k = kk;
        if (!k || rb_o != rb_c)
            return fprintf(stderr, "%s: routing files %ld vs %ld bytes (--visits a token)\n", pairs[d], rb_o,
                           rb_c), 2;
        snprintf(path, sizeof path, "%s.routing.bin", o);
        ro = fopen(path, "rb");
        snprintf(path, sizeof path, "%s.routing.bin", c);
        rc = fopen(path, "rb");
        for (long r = 0; ro && rc && r < rb_o / (8L * k + 4); r++) {
            int32_t io[MAX_K], ic[MAX_K];
            float keys[MAX_K + 1], dummy[MAX_K + 1];
            int match = 1;
            if (fread(io, 4, (size_t)k, ro) != (size_t)k || fread(keys, 4, (size_t)k + 1, ro) != (size_t)k + 1 ||
                fread(ic, 4, (size_t)k, rc) != (size_t)k || fread(dummy, 4, (size_t)k + 1, rc) != (size_t)k + 1)
                return 2;
            for (int i = 0; i < k && match; i++) {
                int found = 0;
                for (int j = 0; j < k; j++)
                    found |= io[i] == ic[j];
                match = found;
            }
            route_calls++, route_same += match;
            if (r % visits == 0)
                v0_calls++, v0_same += match;
            if (!match && keys[k - 1] - keys[k] < 1e-3f)
                flips_near++;
        }
        if (ro)
            fclose(ro);
        if (rc)
            fclose(rc);
        printf("doc %s: %ld positions, NLL oracle %.4f candidate %.4f, ratio %.5f\n", c, pos_o,
               doc_n ? doc_o / doc_n : 0.0, doc_n ? doc_c / doc_n : 0.0, ratio);
    }
    {
        double mean_kl = 0.0, max_kl = 0.0, med, mean_d, var = 0.0, t, ratio, argmax, route, v0, near;
        for (long i = 0; i < n_pos; i++)
            mean_kl += kls[i], max_kl = fmax(max_kl, kls[i]);
        mean_kl /= (double)n_pos;
        for (long i = 0; i < n_pos; i++)
            sum_dnll += dnll[i];
        mean_d = sum_dnll / (double)n_pos;
        for (long i = 0; i < n_pos; i++)
            var += (dnll[i] - mean_d) * (dnll[i] - mean_d);
        var /= (double)(n_pos > 1 ? n_pos - 1 : 1);
        t = var > 0.0 ? mean_d / sqrt(var / (double)n_pos) : 0.0;
        qsort(kls, (size_t)n_pos, sizeof(double), cmp_double);
        med = n_pos % 2 ? kls[n_pos / 2] : 0.5 * (kls[n_pos / 2 - 1] + kls[n_pos / 2]);
        ratio = exp((sum_nll_c - sum_nll_o) / (double)n_pos);
        argmax = (double)same_arg / (double)n_pos;
        route = route_calls ? (double)route_same / (double)route_calls : 0.0;
        v0 = v0_calls ? (double)v0_same / (double)v0_calls : 0.0;
        near = route_calls > route_same ? (double)flips_near / (double)(route_calls - route_same) : 1.0;
        printf("pooled %ld positions%s: argmax %.4f, KL median %.4g mean %.4g max %.4g, ratio %.5f worst %.5f t %.2f, "
               "non-finite %ld, route %.4f (visit 0 %.4f; %ld flips, near-tie share %.3f)\n",
               n_pos, noise > 0.0 ? " (noised)" : "", argmax, med, mean_kl, max_kl, ratio, worst, t, nonfinite, route,
               v0, route_calls - route_same, near);
#define BAR(cond, what) \
    do { \
        if (!(cond)) { \
            printf("FAIL bar: %s\n", what); \
            fails++; \
        } \
    } while (0)
        BAR(nonfinite == 0, "non-finite 0");
        if (min_argmax >= 0) BAR(argmax >= min_argmax, "argmax agreement");
        if (max_mkl >= 0) BAR(med <= max_mkl, "median KL");
        if (max_ratio >= 0) BAR(fabs(ratio - 1.0) <= max_ratio, "|ratio - 1|");
        if (max_worst >= 0) BAR(fabs(worst - 1.0) <= max_worst, "|worst doc ratio - 1|");
        if (max_t >= 0) BAR(fabs(t) <= max_t, "|t|");
        if (min_route >= 0) BAR(route >= min_route, "routing set agreement");
        if (min_route_v0 >= 0) BAR(v0 >= min_route_v0, "routing at visit 0");
        if (min_near >= 0) BAR(near >= min_near, "near-tie share of flips");
    }
    printf("%s\n", fails ? "G5 FAIL" : "G5 PASS");
    free(kls);
    free(dnll);
    return fails ? 1 : 0;
}
