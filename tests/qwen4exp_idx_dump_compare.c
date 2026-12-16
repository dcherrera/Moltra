/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * G3 amended rule (spec §6.9), part (b): compare two QWEN4EXP_IDX_DUMP files (K80 and CPU) of the
 * same teacher-forced sequence. Per QSA layer: selections compared, positions whose selected
 * block sets differ, blocks swapped, the first position with a swap; the relative score
 * difference (|s_a - s_b| / max_b |s_b| per selection: max and median); and for every swapped
 * block its distance to the reference's selection boundary (the 512th vs 513th score), relative
 * to the same scale. A swap whose block sits within the score error of the boundary is a near
 * tie (numerics); a swap far from the boundary is a selection bug.
 *
 * -t: also a timeline per layer, the score error (max and median) in 256-position bins, to see where
 * the two runs start to part.
 *
 * -b N: the near-tie bound, in units of the selection's max score error (default 2, the G3 rule).
 * Exit 1 when any swapped block is farther than that from the boundary (FAR), when a selection has no
 * counterpart or another shape in the other dump, or on an unreadable dump; else 0.
 *
 * Usage: qwen4exp_idx_dump_compare [-t] [-b N] <a.dump (K80)> <b.dump (CPU replaying the K80)>
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_LAYER 128
#define MAX_POS   65536

typedef struct {
    int il, p, nb, budget;
    const float *s;
    const int *sel;
} rec;

typedef struct {
    char *buf;
    size_t n;
    rec *r;
    int nr;
    int *at;   /* [MAX_LAYER * MAX_POS] -> record index + 1 */
} dump;

static int load(const char *path, dump *d) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return -1;
    fseek(f, 0, SEEK_END);
    d->n = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    d->buf = malloc(d->n);
    if (!d->buf || fread(d->buf, 1, d->n, f) != d->n) {
        fclose(f);
        return -1;
    }
    fclose(f);
    d->at = calloc((size_t)MAX_LAYER * MAX_POS, sizeof(int));
    int cap = 1024;
    d->r = malloc((size_t)cap * sizeof(rec));
    size_t o = 0;
    while (o + 16 <= d->n) {
        const int *h = (const int *)(d->buf + o);
        rec x = { h[0], h[1], h[2], h[3], NULL, NULL };
        const size_t need = 16 + (size_t)x.nb * 4 + (size_t)x.budget * 4;
        if (x.il < 0 || x.il >= MAX_LAYER || x.p < 0 || x.p >= MAX_POS || o + need > d->n)
            break;
        x.s = (const float *)(d->buf + o + 16);
        x.sel = (const int *)(d->buf + o + 16 + (size_t)x.nb * 4);
        if (d->nr == cap)
            d->r = realloc(d->r, (size_t)(cap *= 2) * sizeof(rec));
        d->r[d->nr] = x;
        d->at[(size_t)x.il * MAX_POS + x.p] = ++d->nr;
        o += need;
    }
    return 0;
}

static int cmpf(const void *a, const void *b) {
    const float x = *(const float *)a, y = *(const float *)b;
    return x < y ? -1 : x > y;
}

/* The budget-th and (budget+1)-th highest scores of r. */
static void boundary(const rec *r, float *tmp, float *s_in, float *s_out) {
    memcpy(tmp, r->s, (size_t)r->nb * sizeof(float));
    qsort(tmp, (size_t)r->nb, sizeof(float), cmpf);
    *s_in = tmp[r->nb - r->budget];
    *s_out = tmp[r->nb - r->budget - 1];
}

/* Score error by 256-position bin (rel and relp are in position order). */
static void print_timeline(int il, const float *rel, const int *relp, int n, float *tmp) {
    int jump = 0;
    for (int i = 0; i < n && !jump; i++)
        if (rel[i] > 1e-4f) {
            jump = 1;
            printf("  L%d first p with score_rel > 1e-4: %d (%.3g; previous %.3g)\n", il, relp[i], rel[i],
                   i ? rel[i - 1] : 0.0);
        }
    for (int i = 0; i < n;) {
        const int bin = relp[i] / 256;
        int k = 0;
        double mx = 0;
        for (; i < n && relp[i] / 256 == bin; i++) {
            tmp[k++] = rel[i];
            mx = fmax(mx, rel[i]);
        }
        qsort(tmp, (size_t)k, sizeof(float), cmpf);
        printf("  L%d p%5d-%5d  n %3d  score_rel max %9.3g  med %9.3g\n", il, bin * 256, bin * 256 + 255, k,
               mx, tmp[k / 2]);
    }
}

int main(int argc, char **argv) {
    int timeline = 0;
    double bound = 2.0;
    for (;;) {
        if (argc >= 4 && !strcmp(argv[1], "-t")) {
            timeline = 1;
            argv++;
            argc--;
        } else if (argc >= 5 && !strcmp(argv[1], "-b")) {
            bound = atof(argv[2]);
            argv += 2;
            argc -= 2;
        } else
            break;
    }
    if (argc != 3) {
        fprintf(stderr, "usage: %s [-t] [-b N] <a.dump> <b.dump>\n", argv[0]);
        return 2;
    }
    static dump A, B;
    if (load(argv[1], &A) || load(argv[2], &B)) {
        fprintf(stderr, "cannot read the dumps\n");
        return 1;
    }
    printf("records: a %d, b %d\n", A.nr, B.nr);
    float *tmp = malloc(MAX_POS * sizeof(float)), *rel = malloc((size_t)A.nr * sizeof(float));
    int *relp = malloc((size_t)A.nr * sizeof(int));
    char *ina = malloc(MAX_POS), *inb = malloc(MAX_POS);
    double worst_far = 0;   /* largest boundary distance of a swapped block, in units of the score error */
    long tot_swapped = 0;
    int tot_diff = 0, tot_cmp = 0, far = 0, unmatched = 0;
    printf("layer  compared  sets_differ  blocks_swapped  first_swap_p  score_rel_max  score_rel_med  "
           "swap_dist_rel_max  swap_dist/err_max\n");
    for (int il = 0; il < MAX_LAYER; il++) {
        int cmp = 0, diff = 0, first = -1, nrel = 0;
        long swapped = 0;
        double rmax = 0, dmax = 0, ratio_max = 0;
        for (int p = 0; p < MAX_POS; p++) {
            const int ia = A.at[(size_t)il * MAX_POS + p], ib = B.at[(size_t)il * MAX_POS + p];
            unmatched += !!ia != !!ib;
            if (!ia || !ib)
                continue;
            const rec *a = &A.r[ia - 1], *b = &B.r[ib - 1];
            if (a->nb != b->nb || a->budget != b->budget) {
                printf("L%d p%d: shape differs (%d/%d vs %d/%d)\n", il, p, a->nb, a->budget, b->nb,
                       b->budget);
                unmatched++;
                continue;
            }
            cmp++;
            double scale = 0, err = 0;
            for (int i = 0; i < b->nb; i++) {
                scale = fmax(scale, fabs(b->s[i]));
                err = fmax(err, fabs((double)a->s[i] - b->s[i]));
            }
            const double r = scale > 0 ? err / scale : 0;
            relp[nrel] = p;
            rel[nrel++] = (float)r;
            rmax = fmax(rmax, r);
            memset(ina, 0, (size_t)a->nb);
            memset(inb, 0, (size_t)b->nb);
            for (int i = 0; i < a->budget; i++) {
                if (a->sel[i] >= 0 && a->sel[i] < a->nb)
                    ina[a->sel[i]] = 1;
                if (b->sel[i] >= 0 && b->sel[i] < b->nb)
                    inb[b->sel[i]] = 1;
            }
            int sw = 0;
            for (int i = 0; i < b->nb; i++)
                sw += ina[i] != inb[i];
            if (!sw)
                continue;
            diff++;
            swapped += sw / 2;
            if (first < 0)
                first = p;
            float s_in, s_out;
            boundary(b, tmp, &s_in, &s_out);
            const double mid = 0.5 * ((double)s_in + s_out);
            for (int i = 0; i < b->nb; i++) {
                if (ina[i] == inb[i])
                    continue;
                const double dist = fabs((double)b->s[i] - mid);
                dmax = fmax(dmax, scale > 0 ? dist / scale : 0);
                const double ratio = err > 0 ? dist / err : (dist > 0 ? 1e30 : 0);
                ratio_max = fmax(ratio_max, ratio);
                if (ratio > bound) {
                    far++;
                    printf("  FAR SWAP L%d p%d block %d: ref score %.7g, boundary %.7g/%.7g, a score %.7g, "
                           "max score err %.3g\n", il, p, i, b->s[i], s_in, s_out, a->s[i], err);
                }
            }
        }
        if (!cmp)
            continue;
        if (timeline)
            print_timeline(il, rel, relp, nrel, tmp);
        qsort(rel, (size_t)nrel, sizeof(float), cmpf);
        printf("L%-4d  %8d  %11d  %14ld  %12d  %13.3g  %13.3g  %17.3g  %17.3g\n", il, cmp, diff, swapped,
               first, rmax, rel[nrel / 2], dmax, ratio_max);
        tot_cmp += cmp;
        tot_diff += diff;
        tot_swapped += swapped;
        worst_far = fmax(worst_far, ratio_max);
    }
    const int pass = !far && !unmatched && tot_cmp > 0;
    printf("total: %d selections compared, %d differ, %ld blocks swapped; %d FAR (> %.3g x the score error from "
           "the boundary), %d without a counterpart; worst swap distance = %.3g x the score error\n"
           "idx near-tie rule: %s\n", tot_cmp, tot_diff, tot_swapped, far, bound, unmatched, worst_far,
           pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
