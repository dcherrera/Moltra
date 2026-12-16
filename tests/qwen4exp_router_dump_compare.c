/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * G3 amended rule (spec §6.9), part (b): compare two QWEN4EXP_ROUTER_DUMP files (K80 and CPU) of the
 * same teacher-forced sequence. Per layer: routings compared, positions whose expert sets differ,
 * the first such position, the router-logit difference (max over experts per routing: max and
 * median), and for every swapped expert its distance to the reference's k-th / (k+1)-th boundary
 * in units of that routing's logit error (<= 2: a near tie, numerics; beyond the bound: FAR, a bug). Also
 * counts routings whose recorded experts are not the top k of their own logits (each side), and
 * lists the first -l N (default 40) differing routings in position order.
 *
 * -x <in> <out>: write a copy of a dump with each routing's last expert replaced by the best
 * expert not chosen (a forced near-tie flip), for proving a router replay changes the output.
 *
 * -p P: also, per layer at position P, both sides' k-th and (k+1)-th logits and the soft-max
 * probabilities as the MoE block computes them (fp32 expf): an exact tie there goes to the lower index.
 *
 * -b N: the near-tie bound, in units of the routing's max logit error (default 2, the G3 rule).
 * Exit 1 when any swapped expert is farther than that from the boundary (FAR), when a routing has no
 * counterpart or another shape in the other dump, or on an unreadable dump; else 0.
 *
 * Usage: qwen4exp_router_dump_compare [-l N] [-p P] [-b N] <a.dump (K80)> <b.dump (CPU replaying the K80)>
 *        qwen4exp_router_dump_compare -x <in.dump> <out.dump>
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_LAYER 128
#define MAX_POS   65536
#define MAX_K     64

typedef struct {
    int il, p, n, k;
    float *lg;
    int *top;
} rec;

typedef struct {
    char *buf;
    size_t len;
    rec *r;
    int nr;
    int *at;   /* [MAX_LAYER * MAX_POS] -> record index + 1 */
} dump;

static int load(const char *path, dump *d) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return -1;
    fseek(f, 0, SEEK_END);
    d->len = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    d->buf = malloc(d->len);
    if (!d->buf || fread(d->buf, 1, d->len, f) != d->len) {
        fclose(f);
        return -1;
    }
    fclose(f);
    d->at = calloc((size_t)MAX_LAYER * MAX_POS, sizeof(int));
    int cap = 1024;
    d->r = malloc((size_t)cap * sizeof(rec));
    size_t o = 0;
    while (o + 16 <= d->len) {
        int *h = (int *)(d->buf + o);
        rec x = { h[0], h[1], h[2], h[3], NULL, NULL };
        const size_t need = 16 + (size_t)x.n * 4 + (size_t)x.k * 4;
        if (x.il < 0 || x.il >= MAX_LAYER || x.p < 0 || x.p >= MAX_POS || x.k > MAX_K || x.k >= x.n ||
            o + need > d->len)
            break;
        x.lg = (float *)(d->buf + o + 16);
        x.top = (int *)(d->buf + o + 16 + (size_t)x.n * 4);
        if (d->nr == cap)
            d->r = realloc(d->r, (size_t)(cap *= 2) * sizeof(rec));
        d->r[d->nr] = x;
        d->at[(size_t)x.il * MAX_POS + x.p] = ++d->nr;
        o += need;
    }
    return 0;
}

/* Top k of lg (highest first, ties to the lower index) into top; returns the (k+1)-th's index. */
static int topk(const float *lg, int n, int k, int *top) {
    int next = -1;
    for (int j = 0; j <= k; j++) {
        int best = -1;
        for (int e = 0; e < n; e++) {
            int used = 0;
            for (int i = 0; i < j; i++)
                used |= top[i] == e;
            if (!used && (best < 0 || lg[e] > lg[best]))
                best = e;
        }
        if (j < k)
            top[j] = best;
        else
            next = best;
    }
    return next;
}

static int same_set(const int *a, const int *b, int k) {
    for (int i = 0; i < k; i++) {
        int found = 0;
        for (int j = 0; j < k; j++)
            found |= a[i] == b[j];
        if (!found)
            return 0;
    }
    return 1;
}

static int cmpf(const void *a, const void *b) {
    const float x = *(const float *)a, y = *(const float *)b;
    return x < y ? -1 : x > y;
}

static int mutate(const char *in, const char *out) {
    static dump D;
    if (load(in, &D))
        return 1;
    for (int i = 0; i < D.nr; i++) {
        rec *r = &D.r[i];
        int top[MAX_K];
        r->top[r->k - 1] = topk(r->lg, r->n, r->k, top);
    }
    FILE *f = fopen(out, "wb");
    if (!f || fwrite(D.buf, 1, D.len, f) != D.len)
        return 1;
    fclose(f);
    printf("wrote %d routings, each with its last expert replaced by the best unchosen one\n", D.nr);
    return 0;
}

int main(int argc, char **argv) {
    int list = 40;
    double bound = 2.0;
    if (argc == 4 && !strcmp(argv[1], "-x"))
        return mutate(argv[2], argv[3]);
    int at_p = -1;
    for (;;) {
        if (argc >= 5 && !strcmp(argv[1], "-l"))
            list = atoi(argv[2]);
        else if (argc >= 5 && !strcmp(argv[1], "-p"))
            at_p = atoi(argv[2]);
        else if (argc >= 5 && !strcmp(argv[1], "-b"))
            bound = atof(argv[2]);
        else
            break;
        argv += 2;
        argc -= 2;
    }
    if (argc != 3) {
        fprintf(stderr, "usage: %s [-l N] <a.dump> <b.dump> | -x <in> <out>\n", argv[0]);
        return 2;
    }
    static dump A, B;
    if (load(argv[1], &A) || load(argv[2], &B)) {
        fprintf(stderr, "cannot read the dumps\n");
        return 1;
    }
    printf("records: a %d, b %d\n", A.nr, B.nr);
    float *err_all = malloc((size_t)(A.nr + 1) * sizeof(float));
    int bad_a = 0, bad_b = 0, tot_cmp = 0, tot_diff = 0, far = 0, unmatched = 0;
    double worst = 0;
    printf("layer  compared  sets_differ  first_diff_p  logit_err_max  logit_err_med  swap_dist/err_max\n");
    for (int il = 0; il < MAX_LAYER; il++) {
        int cmp = 0, diff = 0, first = -1, ne = 0;
        double emax = 0, rmax = 0;
        for (int p = 0; p < MAX_POS; p++) {
            const int ia = A.at[(size_t)il * MAX_POS + p], ib = B.at[(size_t)il * MAX_POS + p];
            unmatched += !!ia != !!ib;
            if (!ia || !ib)
                continue;
            const rec *a = &A.r[ia - 1], *b = &B.r[ib - 1];
            if (a->n != b->n || a->k != b->k) {
                unmatched++;
                continue;
            }
            cmp++;
            int ta[MAX_K], tb[MAX_K];
            topk(a->lg, a->n, a->k, ta);
            const int nb = topk(b->lg, b->n, b->k, tb);
            bad_a += !same_set(ta, a->top, a->k);
            bad_b += !same_set(tb, b->top, b->k);
            double err = 0;
            for (int e = 0; e < a->n; e++)
                err = fmax(err, fabs((double)a->lg[e] - b->lg[e]));
            err_all[ne++] = (float)err;
            emax = fmax(emax, err);
            if (same_set(a->top, b->top, a->k))
                continue;
            diff++;
            if (first < 0)
                first = p;
            const double mid = 0.5 * ((double)b->lg[tb[b->k - 1]] + b->lg[nb]);
            double rworst = 0;
            for (int e = 0; e < a->n; e++) {
                int in_a = 0, in_b = 0;
                for (int j = 0; j < a->k; j++) {
                    in_a |= a->top[j] == e;
                    in_b |= b->top[j] == e;
                }
                if (in_a == in_b)
                    continue;
                const double d = fabs((double)b->lg[e] - mid);
                const double r = err > 0 ? d / err : (d > 0 ? 1e30 : 0);
                rworst = fmax(rworst, r);
            }
            rmax = fmax(rmax, rworst);
            far += rworst > bound;
        }
        if (!cmp)
            continue;
        qsort(err_all, (size_t)ne, sizeof(float), cmpf);
        printf("L%-4d  %8d  %11d  %12d  %13.3g  %13.3g  %17.3g\n", il, cmp, diff, first, emax,
               err_all[ne / 2], rmax);
        tot_cmp += cmp;
        tot_diff += diff;
        worst = fmax(worst, rmax);
    }
    printf("total: %d routings compared, %d differ, %d FAR (> %.3g x the logit error from the boundary), "
           "%d without a counterpart; worst swap distance = %.3g x the logit error; recorded experts not the "
           "top k of own logits: a %d, b %d\n", tot_cmp, tot_diff, far, bound, unmatched, worst, bad_a, bad_b);
    const int pass = !far && !unmatched && tot_cmp > 0;
    if (at_p >= 0 && at_p < MAX_POS)
        for (int il = 0; il < MAX_LAYER; il++) {
            const int ia = A.at[(size_t)il * MAX_POS + at_p], ib = B.at[(size_t)il * MAX_POS + at_p];
            if (!ia || !ib)
                continue;
            const rec *r2[2] = { &A.r[ia - 1], &B.r[ib - 1] };
            printf("p%d L%d:", at_p, il);
            for (int side = 0; side < 2; side++) {
                const rec *r = r2[side];
                int t[MAX_K];
                const int nx = topk(r->lg, r->n, r->k, t), kth = t[r->k - 1];
                float mx = r->lg[0], sum = 0;
                for (int e = 1; e < r->n; e++)
                    mx = fmaxf(mx, r->lg[e]);
                for (int e = 0; e < r->n; e++)
                    sum += expf(r->lg[e] - mx);
                const float pk = expf(r->lg[kth] - mx) / sum, pn = expf(r->lg[nx] - mx) / sum;
                printf("  %s k-th %d %.7g (p %.9g), next %d %.7g (p %.9g)%s", side ? "b" : "a", kth, r->lg[kth],
                       pk, nx, r->lg[nx], pn, pk == pn ? " PROB TIE" : "");
            }
            printf("\n");
        }
    printf("first %d differing routings by position:\n", list);
    int shown = 0;
    for (int p = 0; p < MAX_POS && shown < list; p++)
        for (int il = 0; il < MAX_LAYER && shown < list; il++) {
            const int ia = A.at[(size_t)il * MAX_POS + p], ib = B.at[(size_t)il * MAX_POS + p];
            if (!ia || !ib)
                continue;
            const rec *a = &A.r[ia - 1], *b = &B.r[ib - 1];
            if (a->n != b->n || a->k != b->k || same_set(a->top, b->top, a->k))
                continue;
            int tb[MAX_K];
            const int nb = topk(b->lg, b->n, b->k, tb);
            double err = 0;
            for (int e = 0; e < a->n; e++)
                err = fmax(err, fabs((double)a->lg[e] - b->lg[e]));
            printf("  p%d L%d: ref k-th %.7g, (k+1)-th %.7g (gap %.3g), logit err %.3g; a only:", p, il,
                   b->lg[tb[b->k - 1]], b->lg[nb], (double)b->lg[tb[b->k - 1]] - b->lg[nb], err);
            for (int j = 0; j < a->k; j++) {
                int in_b = 0;
                for (int i = 0; i < b->k; i++)
                    in_b |= b->top[i] == a->top[j];
                if (!in_b)
                    printf(" %d (a %.7g, b %.7g)", a->top[j], a->lg[a->top[j]], b->lg[a->top[j]]);
            }
            printf("\n");
            shown++;
        }
    printf("router near-tie rule: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
