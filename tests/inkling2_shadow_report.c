/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Inkling 2 Mini: the shadow probe's report (inkling2_fwd_dump --shadow, inkling2_attnprobe.h). One visit's
 * attention perturbed at a time on the trajectory the dump ran, so no flip cascades.
 *
 *   inkling2_shadow_report [--k 8] [--embd 2304] SHADOW:ROUTING ...
 *
 * ROUTING is the same dump's OUT.routing.bin: the "base" variant (the trajectory's own attention replayed
 * through the shadow's post path) must pick the same set at every visit, or the report says FAIL.
 * Per variant: local flips (top-k set != ref64's), at visit 0, and the median / p90 of the score RMS, the
 * weight L1, the attention output's and the attention contribution's relative errors, the key RMS (vs
 * ref64). Then the ensemble's spread (ord0-ord8), where the card model leaves it step by step, each point's
 * share of the card's flips, and flips by layer and by position. With --replay records, the card replays (kind 7):
 * each one's agreement with its CPU model on the shadow's own states. Build 19 / 20: the FFN controller's and the
 * attention side's q / k / v controllers' card forms (kinds 4 and 8), flips vs mixc32. A variant not run (ids -1:
 * a mix-only shadow, or kind 7 without --replay) is left out of every count and reads "not run".
 * Exit 0 when the replay check holds, 1 when it does not, 2 on bad input.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/models/inkling2_attnprobe.h"

#define NV PN_IK_PROBE_NV
#define NM 5 /* score RMS, weight L1, output error, contribution error, key RMS */
#define MAX_REC 20000
#define MAX_LAYERS 64
#define MAX_POS 4096

typedef struct {
    int32_t pos, visit, layer, ip;
    int loop; /* 1: the layer already ran at this position (a loop pass: the visit has messages and controllers) */
    int16_t ids[NV][16];
    float rec[NV][7];
} record;

static record *g_rec;
static int g_n;
static int g_embd = 2304; /* --embd: the model's width (the card replays' element counts) */

static int cmp_i16(const void *a, const void *b) {
    return *(const int16_t *)a - *(const int16_t *)b;
}

static int cmp_f(const void *a, const void *b) {
    const float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static int same_set(const int16_t *a, const int16_t *b, int k) {
    int16_t x[16], y[16];

    memcpy(x, a, (size_t)k * sizeof(int16_t));
    memcpy(y, b, (size_t)k * sizeof(int16_t));
    qsort(x, (size_t)k, sizeof(int16_t), cmp_i16);
    qsort(y, (size_t)k, sizeof(int16_t), cmp_i16);
    return memcmp(x, y, (size_t)k * sizeof(int16_t)) == 0;
}

static int vindex(const char *name) {
    for (int v = 0; v < NV; v++)
        if (strcmp(pn_ik_probe_variants[v].name, name) == 0)
            return v;
    fprintf(stderr, "no variant %s\n", name);
    exit(2);
}

/* quantile q of metric mi of variant v over every record (NaN when the variant has none) */
static float quant(int v, int mi, double q) {
    float *x = malloc((size_t)g_n * sizeof(float));
    int n = 0;
    float r;

    for (int i = 0; i < g_n; i++)
        if (!isnan(g_rec[i].rec[v][2 + mi]))
            x[n++] = g_rec[i].rec[v][2 + mi];
    if (!n) {
        free(x);
        return NAN;
    }
    qsort(x, (size_t)n, sizeof(float), cmp_f);
    r = x[(int)(q * (n - 1))];
    free(x);
    return r;
}

static int flips(int v, int k, int layer, int pos_lo, int pos_hi, int visit0) {
    int f = 0;

    for (int i = 0; i < g_n; i++) {
        const record *R = &g_rec[i];

        if ((layer >= 0 && R->layer != layer) || R->pos < pos_lo || R->pos > pos_hi || (visit0 && R->visit != 0))
            continue;
        f += R->ids[v][0] >= 0 && R->ids[0][0] >= 0 && !same_set(R->ids[v], R->ids[0], k);
    }
    return f;
}

/* records where variant v's set differs from variant ref's */
static int flips_vs(int v, int ref, int k) {
    int f = 0;

    for (int i = 0; i < g_n; i++)
        f += g_rec[i].ids[v][0] >= 0 && g_rec[i].ids[ref][0] >= 0 && !same_set(g_rec[i].ids[v], g_rec[i].ids[ref], k);
    return f;
}

/* records where variant v's set differs from variant ref's, on loop visits (loop 1) or the others (loop 0) */
static int flips_vs_loop(int v, int ref, int k, int loop) {
    int f = 0;

    for (int i = 0; i < g_n; i++)
        f += g_rec[i].loop == loop && g_rec[i].ids[v][0] >= 0 && g_rec[i].ids[ref][0] >= 0 &&
             !same_set(g_rec[i].ids[v], g_rec[i].ids[ref], k);
    return f;
}

/* records where variant v ran */
static int ran(int v) {
    int c = 0;

    for (int i = 0; i < g_n; i++)
        c += g_rec[i].ids[v][0] >= 0;
    return c;
}

/* the mean and the minimum of slot `slot` (rec[slot]) of variant v over the records that hold one */
static double mean_rec(int v, int slot, double *min) {
    double sum = 0.0;
    int c = 0;

    *min = NAN;
    for (int i = 0; i < g_n; i++) {
        const float x = g_rec[i].rec[v][slot];

        if (isnan(x))
            continue;
        sum += x, c++;
        if (isnan(*min) || x < *min)
            *min = x;
    }
    return c ? sum / c : NAN;
}

static int count(int layer, int pos_lo, int pos_hi, int visit0) {
    int c = 0;

    for (int i = 0; i < g_n; i++) {
        const record *R = &g_rec[i];

        c += !((layer >= 0 && R->layer != layer) || R->pos < pos_lo || R->pos > pos_hi || (visit0 && R->visit != 0));
    }
    return c;
}

int main(int argc, char **argv) {
    static const char *const mname[NM] = {"score RMS", "weight L1", "out err", "contrib err", "key RMS"};
    static const char *const pts[4] = {"KV", "IN", "S", "P"};
    int k = 8, bad = 0, nlayers = 0, maxpos = 0, a = 1;
    int ord[9], card, base, nodense, vbase;

    for (; a + 1 < argc && argv[a][0] == '-'; a += 2)
        if (strcmp(argv[a], "--k") == 0)
            k = atoi(argv[a + 1]);
        else if (strcmp(argv[a], "--embd") == 0)
            g_embd = atoi(argv[a + 1]);
        else
            return fprintf(stderr, "unknown option %s\n", argv[a]), 2;
    if (a >= argc || k < 1 || k > 16 || g_embd < 1)
        return fprintf(stderr, "usage: %s [--k 8] [--embd 2304] SHADOW:ROUTING ...\n", argv[0]), 2;
    g_rec = calloc(MAX_REC, sizeof(record));
    vbase = vindex("base");
    for (; a < argc; a++) {
        char *colon = strchr(argv[a], ':');
        FILE *fs, *fr;
        int nd = 0, lpos = -1;
        unsigned char seen[MAX_LAYERS];

        if (!colon)
            return fprintf(stderr, "bad pair %s\n", argv[a]), 2;
        *colon = 0;
        fs = fopen(argv[a], "rb"), fr = fopen(colon + 1, "rb");
        if (!fs || !fr)
            return fprintf(stderr, "cannot read %s / %s\n", argv[a], colon + 1), 2;
        for (;;) {
            record *R = &g_rec[g_n];
            int32_t head[4], rid[16];
            float rk[17];

            if (fread(head, sizeof head, 1, fs) != 1)
                break;
            if (g_n >= MAX_REC)
                return fprintf(stderr, "too many records\n"), 2;
            R->pos = head[0], R->visit = head[1], R->layer = head[2], R->ip = head[3];
            if (R->layer < 0 || R->layer >= MAX_LAYERS)
                return fprintf(stderr, "layer %d out of range in %s\n", R->layer, argv[a]), 2;
            if (R->pos != lpos)
                memset(seen, 0, sizeof seen), lpos = R->pos;
            R->loop = seen[R->layer], seen[R->layer] = 1;
            for (int v = 0; v < NV; v++)
                if (fread(R->ids[v], sizeof(int16_t), (size_t)k, fs) != (size_t)k ||
                    fread(R->rec[v], sizeof(float), 7, fs) != 7)
                    return fprintf(stderr, "short shadow record in %s\n", argv[a]), 2;
            if (fread(rid, sizeof(int32_t), (size_t)k, fr) != (size_t)k || fread(rk, sizeof(float), (size_t)k + 1, fr) != (size_t)k + 1)
                return fprintf(stderr, "%s: fewer routing records than shadow records\n", colon + 1), 2;
            {
                int16_t r16[16];

                for (int t = 0; t < k; t++)
                    r16[t] = (int16_t)rid[t];
                bad += !same_set(R->ids[vbase], r16, k);
            }
            if (R->layer + 1 > nlayers)
                nlayers = R->layer + 1;
            if (R->pos > maxpos)
                maxpos = R->pos;
            g_n++, nd++;
        }
        {
            int32_t extra;

            if (fread(&extra, sizeof extra, 1, fr) == 1)
                return fprintf(stderr, "%s: more routing records than shadow records\n", colon + 1), 2;
        }
        fclose(fs), fclose(fr);
        printf("%s: %d visit records\n", argv[a], nd);
    }
    if (!g_n)
        return fprintf(stderr, "no records\n"), 2;
    printf("replay check (base variant's set == the trajectory's routing): %d of %d differ: %s\n", bad, g_n,
           bad ? "FAIL" : "ok");
    for (int i = 0; i < 9; i++) {
        char nm[8];

        snprintf(nm, sizeof nm, "ord%d", i);
        ord[i] = vindex(nm);
    }
    card = vindex("card"), base = vindex("base"), nodense = vindex("nodense");
    (void)base;

    printf("\n%-10s %7s %7s %6s", "variant", "flips", "share", "v0");
    for (int m = 0; m < NM; m++)
        printf("  %11s p50/p90", mname[m]);
    printf("\n");
    for (int v = 1; v < NV; v++) {
        const int f = flips(v, k, -1, 0, MAX_POS, 0);

        if (!ran(v)) {
            printf("%-10s not run\n", pn_ik_probe_variants[v].name);
            continue;
        }
        printf("%-10s %7d %7.4f %6d", pn_ik_probe_variants[v].name, f, (double)f / g_n, flips(v, k, -1, 0, MAX_POS, 1));
        for (int m = 0; m < NM; m++)
            printf("  %9.3g/%-9.3g", quant(v, m, 0.5), quant(v, m, 0.9));
        printf("\n");
    }

    /* the ensemble's spread and where the card leaves it */
    {
        int fmin = g_n, fmax = 0;
        float emax[NM][2];

        for (int i = 0; i < 9; i++) {
            const int f = flips(ord[i], k, -1, 0, MAX_POS, 0);

            fmin = f < fmin ? f : fmin, fmax = f > fmax ? f : fmax;
        }
        for (int m = 0; m < NM; m++) {
            emax[m][0] = emax[m][1] = -1.0f;
            for (int i = 0; i < 9; i++) {
                const float p50 = quant(ord[i], m, 0.5), p90 = quant(ord[i], m, 0.9);

                if (!isnan(p50) && p50 > emax[m][0])
                    emax[m][0] = p50;
                if (!isnan(p90) && p90 > emax[m][1])
                    emax[m][1] = p90;
            }
        }
        printf("\nensemble (ord0-ord8) local flips: %d..%d of %d\n", fmin, fmax, g_n);
        printf("the card model, step by step (leaves = its p90 above the ensemble's largest p90):\n");
        for (int m = 0; m < NM; m++) {
            const float c90 = quant(card, m, 0.9);

            printf("  %-12s ensemble max p90 %9.3g, card p90 %9.3g (x%.0f): %s\n", mname[m], emax[m][1], c90,
                   emax[m][1] > 0 ? c90 / emax[m][1] : 0.0, c90 > emax[m][1] ? "LEAVES" : "inside");
        }
        {
            const int fc = flips(card, k, -1, 0, MAX_POS, 0);

            printf("  %-12s ensemble max %d, card %d: %s\n", "flips", fmax, fc, fc > fmax ? "LEAVES" : "inside");
        }
        printf("\nthe floor's own rounding at the visit (nodense): %d flips; card %d; fix %d\n",
               flips(nodense, k, -1, 0, MAX_POS, 0), flips(card, k, -1, 0, MAX_POS, 0),
               flips(vindex("fix"), k, -1, 0, MAX_POS, 0));
        printf("\neach point: card flips with it exact (card-X), it alone at bf16 (only-X), fix with it bf16 (fix+X16)\n");
        for (int p = 0; p < 4; p++) {
            char n1[16], n2[16], n3[16];

            snprintf(n1, sizeof n1, "card-%s", pts[p]);
            snprintf(n2, sizeof n2, "only-%s", pts[p]);
            snprintf(n3, sizeof n3, "fix+%s16", pts[p]);
            printf("  %-3s card-X %5d  only-X %5d  fix+X16 %5d\n", pts[p], flips(vindex(n1), k, -1, 0, MAX_POS, 0),
                   flips(vindex(n2), k, -1, 0, MAX_POS, 0), flips(vindex(n3), k, -1, 0, MAX_POS, 0));
        }
        printf("\nwhat is left in the fix: fix with one point exact (fix-X), without the hi / lo carry, all three bf16\n");
        for (int p = 0; p < 4; p++) {
            char n1[16];

            snprintf(n1, sizeof n1, "fix-%s", pts[p]);
            printf("  %-3s fix-X %5d\n", pts[p], flips(vindex(n1), k, -1, 0, MAX_POS, 0));
        }
        printf("  fix-CY %d, fix3 %d (fix %d, orders %d..%d)\n", flips(vindex("fix-CY"), k, -1, 0, MAX_POS, 0),
               flips(vindex("fix3"), k, -1, 0, MAX_POS, 0), flips(vindex("fix"), k, -1, 0, MAX_POS, 0), fmin, fmax);
    }

    /* what is left in fix3 (three bf16 at every point): one point exact, the carry fp32, the card's lo x lo dropped */
    printf("\nwhat is left in fix3: fix3 %d; fix3-KV %d, fix3-IN %d, fix3-S %d, fix3-P %d, fix3-CY %d; fix3card %d\n",
           flips(vindex("fix3"), k, -1, 0, MAX_POS, 0), flips(vindex("fix3-KV"), k, -1, 0, MAX_POS, 0),
           flips(vindex("fix3-IN"), k, -1, 0, MAX_POS, 0), flips(vindex("fix3-S"), k, -1, 0, MAX_POS, 0),
           flips(vindex("fix3-P"), k, -1, 0, MAX_POS, 0), flips(vindex("fix3-CY"), k, -1, 0, MAX_POS, 0),
           flips(vindex("fix3card"), k, -1, 0, MAX_POS, 0));
    /* the three-piece card form (build 17): exact 16-term matmul sums, then the FPU's sums at B bits */
    printf("three-piece card form: c3 %d; FPU sums at 24 bits %d, 20 %d, 16 %d, 12 %d; spread sums (c3s) %d\n",
           flips(vindex("c3"), k, -1, 0, MAX_POS, 0), flips(vindex("c3b24"), k, -1, 0, MAX_POS, 0),
           flips(vindex("c3b20"), k, -1, 0, MAX_POS, 0), flips(vindex("c3b16"), k, -1, 0, MAX_POS, 0),
           flips(vindex("c3b12"), k, -1, 0, MAX_POS, 0), flips(vindex("c3s"), k, -1, 0, MAX_POS, 0));

    /* the FFN depth mix (+ norm) perturbed alone, on ref64's attention; then the card stream (card attention + mix) */
    {
        static const char *const mixes[] = {"mixself", "mix64", "mixrev", "mixtree", "mixblk32", "mixcard"};
        const int m64 = vindex("mix64"), self = vindex("mixself"), fc = vindex("fixcard"), ac = vindex("attncard");
        int omin = g_n, omax = 0;

        printf("\nthe FFN mix alone (ref64's attention): flips vs ref64 (its mix fp32 in pn_ik_mix's order) and vs mix64\n");
        for (int i = 0; i < 6; i++) {
            const int v = vindex(mixes[i]);

            printf("  %-9s vs ref64 %5d  vs mix64 %5d  router-input err p50 %9.3g p90 %9.3g\n", mixes[i],
                   flips(v, k, -1, 0, MAX_POS, 0), flips_vs(v, m64, k), quant(v, 3, 0.5), quant(v, 3, 0.9));
            if (i >= 2 && i <= 4) {
                const int f = flips_vs(v, m64, k);

                omin = f < omin ? f : omin, omax = f > omax ? f : omax;
            }
        }
        printf("  ref64's own fp32 mix vs mix64: %d flips; the fp32 mix orders %d..%d; card mix %d: %s\n",
               flips_vs(0, m64, k), omin, omax, flips_vs(vindex("mixcard"), m64, k),
               flips_vs(vindex("mixcard"), m64, k) > omax ? "LEAVES the orders" : "inside the orders");
        printf("  self-checks: mixself == ref64 on %d of %d records (%s); attncard == fixcard on %d (%s)\n",
               g_n - flips_vs(self, 0, k), g_n, flips_vs(self, 0, k) ? "FAIL" : "ok", g_n - flips_vs(ac, fc, k),
               flips_vs(ac, fc, k) ? "FAIL" : "ok");
        printf("the card stream at the router: attention (fixcard) %d, mix (mixcard) %d, both (stream) %d flips vs ref64\n",
               flips(fc, k, -1, 0, MAX_POS, 0), flips(vindex("mixcard"), k, -1, 0, MAX_POS, 0),
               flips(vindex("stream"), k, -1, 0, MAX_POS, 0));
        bad += flips_vs(self, 0, k) + flips_vs(ac, fc, k);
    }

    /* build 18: the card mix's hi / lo points one at a time in fp32, all of them, and the three-piece attention
     * (c3s) with the card mix (C5's form) and with the fp32 one */
    {
        static const char *const mx[] = {"mixcard", "mixc-D", "mixc-X", "mixc-C", "mixc-O", "mixc32"};
        const int m64 = vindex("mix64"), c3s = vindex("c3s"), a3 = vindex("attnc3s");

        printf("\nthe card mix with its hi / lo points in fp32 (ref64's attention): flips vs mix64 and vs ref64\n");
        for (int i = 0; i < 6; i++) {
            const int v = vindex(mx[i]);

            printf("  %-8s vs mix64 %5d  vs ref64 %5d  router-input err p50 %9.3g p90 %9.3g\n", mx[i], flips_vs(v, m64, k),
                   flips(v, k, -1, 0, MAX_POS, 0), quant(v, 3, 0.5), quant(v, 3, 0.9));
        }
        printf("  self-check: attnc3s == c3s on %d of %d records (%s)\n", g_n - flips_vs(a3, c3s, k), g_n,
               flips_vs(a3, c3s, k) ? "FAIL" : "ok");
        printf("the three-piece card stream at the router: attention (c3s) %d, + card mix (stream3) %d, + fp32 mix "
               "(stream32) %d flips vs ref64\n",
               flips(c3s, k, -1, 0, MAX_POS, 0), flips(vindex("stream3"), k, -1, 0, MAX_POS, 0),
               flips(vindex("stream32"), k, -1, 0, MAX_POS, 0));
        bad += flips_vs(a3, c3s, k);
    }

    /* build 18e: the card replays (kind 7) on the shadow's own states, against their CPU models */
    {
        static const char *const rp[4] = {"rrt", "rmix", "rmix32", "rmix32rt"};
        static const char *const model[4] = {"ref64", "mixcard", "mixc32", "mixc32"};

        printf("\nthe card replays on the shadow's states (flips vs ref64 and vs the CPU model; the mix output's share "
               "unequal to the model's bf16 and beyond 1 ulp, over every element of every record; the card router's set "
               "== the CPU router's on the same input):\n");
        for (int i = 0; i < 4; i++) {
            const int v = vindex(rp[i]), mv = vindex(model[i]);
            double qmin, wmin, rmin;
            const double q = mean_rec(v, 2, &qmin), w = mean_rec(v, 3, &wmin), r = mean_rec(v, 4, &rmin);
            const double e = (double)g_embd * ran(v);

            if (!ran(v)) {
                printf("  %-9s not run\n", rp[i]);
                continue;
            }
            printf("  %-9s %5d records  vs ref64 %5d  vs %-7s %5d (its own %5d)", rp[i], ran(v), flips(v, k, -1, 0, MAX_POS, 0),
                   model[i], flips_vs(v, mv, k), flips(mv, k, -1, 0, MAX_POS, 0));
            if (!isnan(q))
                printf("  unequal %.0f (%.6f), beyond 1 ulp %.0f (%.6f)", q * ran(v), q * ran(v) / e, w * ran(v),
                       w * ran(v) / e);
            if (!isnan(r))
                printf("  router sets equal %.6f (%d differ)", r, (int)lround((1.0 - r) * ran(v)));
            printf("\n");
        }
        if (ran(vindex("mixcardb")) && ran(vindex("mixc32b"))) { /* the pack alone, the card's arithmetic alone */
            const int cb = vindex("mixcardb"), c32b = vindex("mixc32b");

            printf("  the models with the card's bf16 pack (the pack alone): mixcardb vs mixcard %d (vs ref64 %d), "
                   "mixc32b vs mixc32 %d (vs ref64 %d)\n",
                   flips_vs(cb, vindex("mixcard"), k), flips(cb, k, -1, 0, MAX_POS, 0),
                   flips_vs(c32b, vindex("mixc32"), k), flips(c32b, k, -1, 0, MAX_POS, 0));
            if (ran(vindex("rmix")))
                printf("  the card's arithmetic alone: rmix vs mixcardb %d, rmix32 vs mixc32b %d, "
                       "rmix32rt vs mixc32b %d\n",
                       flips_vs(vindex("rmix"), cb, k), flips_vs(vindex("rmix32"), c32b, k),
                       flips_vs(vindex("rmix32rt"), c32b, k));
        }
    }

    /* build 19: mixc32's output into the FFN controller under a card form; off the loop visits every form is mixc32 */
    if (ran(vindex("ctlself"))) {
        static const char *const cf[] = {"mixc32b", "ctlself", "ctlxb", "ctlcard", "ctlgate",
                                         "ctlmsg",  "ctlx2",   "ctlf3", "ctlf2",  "ctlh2"};
        const int c32 = vindex("mixc32"), self = vindex("ctlself"), xb = vindex("ctlxb"), c32b = vindex("mixc32b");
        int off = 0, nloop = 0;

        for (int i = 0; i < g_n; i++)
            nloop += g_rec[i].loop;
        printf("\nthe FFN mix output into the controller (mixc32's mix; %d loop visits of %d records): flips vs mixc32 on "
               "loop / other visits, vs ref64, router-input err vs ref64 p90\n",
               nloop, g_n);
        for (int i = 0; i < (int)(sizeof cf / sizeof cf[0]); i++) {
            const int v = vindex(cf[i]);

            off += flips_vs_loop(v, c32, k, 0);
            printf("  %-8s vs mixc32 loop %5d other %5d  vs ref64 %5d  err p90 %9.3g\n", cf[i],
                   flips_vs_loop(v, c32, k, 1), flips_vs_loop(v, c32, k, 0), flips(v, k, -1, 0, MAX_POS, 0),
                   quant(v, 3, 0.9));
        }
        printf("  self-checks: ctlself == mixc32 on %d of %d records (%s); ctlxb == mixc32b on %d (%s); the forms == mixc32 "
               "off the loop visits (%d differ: %s)\n",
               g_n - flips_vs(self, c32, k), g_n, flips_vs(self, c32, k) ? "FAIL" : "ok", g_n - flips_vs(xb, c32b, k),
               flips_vs(xb, c32b, k) ? "FAIL" : "ok", off, off ? "FAIL" : "ok");
        bad += flips_vs(self, c32, k) + flips_vs(xb, c32b, k) + off;
    }

    /* build 20: the attention side's q / k / v inputs under a card form (kind 8), mixc32's FFN after them */
    if (ran(vindex("aself"))) {
        static const char *const af[] = {"aself", "acard", "acard-q", "acard-k", "acard-v", "axb",
                                         "amsg",  "af3",   "agate",   "ax2",     "ah2"};
        static const char *const off0[] = {"amsg", "af3", "agate"};
        const int c32 = vindex("mixc32"), self = vindex("aself"), card = vindex("acard"), xb = vindex("axb");
        int nloop = 0, moved = 0, off = 0;

        for (int i = 0; i < g_n; i++) {
            const record *R = &g_rec[i];

            nloop += R->loop;
            moved += R->rec[self][2] != 0.0f || R->rec[self][3] != 0.0f || R->rec[self][4] != 0.0f;
            if (R->loop)
                continue;
            off += !same_set(R->ids[card], R->ids[xb], k) ||
                   memcmp(&R->rec[card][2], &R->rec[xb][2], 4 * sizeof(float));
            for (int j = 0; j < 3; j++)
                off += !same_set(R->ids[vindex(off0[j])], R->ids[self], k) ||
                       memcmp(&R->rec[vindex(off0[j])][2], &R->rec[self][2], 4 * sizeof(float));
        }
        printf("\nthe attention side's controllers (q / k / v inputs under a card form, the fp64 attention, "
               "mixc32's FFN; %d loop visits of %d records): flips vs mixc32 on loop / other visits, vs ref64, "
               "router-input err vs ref64 p90, elements a record unequal to the trajectory's (mean: q role, k, v)\n",
               nloop, g_n);
        for (int i = 0; i < (int)(sizeof af / sizeof af[0]); i++) {
            const int v = vindex(af[i]);
            double mn;
            const double eq = mean_rec(v, 2, &mn), ek = mean_rec(v, 3, &mn), ev = mean_rec(v, 4, &mn);

            printf("  %-8s vs mixc32 loop %5d other %5d  vs ref64 %5d  err p90 %9.3g  moved %8.1f %7.1f %7.1f\n", af[i],
                   flips_vs_loop(v, c32, k, 1), flips_vs_loop(v, c32, k, 0), flips(v, k, -1, 0, MAX_POS, 0),
                   quant(v, 3, 0.9), eq, ek, ev);
        }
        printf("  self-checks: aself == mixc32 on %d of %d records (%s); aself recomputes the trajectory (%d records "
               "differ: %s); off the loop visits acard == axb and amsg / af3 / agate == aself (%d differ: %s)\n",
               g_n - flips_vs(self, c32, k), g_n, flips_vs(self, c32, k) ? "FAIL" : "ok", moved, moved ? "FAIL" : "ok",
               off, off ? "FAIL" : "ok");
        bad += flips_vs(self, c32, k) + moved + off;
    }

    printf("\nflips by stored layer (records, ensemble max, nodense, card, fix):\n");
    for (int l = 0; l < nlayers && l < MAX_LAYERS; l++) {
        int em = 0;
        const int c = count(l, 0, MAX_POS, 0);

        if (!c)
            continue;
        for (int i = 0; i < 9; i++) {
            const int f = flips(ord[i], k, l, 0, MAX_POS, 0);
            em = f > em ? f : em;
        }
        printf("  layer %2d  %5d  %4d  %4d  %4d  %4d\n", l, c, em, flips(nodense, k, l, 0, MAX_POS, 0),
               flips(card, k, l, 0, MAX_POS, 0), flips(vindex("fix"), k, l, 0, MAX_POS, 0));
    }
    printf("\nflips by position (records, ensemble max, nodense, card, fix):\n");
    for (int p0 = 0; p0 <= maxpos; p0 += 16) {
        int em = 0;

        for (int i = 0; i < 9; i++) {
            const int f = flips(ord[i], k, -1, p0, p0 + 15, 0);
            em = f > em ? f : em;
        }
        printf("  pos %2d-%2d  %5d  %4d  %4d  %4d  %4d\n", p0, p0 + 15, count(-1, p0, p0 + 15, 0), em,
               flips(nodense, k, -1, p0, p0 + 15, 0), flips(card, k, -1, p0, p0 + 15, 0),
               flips(vindex("fix"), k, -1, p0, p0 + 15, 0));
    }
    return bad ? 1 : 0;
}
