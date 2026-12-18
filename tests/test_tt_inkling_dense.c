/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_tt_inkling_dense.c
 * @brief Inkling-2-Mini on p150, on the card: the resident `rtriad_bf16` triad over the release FTTW's
 *   BF16 dense weights (pn_tt_device_place_artifact, the MoE block's entries deferred; pn_tt_matvec).
 *
 * Weights, one of each shape class: blk.0.attn_q (2304 -> 3072), blk.5.attn_k_conv_proj (2304 -> 32, N padded),
 * blk.6.loop_q_ctrl_down (4608 -> 64), blk.6.loop_q_ctrl_gain (64 -> 2304, Kt 2), blk.23.attn_output
 * (3072 -> 2304) and output.weight (2304 -> 201,024). 3 rounds of seeded x in [-1, 1]. Dense weights with Kt < 8
 * stay on the host (pn_tt_device_set_dense_min_kt, as inkling2_tt.c): ctrl_gain must NOT be resident.
 * GATES
 *   - vs fp64 over the same bf16(x) and the FTTW's own tiles: PCC at least the bf16 floor's (the fp64 result
 *     rounded to bf16) minus 1e-6, per weight over the rounds (the plan's gate). The count past one bf16 ulp +
 *     1e-6 of the row max is reported, not gated: the card's accumulation sits about 1e-4 of the row max off;
 *   - `--compare A.bin`: the outputs BYTE-IDENTICAL to a saved run (the runner: other member counts, a repeat),
 *     or, with `--expect-differ`, NOT identical and past the CPU bar somewhere (a red: exit 0 only then).
 * Usage (USE_TT=1, a card): PN_FTTW_ORACLE=<fttw> test_tt_inkling_dense META.gguf --save A.bin
 *                           ... --compare A.bin [--expect-differ]
 * @status New 2026-12-16; 2026-12-18 gated on PCC at the bf16 floor.
 * @issues None
 * @todo None
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef USE_TT

int main(void)
{
    fprintf(stderr, "test_tt_inkling_dense: built without USE_TT — nothing to do\n");
    return 0;
}

#else

#include "../src/accel/tt/pn_tt_device.h"
#include "../src/accel/tt/pn_tt_device_internal.h"
#include "../src/accel/tt/pn_tt_mixw_arm.h"
#include "../src/accel/tt/pn_tt_moe.h"
#include "../src/models/inkling2.h"
#include "../src/formats/gguf_tiled.h"

#define ROUNDS 3

static uint64_t g_rng = 0x2545F4914F6CDD1Dull;

static float uniform(void)
{
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((double)(g_rng >> 11) / 4503599627370496.0 - 1.0);
}

static float bf16_round(float v)
{
    uint32_t b;

    memcpy(&b, &v, sizeof(b));
    b = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;
    memcpy(&v, &b, sizeof(v));
    return v;
}

/* One bf16 ulp at |v| (2^(e - 7)), and the smallest normal's for zero. */
static double bf16_ulp(double v)
{
    int e;

    if (v == 0.0)
        return ldexp(1.0, -133);
    frexp(fabs(v), &e);
    return ldexp(1.0, e - 8);
}

/* The fp64 reference over the FTTW's own tiles: each tile column decoded (pn_tiled_decode_column), dotted in double
 * with the same bf16(x). 0, or -1 when the weight is not a tiled type. */
static int ref64(const pn_qweight *q, const float *x, double *out)
{
    float *panel = malloc((size_t)PN_TILED_DIM * (size_t)q->cols * sizeof(float));
    float *scratch = malloc((size_t)PN_TILED_DIM * (size_t)q->cols * sizeof(float));
    int rc = panel && scratch ? 0 : -1;

    for (int nt = 0; rc == 0 && nt * PN_TILED_DIM < q->rows; nt++) {
        const int r0 = nt * PN_TILED_DIM, valid = q->rows - r0 < PN_TILED_DIM ? q->rows - r0 : PN_TILED_DIM;

        if (pn_tiled_decode_column(q->type, (const unsigned char *)q->data + (size_t)r0 * q->row_stride, q->cols,
                                   panel, scratch) != 0) {
            rc = -1;
            break;
        }
        for (int i = 0; i < valid; i++) {
            double sum = 0.0;

            for (int k = 0; k < q->cols; k++)
                sum += (double)panel[(size_t)i * (size_t)q->cols + (size_t)k] * (double)x[k];
            out[r0 + i] = sum;
        }
    }
    free(panel);
    free(scratch);
    return rc;
}

/* Running sums for a Pearson correlation of a against b. */
typedef struct {
    double n, a, b, aa, bb, ab;
} pcc_sums;

static void pcc_add(pcc_sums *s, double a, double b)
{
    s->n += 1.0, s->a += a, s->b += b, s->aa += a * a, s->bb += b * b, s->ab += a * b;
}

static double pcc_of(const pcc_sums *s)
{
    const double cov = s->ab - s->a * s->b / s->n, va = s->aa - s->a * s->a / s->n, vb = s->bb - s->b * s->b / s->n;

    return va > 0.0 && vb > 0.0 ? cov / sqrt(va * vb) : 0.0;
}

int main(int argc, char **argv)
{
    static const struct {
        const char *name;
        int layer; /* -1: the head */
    } k_weights[] = { { "blk.0.attn_q.weight", 0 },          { "blk.5.attn_k_conv_proj.weight", 5 },
                      { "blk.6.loop_q_ctrl_down.weight", 6 }, { "blk.6.loop_q_ctrl_gain.weight", 6 },
                      { "blk.23.attn_output.weight", 23 },    { "output.weight", -1 } };
    const char *save = NULL, *compare = NULL, *fttw = getenv("PN_FTTW_ORACLE");
    int expect_differ = 0, bad = 0, missed = 0, pcc_failed = 0, rc = 1;
    pn_ik_model *m;
    pn_tt_device *device = NULL;
    FILE *out = NULL, *ref = NULL;
    long differ = 0, values = 0;

    for (int a = 2; a < argc; a++) {
        if (a + 1 < argc && strcmp(argv[a], "--save") == 0)
            save = argv[++a];
        else if (a + 1 < argc && strcmp(argv[a], "--compare") == 0)
            compare = argv[++a];
        else if (strcmp(argv[a], "--expect-differ") == 0)
            expect_differ = 1;
        else
            argc = 0;
    }
    if (argc < 2 || !fttw || (!save && !compare)) {
        fprintf(stderr, "usage: PN_FTTW_ORACLE=<fttw> %s META.gguf --save A.bin | --compare A.bin "
                        "[--expect-differ]\n", argv[0]);
        return 2;
    }
    if (!(m = pn_ik_model_load(argv[1])))
        return 1;
    setenv(PN_TT_BF16_RESIDENT_ENV, "1", 1); /* this test IS the rtriad_bf16 card proof */
    if (pn_tt_device_open(0, &device) != 0 || !device)
        return 1;
    pn_tt_moe_defer_weights(device, true);
    pn_tt_device_set_dense_min_kt(device, 8u);
    if (pn_tt_device_load_artifact(device, fttw) != 0) {
        printf("FAIL dense load (no rtriad_bf16 residency?)\n");
        goto done;
    }
    printf("     activation in DRAM bank %u, result in bank %u\n", device->activation.logical_bank,
           device->result.logical_bank);
    if ((save && !(out = fopen(save, "wb"))) || (compare && !(ref = fopen(compare, "rb"))))
        goto done;
    for (size_t i = 0; i < sizeof(k_weights) / sizeof(k_weights[0]); i++) {
        const pn_qweight *q = NULL;
        pn_tt_weight w;
        const pn_ik_layer *L = k_weights[i].layer >= 0 ? &m->layers[k_weights[i].layer] : NULL;
        float *x, *xb, *y, *yref, *yold;
        double *y64 = NULL;
        pcc_sums card = { 0 }, floor16 = { 0 };
        int no_ref = 0;
        long miss = 0;
        double worst = 0.0;

        if (!L)
            q = &m->output;
        else if (strstr(k_weights[i].name, "attn_q."))
            q = &L->wq;
        else if (strstr(k_weights[i].name, "k_conv_proj"))
            q = &L->wk_dyn;
        else if (strstr(k_weights[i].name, "ctrl_down"))
            q = &L->ctrl_down[0];
        else if (strstr(k_weights[i].name, "ctrl_gain"))
            q = &L->ctrl_gain[0];
        else
            q = &L->wo;
        if (q->cols / 32 < 8) { /* held on the host: resident would be the defect */
            const int resident = pn_tt_device_find_weight(device, k_weights[i].name, &w) == 0;

            printf("%s %s: Kt %d %s\n", resident ? "FAIL" : "ok  ", k_weights[i].name, q->cols / 32,
                   resident ? "is resident (min Kt 8 not applied)" : "kept on the host");
            bad |= resident;
            continue;
        }
        if (pn_tt_device_find_weight(device, k_weights[i].name, &w) != 0 || (int)w.in_features != q->cols) {
            printf("FAIL %s not resident with the model's shape\n", k_weights[i].name);
            bad = 1;
            continue;
        }
        x = malloc((size_t)q->cols * sizeof(float));
        xb = malloc((size_t)q->cols * sizeof(float));
        y = malloc((size_t)w.out_features * sizeof(float));
        yref = malloc((size_t)q->rows * sizeof(float));
        yold = malloc((size_t)q->rows * sizeof(float));
        y64 = malloc((size_t)q->rows * sizeof(double));
        if (!x || !xb || !y || !yref || !yold)
            goto done;
        for (int r = 0; r < ROUNDS; r++) {
            double ymax = 0.0;

            for (int k = 0; k < q->cols; k++)
                xb[k] = bf16_round(x[k] = uniform());
            if (pn_tt_matvec(device, &w, x, y) != 0) {
                printf("FAIL %s round %d: the card matvec failed\n", k_weights[i].name, r);
                bad = 1;
                miss = -1;
                break;
            }
            pn_qmv(q, xb, yref);
            if (!y64 || ref64(q, xb, y64) != 0) {
                no_ref = 1;
            } else {
                for (int o = 0; o < q->rows; o++) {
                    pcc_add(&card, (double)y[o], y64[o]);
                    pcc_add(&floor16, (double)bf16_round((float)y64[o]), y64[o]);
                }
            }
            for (int o = 0; o < q->rows; o++)
                ymax = fmax(ymax, fabs(yref[o]));
            for (int o = 0; o < q->rows; o++) {
                const double d = fabs((double)y[o] - yref[o]), bar = bf16_ulp(yref[o]) + 1e-6 * ymax;

                miss += d > bar;
                worst = fmax(worst, d / bar);
            }
            if (out)
                fwrite(y, sizeof(float), (size_t)q->rows, out);
            if (ref) {
                if (fread(yold, sizeof(float), (size_t)q->rows, ref) != (size_t)q->rows) {
                    printf("FAIL the saved run is short\n");
                    bad = 1;
                    break;
                }
                for (int o = 0; o < q->rows; o++)
                    differ += memcmp(&y[o], &yold[o], sizeof(float)) != 0;
            }
            values += q->rows;
        }
        if (miss < 0) { /* the card failed: stop before a second descriptor meets a stuck core */
            free(x), free(xb), free(y), free(yref), free(yold);
            break;
        }
        {
            const double pc = pcc_of(&card), pf = pcc_of(&floor16);
            const int ok = !no_ref && pc >= pf - 1e-6;

            printf("%s %s: [%d x %d], %d rounds, PCC vs fp64 %.9f (bf16 floor %.9f)%s; %ld outputs past the 1-ulp bar "
                   "(worst %.3f of it, information)\n",
                   ok ? "ok  " : "FAIL", k_weights[i].name, q->rows, q->cols, ROUNDS, pc, pf,
                   no_ref ? ", no fp64 reference" : "", miss, worst);
            pcc_failed |= !ok;
        }
        missed |= miss != 0;
        free(x), free(xb), free(y), free(yref), free(yold), free(y64);
    }
    if (ref) {
        const int same = differ == 0;

        printf("%s compare: %ld of %ld outputs differ from %s%s\n", same != expect_differ ? "ok  " : "FAIL", differ,
               values, compare, expect_differ ? " (a red: must differ)" : "");
        bad |= same == expect_differ;
    }
    /* a red must differ from the green run AND miss the CPU bar somewhere */
    rc = expect_differ ? bad || !missed : bad || pcc_failed;
    printf("%s\n", rc ? "SOME CHECKS FAILED" : "ALL CHECKS PASSED");
done:
    if (out)
        fclose(out);
    if (ref)
        fclose(ref);
    pn_tt_device_close(device);
    pn_ik_model_free(m);
    return rc;
}

#endif /* USE_TT */
