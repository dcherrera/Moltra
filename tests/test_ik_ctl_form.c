/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * pn_ik_control_form (inkling2_ctlform.h) and the shadow's build-19 variants on the tiny inkling2_loop model.
 * Direct, on a core layer's FFN controller with random rows (the matvecs with bf16 operands, as the floor):
 *   - a format bit equals form 0 on the rounded input (x bf16, x hi + lo, the message likewise), bit for bit;
 *   - hi + lo is within 2^-16 of every element and its output >= 16x nearer form 0 than bf16's;
 *   - the norms on the hi pieces and the card's gates each move the output; form 0 is within 1e-4 of an fp64
 *     controller on the same matvec values; x and msg at hi + lo >= 16x nearer form 0 than at bf16; the two-piece
 *     fused form (ctlf2) nearer form 0 than the card's.
 * Shadow, a CPU-only floor run (moe_bf16) with --shadow: ctlself's router input == mixc32's and ctlxb's == mixc32b's
 * on every record (bytes of the error slot, sets too); off the loop visits every form == mixc32; the loop visits exist
 * and the card form moves the router input on one of them.
 * --red: the checks are fed the neighbouring form (x bf16 for hi / lo, form 0 for the gates, mixc32b for mixc32):
 * they must fail.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../src/models/inkling2.h"
#include "../src/models/inkling2_attnprobe.h"
#include "../src/models/inkling2_ctlform.h"
#include "inkling2_tiny.h"

#define DIR "build/test_ik_ctl_form"
#define GGUF DIR "/tiny.gguf"
#define POSITIONS 10
#define NV PN_IK_PROBE_NV
#define MAXE 256

static int g_checks, g_fails, g_red;

static void check(int ok, const char *what) {
    g_checks++;
    if (!ok)
        g_fails++;
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
}

/* the floor's dense matvec: bf16 operands and output */
static void mv_floor(void *user, const pn_qweight *w, const float *x, float *y) {
    float xb[MAXE];

    (void)user;
    for (int i = 0; i < w->cols; i++)
        xb[i] = pn_ik_cf_bf16(x[i]);
    pn_qmv(w, xb, y);
    for (int i = 0; i < w->rows; i++)
        y[i] = pn_ik_cf_bf16(y[i]);
}

/* form 0's arithmetic in double on the matvec values the fp32 form computes (the same bf16 operands) */
static void control_f64(const pn_ik_layer *L, int E, int R, float eps, const float *x, const float *msg, float *out) {
    float g[2 * MAXE], d[MAXE], gain[MAXE], forget[MAXE];
    double c[MAXE], ss = 0.0;

    pn_ik_rmsnorm(x, NULL, E, 1e-6f, g);
    pn_ik_rmsnorm(msg, NULL, E, 1e-6f, g + E);
    mv_floor(NULL, &L->ctrl_down[3], g, d);
    mv_floor(NULL, &L->ctrl_gain[3], d, gain);
    mv_floor(NULL, &L->ctrl_forget[3], d, forget);
    (void)R;
    for (int i = 0; i < E; i++) {
        c[i] = (1.0 - tanh((double)forget[i])) * (double)x[i] + tanh((double)gain[i]) * (double)msg[i];
        ss += c[i] * c[i];
    }
    for (int i = 0; i < E; i++)
        out[i] = (float)(c[i] / sqrt(ss / E + (double)eps) * (double)L->ffn_norm[i]);
}

static double mean_abs(const float *a, const float *b, int n) {
    double s = 0.0;

    for (int i = 0; i < n; i++)
        s += fabs((double)a[i] - (double)b[i]);
    return s / n;
}

static int identical(const float *a, const float *b, int n) {
    return memcmp(a, b, (size_t)n * sizeof(float)) == 0;
}

static void direct(const pn_ik_model *m) {
    const int E = m->hp.n_embd, R = m->hp.gate_rank, il = m->hp.core_start;
    const pn_ik_layer *L = &m->layers[il];
    const float eps = m->hp.eps;
    float x[MAXE], msg[MAXE], xr[MAXE], mr[MAXE], f0[MAXE], f[MAXE], ref[MAXE], hl[MAXE], bf[MAXE], c2[MAXE], cc[MAXE];
    double worst = 0.0;
    int within = 1;
    char what[200];

    srand(7);
    for (int i = 0; i < E; i++) { /* rows with no exact bf16 value, a few large */
        x[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * (i % 7 == 0 ? 40.0f : 3.0f) + 1e-4f;
        msg[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 2.0f - 3e-5f;
    }
    pn_ik_control_form(L, E, R, eps, x, msg, 0, mv_floor, NULL, f0);
    for (int b = 0; b < 4; b++) { /* x bf16, x hi / lo, msg bf16, msg hi / lo */
        const unsigned bit = 1u << b, fmt = b & 1 ? PN_IK_CF_X_HL : PN_IK_CF_X_BF16;
        const unsigned feed = g_red && fmt == PN_IK_CF_X_HL ? PN_IK_CF_X_BF16 : fmt;

        for (int i = 0; i < E; i++)
            xr[i] = b < 2 ? pn_ik_cf_piece(x[i], feed) : x[i], mr[i] = b < 2 ? msg[i] : pn_ik_cf_piece(msg[i], feed);
        pn_ik_control_form(L, E, R, eps, x, msg, bit, mv_floor, NULL, f);
        pn_ik_control_form(L, E, R, eps, xr, mr, 0, mv_floor, NULL, ref);
        snprintf(what, sizeof what, "form %u == form 0 on the input at that format, bit for bit", bit);
        check(identical(f, ref, E), what);
        if (bit == PN_IK_CF_X_HL)
            memcpy(hl, f, sizeof hl);
        if (bit == PN_IK_CF_X_BF16)
            memcpy(bf, f, sizeof bf);
    }
    for (int i = 0; i < E; i++) {
        const float p = pn_ik_cf_piece(x[i], g_red ? PN_IK_CF_X_BF16 : PN_IK_CF_X_HL);

        within &= fabsf(p - x[i]) <= ldexpf(fabsf(x[i]), -16);
    }
    check(within, "hi + lo within 2^-16 of every element");
    snprintf(what, sizeof what, "x hi / lo %.3g vs x bf16 %.3g from form 0 (>= 16x nearer)", mean_abs(hl, f0, E),
             mean_abs(bf, f0, E));
    check(mean_abs(hl, f0, E) * 16.0 <= mean_abs(bf, f0, E), what);
    pn_ik_control_form(L, E, R, eps, x, msg, PN_IK_CF_NORM_HI, mv_floor, NULL, f);
    check(!identical(f, f0, E), "the norms on the hi pieces move the output");
    pn_ik_control_form(L, E, R, eps, x, msg, g_red ? 0u : PN_IK_CF_GATES, mv_floor, NULL, f);
    check(!identical(f, f0, E), "the card's gates (packed bf16) move the output");
    control_f64(L, E, R, eps, x, msg, ref);
    for (int i = 0; i < E; i++)
        worst = fmax(worst, fabs((double)f0[i] - (double)ref[i]) / (1.0 + fabs((double)ref[i])));
    snprintf(what, sizeof what, "form 0 within 1e-4 of the fp64 controller (%.3g)", worst);
    check(worst <= 1e-4, what);
    pn_ik_control_form(L, E, R, eps, x, msg, PN_IK_CF_X_HL | PN_IK_CF_M_HL, mv_floor, NULL, c2);
    pn_ik_control_form(L, E, R, eps, x, msg, g_red ? PN_IK_CF_X_HL | PN_IK_CF_M_HL : PN_IK_CF_X_BF16 | PN_IK_CF_M_BF16,
                       mv_floor, NULL, cc);
    snprintf(what, sizeof what, "x and msg hi / lo %.3g vs bf16 %.3g from form 0 (>= 16x nearer)", mean_abs(c2, f0, E),
             mean_abs(cc, f0, E));
    check(mean_abs(c2, f0, E) * 16.0 <= mean_abs(cc, f0, E), what);
    pn_ik_control_form(L, E, R, eps, x, msg, PN_IK_CF_X_HL | PN_IK_CF_M_HL | PN_IK_CF_NORM_HI, mv_floor, NULL, c2);
    pn_ik_control_form(L, E, R, eps, x, msg,
                       g_red ? PN_IK_CF_X_HL | PN_IK_CF_M_HL | PN_IK_CF_NORM_HI
                             : PN_IK_CF_X_BF16 | PN_IK_CF_M_BF16 | PN_IK_CF_NORM_HI | PN_IK_CF_GATES,
                       mv_floor, NULL, cc);
    snprintf(what, sizeof what, "ctlf2's form %.3g vs ctlcard's %.3g from form 0 (nearer)", mean_abs(c2, f0, E),
             mean_abs(cc, f0, E));
    check(mean_abs(c2, f0, E) < mean_abs(cc, f0, E), what);
}

typedef struct {
    int32_t head[4];
    int16_t ids[NV][16];
    float rec[NV][7];
} record;

static int vindex(const char *name) {
    for (int v = 0; v < NV; v++)
        if (strcmp(pn_ik_probe_variants[v].name, name) == 0)
            return v;
    abort();
}

static int same_set(const int16_t *a, const int16_t *b, int k) {
    for (int t = 0; t < k; t++) {
        int in = 0;

        for (int u = 0; u < k; u++)
            in |= a[t] == b[u];
        if (!in)
            return 0;
    }
    return 1;
}

static void shadow(pn_ik_model *m) {
    static record r[4096];
    const int k = m->hp.n_expert_used;
    const int c32 = vindex("mixc32"), c32b = vindex("mixc32b"), self = vindex("ctlself"), xb = vindex("ctlxb");
    const int card = vindex("ctlcard"), want = g_red ? c32b : c32;
    pn_ik_state *s = pn_ik_state_new(m, POSITIONS + 1);
    float *logits = calloc((size_t)m->hp.vocab, sizeof(float));
    FILE *f = fopen(DIR "/cpu.shadow", "wb");
    int n = 0, rc = s && f && logits ? 0 : -1, eq = 1, off = 1, loops = 0, moved = 0, ran = 1, lpos = -1;
    unsigned char seen[64];
    char what[160];

    pn_ik_set_shadow(f);
    for (int p = 0; p < POSITIONS && rc == 0; p++)
        rc = pn_ik_step(m, s, 17 + 23 * p, logits);
    pn_ik_set_shadow(NULL);
    if (f)
        fclose(f);
    pn_ik_state_free(s);
    free(logits);
    check(rc == 0, "the shadowed tiny forward ran");
    f = fopen(DIR "/cpu.shadow", "rb");
    while (f && n < 4096 && fread(r[n].head, sizeof r[n].head, 1, f) == 1) {
        for (int v = 0; v < NV; v++)
            if (fread(r[n].ids[v], sizeof(int16_t), (size_t)k, f) != (size_t)k ||
                fread(r[n].rec[v], sizeof(float), 7, f) != 7)
                break;
        n++;
    }
    if (f)
        fclose(f);
    for (int i = 0; i < n; i++) {
        int loop;

        if (r[i].head[0] != lpos)
            memset(seen, 0, sizeof seen), lpos = r[i].head[0];
        loop = seen[r[i].head[2] & 63], seen[r[i].head[2] & 63] = 1;
        loops += loop;
        for (int v = vindex("ctlself"); v <= vindex("ctlh2"); v++) {
            ran &= r[i].ids[v][0] >= 0;
            if (!loop)
                off &= same_set(r[i].ids[v], r[i].ids[c32], k) && r[i].rec[v][5] == r[i].rec[c32][5];
        }
        eq &= same_set(r[i].ids[self], r[i].ids[want], k) && memcmp(&r[i].rec[self][5], &r[i].rec[want][5], 4) == 0;
        /* off the loop visits mixc32b packs the normed output (the router's own rounding: same set, other error) */
        eq &= same_set(r[i].ids[xb], r[i].ids[c32b], k) && (!loop || memcmp(&r[i].rec[xb][5], &r[i].rec[c32b][5], 4) == 0);
        moved |= loop && r[i].rec[card][5] != r[i].rec[c32][5];
    }
    snprintf(what, sizeof what, "records %d, loop visits %d (> 0), every build-19 form ran", n, loops);
    check(n > 0 && loops > 0 && ran, what);
    check(eq, "ctlself == mixc32 and ctlxb == mixc32b (router input and set) on every record");
    check(off, "off the loop visits every form == mixc32");
    check(moved, "the card form moves the router input on a loop visit");
}

int main(int argc, char **argv) {
    pn_ik_model *m;

    g_red = argc > 1 && strcmp(argv[1], "--red") == 0;
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    if (inkling2_tiny_write(GGUF, 0) != 0 || !(m = pn_ik_model_load(GGUF)))
        return fprintf(stderr, "the tiny model did not load\n"), 1;
    if (m->hp.n_embd > MAXE || m->hp.gate_rank > MAXE)
        return fprintf(stderr, "the tiny model is wider than the test's buffers\n"), 1;
    m->moe_bf16 = 1, m->dense_bf16 = 1; /* the floor the shadow runs on */
    direct(m);
    shadow(m);
    printf("%s: %d checks, %d failed%s\n", g_fails ? "FAIL" : "PASS", g_checks, g_fails, g_red ? " (red)" : "");
    pn_ik_model_free(m);
    return g_fails ? 1 : 0;
}
