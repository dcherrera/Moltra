/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * The attention side's controllers under a card form (inkling2_ctlattn.h, the shadow's kind-8 variants, build 20) on
 * the tiny inkling2_loop model.
 * Direct: pn_ik_control_form_at on controller 3 with the FFN norm == pn_ik_control_form, bit for bit; on controllers
 * 0-2 at form 0 within 1e-5 of inkling2_forward.c control() then the role's norm, written out here (bit for bit
 * only without fast-math: the shadow's aself check below compares the library's own two copies).
 * Shadow, a CPU-only floor run (moe_bf16, dense_bf16) with --shadow:
 *   - the shadow leaves the trajectory alone: its logits == an unshadowed run's, byte for byte (the cache row and the
 *     conv histories restored);
 *   - aself == mixc32 on every record (set, router-input error bytes) and recomputes every element as the trajectory
 *     did (its three counts 0);
 *   - off the loop visits only the x bits act: acard == axb, and amsg, af3, agate == aself (counts 0);
 *   - acard-q / -k / -v move only their own role (the other two counts 0 on every record, their own > 0 somewhere);
 *   - the card form moves the router input on a loop visit, and axb moves a role off the loop visits.
 * --red: every check is fed its neighbour (aself against acard, acard against aself off the loop visits, a role's own
 * count for the others', the controller's c - 1, the logits against a run with a stale cache row): they must fail.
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

#define DIR "build/test_ik_ctl_attn"
#define GGUF DIR "/tiny.gguf"
#define POSITIONS 10
#define NV PN_IK_PROBE_NV
#define MAXE 256
#define CARD (1u | 4u | 16u | 32u)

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

/* inkling2_forward.c control() then the role's norm, as attn_inputs runs them */
static void control_ref(const pn_ik_layer *L, int c, const float *gamma, int E, float eps, const float *x,
                        const float *msg, float *out) {
    float g[2 * MAXE], d[MAXE], gain[MAXE], forget[MAXE];

    pn_ik_rmsnorm(x, NULL, E, 1e-6f, g);
    pn_ik_rmsnorm(msg, NULL, E, 1e-6f, g + E);
    mv_floor(NULL, &L->ctrl_down[c], g, d);
    mv_floor(NULL, &L->ctrl_gain[c], d, gain);
    mv_floor(NULL, &L->ctrl_forget[c], d, forget);
    for (int i = 0; i < E; i++)
        out[i] = (x[i] - tanhf(forget[i]) * x[i]) + tanhf(gain[i]) * msg[i];
    pn_ik_rmsnorm(out, gamma, E, eps, out);
}

static void direct(const pn_ik_model *m) {
    const int E = m->hp.n_embd, R = m->hp.gate_rank, il = m->hp.core_start;
    const pn_ik_layer *L = &m->layers[il];
    const float *gamma[3] = {m->hp.is_swa[il] ? L->attn_norm : L->q_norm, m->hp.is_swa[il] ? L->attn_norm : L->k_norm,
                             m->hp.is_swa[il] ? L->attn_norm : L->v_norm};
    float x[MAXE], msg[MAXE], a[MAXE], b[MAXE];
    double worst = 0.0;
    char what[160];

    srand(11);
    for (int i = 0; i < E; i++) {
        x[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * (i % 5 == 0 ? 30.0f : 2.0f) + 1e-4f;
        msg[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 3.0f - 2e-5f;
    }
    pn_ik_control_form(L, E, R, m->hp.eps, x, msg, CARD, mv_floor, NULL, a);
    pn_ik_control_form_at(L, g_red ? 2 : 3, L->ffn_norm, E, R, m->hp.eps, x, msg, CARD, mv_floor, NULL, b);
    check(memcmp(a, b, (size_t)E * sizeof(float)) == 0, "controller 3 + FFN norm == pn_ik_control_form, bit for bit");
    for (int c = 0; c < 3; c++) {
        pn_ik_control_form_at(L, c, gamma[c], E, R, m->hp.eps, x, msg, 0, mv_floor, NULL, a);
        control_ref(L, g_red && c > 0 ? c - 1 : c, gamma[c], E, m->hp.eps, x, msg, b);
        for (int i = 0; i < E; i++) /* the library may be built -ffast-math: its copy and this one round apart */
            worst = fmax(worst, fabs((double)a[i] - (double)b[i]) / (1.0 + fabs((double)b[i])));
    }
    snprintf(what, sizeof what, "controllers 0-2 at form 0 within 1e-5 of control() then the role's norm (%.3g)", worst);
    check(worst <= 1e-5, what);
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

/* the same set, router-input error and counts */
static int same_rec(const record *r, int a, int b, int k) {
    return same_set(r->ids[a], r->ids[b], k) && memcmp(&r->rec[a][2], &r->rec[b][2], 4 * sizeof(float)) == 0;
}

/* the tiny forward over POSITIONS tokens, with the shadow to `path` when non-NULL; logits [POSITIONS][vocab] */
static int run(pn_ik_model *m, const char *path, float *logits) {
    pn_ik_state *s = pn_ik_state_new(m, POSITIONS + 1);
    FILE *f = path ? fopen(path, "wb") : NULL;
    int rc = s && (!path || f) ? 0 : -1;

    pn_ik_set_shadow(f);
    for (int p = 0; p < POSITIONS && rc == 0; p++)
        rc = pn_ik_step(m, s, 17 + 23 * p, logits + (size_t)p * (size_t)m->hp.vocab);
    pn_ik_set_shadow(NULL);
    if (f)
        fclose(f);
    pn_ik_state_free(s);
    return rc;
}

static void shadow(pn_ik_model *m) {
    static record r[4096];
    const int k = m->hp.n_expert_used;
    const int c32 = vindex("mixc32"), self = vindex("aself"), card = vindex("acard"), xb = vindex("axb");
    const int role[3] = {vindex("acard-q"), vindex("acard-k"), vindex("acard-v")};
    const int off0[3] = {vindex("amsg"), vindex("af3"), vindex("agate")};
    const size_t nl = (size_t)POSITIONS * (size_t)m->hp.vocab;
    float *with = calloc(nl, sizeof(float)), *plain = calloc(nl, sizeof(float));
    FILE *f;
    int n = 0, rc, eq = 1, off = 1, alone = 1, own[3] = {0, 0, 0}, loops = 0, moved = 0, xmoved = 0, ran = 1, lpos = -1;
    unsigned char seen[64];
    char what[160];

    if (!with || !plain)
        abort();
    rc = run(m, DIR "/cpu.shadow", with);
    rc |= run(m, NULL, plain);
    if (g_red) /* a stale cache row: one later logit moved */
        plain[nl - 1] += 1.0f;
    check(rc == 0, "the shadowed and plain tiny forwards ran");
    check(memcmp(with, plain, nl * sizeof(float)) == 0, "the shadow leaves the trajectory alone (logits, bytes)");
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
        for (int v = self; v <= vindex("ah2"); v++)
            ran &= r[i].ids[v][0] >= 0;
        eq &= same_set(r[i].ids[self], r[i].ids[g_red ? card : c32], k) &&
              memcmp(&r[i].rec[self][5], &r[i].rec[g_red ? card : c32][5], sizeof(float)) == 0;
        eq &= r[i].rec[self][2] == 0.0f && r[i].rec[self][3] == 0.0f && r[i].rec[self][4] == 0.0f;
        if (!loop) {
            off &= same_rec(&r[i], card, g_red ? self : xb, k);
            for (int j = 0; j < 3; j++)
                off &= same_rec(&r[i], off0[j], self, k);
        }
        for (int j = 0; j < 3; j++)
            for (int o = 0; o < 3; o++)
                if (o == j)
                    own[j] |= r[i].rec[role[j]][2 + o] > 0.0f;
                else
                    alone &= r[i].rec[role[j]][2 + (g_red ? j : o)] == 0.0f;
        moved |= loop && memcmp(&r[i].rec[card][5], &r[i].rec[c32][5], sizeof(float)) != 0;
        xmoved |= !loop && r[i].rec[xb][2] + r[i].rec[xb][3] + r[i].rec[xb][4] > 0.0f;
    }
    snprintf(what, sizeof what, "records %d, loop visits %d (> 0), every build-20 form ran", n, loops);
    check(n > 0 && loops > 0 && ran, what);
    check(eq, "aself == mixc32 (router input and set) and recomputes every element as the trajectory, every record");
    check(off, "off the loop visits only the x bits act (acard == axb; amsg, af3, agate == aself)");
    snprintf(what, sizeof what, "acard-q / -k / -v move only their own role (own: %d %d %d)", own[0], own[1], own[2]);
    check(alone && own[0] && own[1] && own[2], what);
    check(moved, "the card form moves the router input on a loop visit");
    check(xmoved, "axb moves a role off the loop visits (the mix's bf16 strip into the norm)");
    free(with), free(plain);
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
