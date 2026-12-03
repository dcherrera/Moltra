/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_spec_rule_grammar.c
 * @brief Gate for true speculative sampling under a grammar mask: the tokens a speculative
 *        decoder emits under the mask are distributed exactly as plain constrained decoding's.
 *
 * @status Complete. CPU-only — no card, no model.
 * @issues None
 * @todo None
 *
 * A stateful toy grammar over a 1024-token vocabulary (token i has text "t%04d"; the mask is
 * always active; i is allowed after j when i % 3 != j % 3 and i % 5 != 0), random top-64
 * target rows and draft-head rows sharing their top 8 and ~3/4 of the rest. Two positions,
 * at Argus's 1.0 / 20 / 0.95 and a flatter 1.2 / 20 / 1.0, are decoded by the
 * PRODUCTION pieces the serve wires together: the walk stepped through the drafts
 * (gsc_draft_begin / gsc_draft_step), q drawn masked (pn_spec_sample_draft_masked), drafts
 * cut where the grammar refuses them (gsc_truncate_drafts), rows chosen through gsc_choose
 * with the serve's masked pick (shortlist → pn_spec_rule_choose_final_row, else the plain
 * constrained draw), cycles of up to two drafts until two tokens are out. The emitted
 * (t0, t1) histogram over M rounds is checked against the analytic joint of plain
 * constrained decoding (chi-square), and nothing may leave the grammar.
 * Also: the masked p the rule uses (shortlist-rewritten row → pn_sampler_row_final_probs)
 * equals the hand-masked distribution and the plain constrained sampler's own draws.
 * Reds (PN_TT_RED, each must FAIL): `spec_q_unmasked` (q keeps refused pairs: a drawn draft
 * is cut by its value) and `gspec_draft_unstepped` (the walk is not stepped through the
 * drafts: draft 1 is masked with the wrong set).
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/core/engine.h"
#include "../src/core/spec_sampling_chooser.h"
#include "../src/serve/grammar_spec_chooser.h"

#define NV 1024
#define N 64
#define M 60000

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static uint32_t xr(void)
{
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)g_rng;
}
static float xf(void) { return (float)(xr() & 0xFFFFFF) / 16777216.0f; }
static float xn(void)
{
    float u = xf() + 1e-7f, v = xf();
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}

/* ---- the toy grammar ------------------------------------------------------------------- */
typedef struct { int last; } toy_state;
static char g_text[NV][8];

/* Texts are "t%04d": a shorter text is a prefix the sampler screens (its 1- and 2-byte prefix
 * verdicts), always allowed, so a refused prefix never takes whole tokens with it. */
static int toy_id(const char *text) { return atoi(text + 1); }
static int toy_ok(int last, int id) { return id % 3 != last % 3 && id % 5 != 0; }
static int toy_text_ok(int last, const char *t) { return strlen(t) < 5 || toy_ok(last, toy_id(t)); }
static const char *toy_text(void *user, uint32_t id)
{
    (void)user;
    return id < NV ? g_text[id] : NULL;
}
static int toy_allowed_hook(void *st, const char *t)
{
    return toy_text_ok(((toy_state *)st)->last, t);
}
static void toy_copy(void *d, const void *s) { *(toy_state *)d = *(const toy_state *)s; }
static bool toy_allowed(const void *st, const char *t)
{
    return toy_text_ok(((const toy_state *)st)->last, t);
}
static void toy_advance(void *st, const char *t) { ((toy_state *)st)->last = toy_id(t); }
static bool toy_active(const void *st) { (void)st; return true; }
static bool toy_complete(const void *st) { (void)st; return false; }
static const gsc_grammar_ops TOY_OPS = {
    toy_copy, toy_allowed, toy_advance, toy_active, toy_complete,
};
static const char *gsc_text(void *ctx, uint32_t id) { return toy_text(ctx, id); }
static int already_dense(void *ctx, float *row, int n) { (void)ctx; (void)row; (void)n; return 0; }

static pn_tool_grammar_hook toy_hook(toy_state *st)
{
    pn_tool_grammar_hook h;

    memset(&h, 0, sizeof(h));
    h.st = st;
    h.token_text = toy_text;
    h.allowed = toy_allowed_hook;   /* masks only: the caller steps the walk (as the serve) */
    h.active = 1;
    h.n_vocab = NV;
    return h;
}

/* ---- rows ------------------------------------------------------------------------------ */
typedef struct { uint32_t ids[N]; float vals[N]; } pairs;

static void make_target(pairs *t)
{
    int i, j;

    for (i = 0; i < N; i++) {
        uint32_t id;
        do { id = xr() % NV; for (j = 0; j < i && t->ids[j] != id; j++); } while (j < i);
        t->ids[i] = id;
        t->vals[i] = 14.0f - 2.2f * powf((float)i, 0.55f) + 0.6f * xn();
    }
}

static void make_draft(const pairs *t, pairs *d)
{
    int i, j;

    for (i = 0; i < N; i++) {
        if (i < 8 || xr() % 4) {   /* the head's top shares the target's, as a trained head */
            d->ids[i] = t->ids[i];
            d->vals[i] = t->vals[i] + 0.9f * xn();
        } else {
            uint32_t id;
            do { id = xr() % NV; for (j = 0; j < N && t->ids[j] != id; j++); } while (j < N);
            d->ids[i] = id;
            d->vals[i] = t->vals[i] - 1.0f + 0.9f * xn();
        }
    }
}

/* The reference sampler's row: dense (every token finite, far below the pairs), so the plain
 * constrained draw scans the whole vocabulary on its own, not the shortlist the rule uses. */
static void dense_row_of(float *row, const pairs *p)
{
    int i;

    for (i = 0; i < NV; i++) row[i] = -1.0e4f;
    for (i = 0; i < N; i++) row[p->ids[i]] = p->vals[i];
}

static void row_of(float *row, const pairs *p)
{
    const uint32_t neg_inf_bits = 0xff800000u;
    float neg_inf;
    int i;

    memcpy(&neg_inf, &neg_inf_bits, sizeof(neg_inf));
    for (i = 0; i < NV; i++) row[i] = neg_inf;
    for (i = 0; i < N; i++) row[p->ids[i]] = p->vals[i];
}

/* Plain constrained decoding's distribution at a position, by hand: the row masked for the
 * state (refused tokens -inf), then the sampler's tail with no repeat penalty. */
static int masked_p(const pairs *t, int last, const pn_sampling_params *base, int *ids,
                    float *probs)
{
    static float row[NV];
    const uint32_t neg_inf_bits = 0xff800000u;
    pn_sampling_params p = *base;
    float neg_inf;
    int i;

    memcpy(&neg_inf, &neg_inf_bits, sizeof(neg_inf));
    row_of(row, t);
    for (i = 0; i < N; i++)
        if (!toy_ok(last, (int)t->ids[i])) row[t->ids[i]] = neg_inf;
    p.tool_grammar = NULL;
    p.repeat_penalty = 1.0f;
    return pn_sampler_row_final_probs(row, NV, &p, NULL, 0, false, ids, probs, N);
}

static float prob_of(const int *ids, const float *probs, int S, uint32_t tok)
{
    for (int i = 0; i < S; i++) if ((uint32_t)ids[i] == tok) return probs[i];
    return 0.0f;
}

/* ---- the speculative decoder (the serve's sg_spec_cycle_tt + sg_gs_masked_pick) --------- */
typedef struct {
    pn_spec_sample_ctx c;
    gsc_chooser g;
    toy_state walk, live;
    float dense[NV];
    unsigned long masked_rows_rule, masked_rows_plain;
} sim;

static uint32_t sim_masked(void *ctx, void *walk, int row, const uint32_t *index,
                           const float *value, uint32_t count)
{
    sim *s = (sim *)ctx;
    pn_tool_grammar_hook hook = toy_hook((toy_state *)walk);
    pn_sampling_params params = *s->c.params;
    pairs p;
    uint32_t token;
    const bool rule_row = s->c.q && row < s->c.n_q;
    bool decided = false;

    memcpy(p.ids, index, count * sizeof(uint32_t));
    memcpy(p.vals, value, count * sizeof(float));
    row_of(s->dense, &p);
    params.tool_grammar = &hook;
    params.repeat_penalty = 1.0f;
    params.dense_row = already_dense;
    if (row > 0 || rule_row) {
        decided = pn_sampler_grammar_shortlist(s->dense, NV, &params, s->c.recent,
                                               s->c.n_recent) != 0;
        if (!decided && row > 0)
            return GSC_DEFER;
    }
    if (decided) {
        params.tool_grammar = NULL;
        if (rule_row && pn_spec_rule_choose_final_row(&s->c, row, s->dense, &params, &token)) {
            s->masked_rows_rule++;
            goto drawn;
        }
        token = pn_sample_decided_row(s->dense, NV, &params, s->c.recent, s->c.n_recent);
    } else {
        token = pn_sample_next_token(s->dense, NV, &params, s->c.recent, s->c.n_recent);
    }
    s->masked_rows_plain++;
drawn:
    s->c.params->rng_state = params.rng_state;
    s->c.params->carried_uniform_set = params.carried_uniform_set;
    if (s->c.n_recent < s->c.max_recent) s->c.recent[s->c.n_recent++] = token;
    return token;
}

/* Two tokens from state `last`: cycles of up to two drafts. */
static void sim_two(sim *s, int last, const pairs *T, const pairs *D, uint32_t out[2])
{
    int emitted = 0;

    s->live.last = last;
    s->c.n_recent = 0;
    while (emitted < 2) {
        uint32_t d[2];
        int K = 2 - emitted, i, nd, r;

        pn_spec_sample_begin_drafts(&s->c);
        gsc_draft_begin(&s->g);
        for (i = 0; i < K; i++) {
            const int pos = emitted + i;
            d[i] = gsc_draft_masked(&s->g)
                       ? pn_spec_sample_draft_masked(&s->c, i, D[pos].ids, D[pos].vals, N,
                                                     gsc_draft_allowed, &s->g)
                       : pn_spec_sample_draft(&s->c, i, D[pos].ids, D[pos].vals, N);
            gsc_draft_step(&s->g, d[i]);
        }
        nd = gsc_truncate_drafts(&s->g, d, K);
        pn_spec_sample_cut_drafts(&s->c, nd);
        gsc_begin_cycle(&s->g);
        for (r = 0; r <= nd && emitted < 2; r++) {
            const uint32_t t = gsc_choose(&s->g, T[emitted].ids, T[emitted].vals, N);

            if (t == GSC_DEFER) break;
            out[emitted++] = t;
            s->live.last = (int)t;
            if (r < nd && t != d[r]) break;
        }
    }
}

typedef struct { float t; int k; float p; const char *name; } setting;
static const setting SETTINGS[] = {
    { 1.0f, 20, 0.95f, "1.0/20/0.95 (Argus)" },
    { 1.2f, 20, 1.00f, "1.2/20/1.0 (flat)" },
};

/* One setting: M two-token rounds against the analytic joint. Returns 1 on pass. */
static int run_setting(const setting *st, uint64_t seed)
{
    static unsigned long hist[NV * 4];
    static int key_of[NV][N];
    pairs T[2], D[2];
    pn_sampling_params p = pn_sampling_defaults();
    sim s;
    int ids0[N], ids1[N], S0, S1, i, j, a, nb = 0, bins = 0;
    float pr0[N], pr1[N];
    double chi2 = 0.0, se = 0.0, so = 0.0, df, z, rule_frac;
    unsigned long outside = 0, m;
    const int last0 = 7;

    memset(&s, 0, sizeof(s));
    make_target(&T[0]); make_target(&T[1]);
    make_draft(&T[0], &D[0]); make_draft(&T[1], &D[1]);
    p.temperature = st->t; p.top_k = st->k; p.top_p = st->p;
    p.rng_seeded = 1; p.rng_state = seed;
    s.c.params = &p; s.c.n_vocab = NV; s.c.max_recent = 64; s.c.row = malloc(NV * sizeof(float));
    s.c.recent = malloc(64 * sizeof(uint32_t));
    if (!s.c.row || !s.c.recent || pn_spec_sample_rule_arm(&s.c) != 0) {
        printf("alloc\n");
        exit(2);
    }
    s.g.ops = &TOY_OPS; s.g.live = &s.live; s.g.walk = &s.walk;
    s.g.text = gsc_text; s.g.masked = sim_masked; s.g.masked_ctx = &s;

    /* joint bins: (t0, t1) over p0's support x each t0's p1 support */
    S0 = masked_p(&T[0], last0, &p, ids0, pr0);
    if (S0 < 1) { printf("  no p0\n"); return 0; }
    memset(hist, 0, sizeof(hist));
    for (a = 0; a < S0; a++)
        for (j = 0; j < N; j++) key_of[ids0[a]][j] = -1;
    for (m = 0; m < M; m++) {
        uint32_t out[2];
        int i0 = -1, i1 = -1;

        sim_two(&s, last0, T, D, out);
        if (!toy_ok(last0, (int)out[0]) || !toy_ok((int)out[0], (int)out[1])) {
            outside++;
            continue;
        }
        for (a = 0; a < S0; a++) if ((uint32_t)ids0[a] == out[0]) i0 = a;
        for (j = 0; j < N; j++) if (T[1].ids[j] == out[1]) i1 = j;
        if (i0 < 0 || i1 < 0) { outside++; continue; }
        if (key_of[ids0[i0]][i1] < 0) {
            if (nb >= NV * 4) { printf("  too many bins\n"); return 0; }
            key_of[ids0[i0]][i1] = nb++;
        }
        hist[key_of[ids0[i0]][i1]]++;
    }
    /* chi-square over every (t0, t1) the analytic joint gives mass, small bins pooled */
    for (a = 0; a < S0; a++) {
        S1 = masked_p(&T[1], ids0[a], &p, ids1, pr1);
        for (i = 0; i < S1; i++) {
            const double e = (double)M * pr0[a] * pr1[i];
            int col = -1, k;
            unsigned long o;

            if (!(pr1[i] > 0.0f)) continue;
            for (k = 0; k < N; k++) if ((int)T[1].ids[k] == ids1[i]) col = k;
            o = col >= 0 && key_of[ids0[a]][col] >= 0 ? hist[key_of[ids0[a]][col]] : 0;
            if (col >= 0 && key_of[ids0[a]][col] >= 0) hist[key_of[ids0[a]][col]] = 0;
            if (e < 5.0) { se += e; so += (double)o; continue; }
            chi2 += ((double)o - e) * ((double)o - e) / e;
            bins++;
        }
    }
    for (i = 0; i < nb; i++) so += (double)hist[i];   /* emitted where the joint has no mass */
    if (se >= 1.0) { chi2 += (so - se) * (so - se) / se; bins++; }
    else if (so > 0.0) { chi2 += 1e9; bins++; }
    df = bins > 1 ? bins - 1 : 1;
    z = (chi2 - df) / sqrt(2.0 * df);
    m = s.masked_rows_rule + s.masked_rows_plain;
    rule_frac = (double)s.masked_rows_rule / (double)(m ? m : 1);
    printf("  %-20s joint chi2 %9.1f / %4.0f df (z %7.2f) | outside %lu | rule rows %lu (%.2f of "
           "masked rows), accepted %.3f, drafts masked %lu, cut %lu\n",
           st->name, chi2, df, z, outside, s.masked_rows_rule, rule_frac,
           s.c.stats.rule_rows ? (double)s.c.stats.accepted / (double)s.c.stats.rule_rows : 0.0,
           s.g.drafts_masked, s.g.drafts_cut);
    pn_spec_sample_rule_free(&s.c);
    free(s.c.row); free(s.c.recent);
    return fabs(z) < 5.0 && outside == 0 && rule_frac > 0.5 &&
           (double)s.c.stats.accepted > 0.1 * (double)s.c.stats.rule_rows;
}

/* The masked p the rule takes (shortlist-rewritten row) == the hand-masked p, and the plain
 * constrained sampler's draws follow it. */
static int masked_p_ok(void)
{
    static float row[NV];
    const setting *st = &SETTINGS[0];
    int trial, bad = 0, decided = 0;

    for (trial = 0; trial < 8; trial++) {
        pairs t;
        toy_state ws = { (int)(xr() % NV) };
        pn_tool_grammar_hook hook = toy_hook(&ws);
        pn_sampling_params p = pn_sampling_defaults(), q;
        int ids[N], hids[N], S, H, i, m;
        float probs[N], hprobs[N];
        unsigned long hist[N + 1] = { 0 };
        double chi2 = 0.0, z, tvd = 0.0;
        int bins = 0;

        make_target(&t);
        p.temperature = st->t; p.top_k = st->k; p.top_p = st->p; p.repeat_penalty = 1.0f;
        p.rng_seeded = 1; p.rng_state = 77 + (uint64_t)trial;
        H = masked_p(&t, ws.last, &p, hids, hprobs);
        q = p; q.tool_grammar = &hook; q.dense_row = already_dense;
        row_of(row, &t);
        if (!pn_sampler_grammar_shortlist(row, NV, &q, NULL, 0)) continue;
        decided++;
        q.tool_grammar = NULL;
        S = pn_sampler_row_final_probs(row, NV, &q, NULL, 0, false, ids, probs, N);
        for (i = 0; i < H; i++)
            tvd += fabs((double)hprobs[i] - prob_of(ids, probs, S, (uint32_t)hids[i]));
        for (i = 0; i < S; i++)
            if (prob_of(hids, hprobs, H, (uint32_t)ids[i]) == 0.0f) tvd += probs[i];
        for (m = 0; m < 20000; m++) {
            pn_sampling_params d = p;
            uint32_t y;
            int at = H;

            d.tool_grammar = &hook;
            dense_row_of(row, &t);
            y = pn_sample_next_token(row, NV, &d, NULL, 0);
            p.rng_state = d.rng_state;
            for (i = 0; i < H; i++) if ((uint32_t)hids[i] == y) at = i;
            hist[at]++;
        }
        {
            double se = 0.0, so = 0.0;
            for (i = 0; i <= H; i++) {
                const double e = i < H ? 20000.0 * hprobs[i] : 0.0;
                if (e < 5.0) { se += e; so += (double)hist[i]; continue; }
                chi2 += ((double)hist[i] - e) * ((double)hist[i] - e) / e;
                bins++;
            }
            if (se >= 1.0) { chi2 += (so - se) * (so - se) / se; bins++; }
        }
        z = bins > 1 ? (chi2 - (bins - 1)) / sqrt(2.0 * (bins - 1)) : 0.0;
        if (tvd / 2.0 > 1e-5 || fabs(z) > 5.0) {
            printf("  masked p trial %d: TVD %.2e, plain draws z %.2f\n", trial, tvd / 2.0, z);
            bad++;
        }
    }
    printf("masked p: %d of 8 rows decided by the shortlist; rule p == hand-masked p, plain "
           "constrained draws follow it%s\n", decided, bad ? "  FAIL" : "");
    return bad == 0 && decided >= 4;
}

int main(void)
{
    const size_t n_set = sizeof(SETTINGS) / sizeof(SETTINGS[0]);
    size_t s;
    int fails = 0;

    for (int i = 0; i < NV; i++) snprintf(g_text[i], sizeof(g_text[i]), "t%04d", i);
    printf("spec_rule_grammar: %d two-token rounds per setting%s%s\n", M,
           getenv("PN_TT_RED") ? ", RED " : "", getenv("PN_TT_RED") ? getenv("PN_TT_RED") : "");
    if (!masked_p_ok()) fails++;
    for (s = 0; s < n_set; s++)
        if (!run_setting(&SETTINGS[s], 5000 + s * 31)) { printf("  FAIL\n"); fails++; }
    printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
    return fails ? 1 : 0;
}
