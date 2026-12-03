/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_spec_grammar_draw_short.c
 * @brief Gate for the MTP grammar draw on SHORT verify rows (pn_mtp_draw_rows_grammar_short,
 *        spec_mtp.h): cycles whose rows are presented as their exact top 257 + bound, with the
 *        dense row as the refill, give plain grammar decoding's stream byte for byte.
 *
 * @status Complete. CPU-only — no card, no model.
 * @issues None
 * @todo None
 *
 * The toy grammar of test_spec_grammar_draw (text per id; the mask live in bands, allowing a
 * quarter of the vocabulary that moves with the walk; every 29th position allows nothing) over
 * dense synthetic rows with a heavy head, one per position; some rows tie their 256th and 257th
 * values or carry a NaN flag of -1 (unknown), which the forward never presents short (dense
 * fetch). No row holds a real NaN: the dense sampled path does not take one. PLAIN draws
 * every position with pn_sample_next_token on the dense row over the live walk. SPEC runs the
 * batched driver's cycles: a seed, 0-4 drafts (the plain tokens, some corrupted), the rows'
 * top 257 built the forward's way (value desc, id asc), pn_mtp_draw_rows_grammar_short over a
 * clone of the live walk, then the live walk advanced over the emitted tokens. Batched shape
 * (dense_row set: the grammar shortlist decides) and single-user shape; greedy, seeded
 * T 0.6 / top-k 20 / top-p 0.95, and with a repeat penalty. Checks: every token, the RNG
 * stream and the walk equal plain's; short rows decided some draws and refills ran (non-vacuous).
 * `--selftest`: the fill writes nothing, and that with 40 pairs presented: each must FAIL.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/core/engine.h"
#include "../src/core/sampling_modifiers.h"
#include "../src/core/spec_mtp.h"

#define NV 4096         /* vocabulary */
#define POSITIONS 500   /* positions decoded per run */
#define WINDOW 64       /* repeat window */
#define END_TOKEN 3     /* the fail-closed forced token */
#define K PN_SHORT_ROW_K

static int g_checks, g_fail;
#define CHECK(c, ...) do { g_checks++; if (!(c)) { g_fail++; printf("FAIL: "); \
    printf(__VA_ARGS__); printf("\n"); } else { printf("ok: "); printf(__VA_ARGS__); \
    printf("\n"); } } while (0)

typedef struct {
    long len;          /* tokens advanced over */
    uint64_t hash;     /* fold of the advanced texts (state identity) */
} toy_walk;

static char g_text[NV][4];

static const char *toy_text(void *user, uint32_t id)
{
    (void)user;
    return id < NV ? g_text[id] : NULL;
}

static int toy_refresh(void *st)
{
    const toy_walk *w = st;
    return (w->len / 9) % 3 != 0;   /* bands: 9 free positions, then 18 masked */
}

static int toy_allowed(void *st, const char *text)
{
    const toy_walk *w = st;
    if (w->len % 29 == 28)
        return 0;                   /* nothing legal: the fail-closed end */
    return (text[0] - 'a' + (int)(w->hash % 4)) % 4 == 0;
}

static void toy_advance(void *st, const char *text)
{
    toy_walk *w = st;
    w->len++;
    for (const char *c = text; *c; c++)
        w->hash = w->hash * 1099511628211ULL ^ (unsigned char)*c;
}

static void *toy_clone(void *st)
{
    toy_walk *w = malloc(sizeof(*w));
    if (w)
        *w = *(const toy_walk *)st;
    return w;
}

static void toy_clone_free(void *st) { free(st); }

static int dense_noop(void *ctx, float *logits, int n_vocab)
{
    (void)ctx; (void)logits; (void)n_vocab;
    return 0;
}

static pn_tool_grammar_hook toy_hook(toy_walk *st)
{
    pn_tool_grammar_hook h;
    memset(&h, 0, sizeof(h));
    h.token_text = toy_text;
    h.allowed = toy_allowed;
    h.advance = toy_advance;
    h.refresh = toy_refresh;
    h.clone = toy_clone;
    h.clone_free = toy_clone_free;
    h.st = st;
    h.n_vocab = NV;
    h.fail_closed = 1;
    h.forced_token = END_TOKEN;
    return h;
}

static uint64_t g_rng;
static double unit_rand(void)
{
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)(g_rng >> 11) / 9007199254740992.0;
}

/* Row p: dense logits with a heavy head, deterministic in p. Every 37th row's NaN flag is
 * unknown, every 41st ties its 256th and 257th values: neither is presented short. */
static float *g_rows;
static int g_ids[POSITIONS][K];
static float g_vals[POSITIONS][K];
static int g_clean[POSITIONS];

static const float *g_sort_row;
static int cmp_rank(const void *a, const void *b)
{
    const int i = *(const int *)a, j = *(const int *)b;
    const float x = g_sort_row[i], y = g_sort_row[j];
    if (x != y) return x > y ? -1 : 1;
    return i < j ? -1 : 1;
}

/* The forward's presentation of row p: the exact top 257 (value desc, id asc), clean when the
 * NaN flag is 0 and the 256th > 257th. */
static void present_row(int p, int nan_flag)
{
    static int rank[NV];
    const float *row = g_rows + (size_t)p * NV;

    for (int i = 0; i < NV; i++)
        rank[i] = i;
    g_sort_row = row;
    qsort(rank, NV, sizeof(int), cmp_rank);
    for (int i = 0; i < K; i++) {
        g_ids[p][i] = rank[i];
        g_vals[p][i] = row[rank[i]];
    }
    g_clean[p] = nan_flag == 0 && g_vals[p][K - 2] > g_vals[p][K - 1];
}

static void make_rows(void)
{
    g_rows = malloc((size_t)POSITIONS * NV * sizeof(float));
    g_rng = 12345;
    for (int p = 0; p < POSITIONS; p++) {
        float *row = g_rows + (size_t)p * NV;
        for (int i = 0; i < NV; i++)
            row[i] = (float)(unit_rand() * 12.0 - 6.0);
        for (int i = 0; i < 300; i++)   /* the head: a few hundred well above the tail */
            row[(size_t)(unit_rand() * NV)] += 6.0f + (float)(unit_rand() * 8.0);
        const int nan_flag = p % 37 == 36 ? -1 : 0;
        present_row(p, nan_flag);
        if (p % 41 == 40) {
            row[g_ids[p][K - 1]] = g_vals[p][K - 2];
            present_row(p, nan_flag);
        }
    }
    for (int i = 0; i < NV; i++) {
        g_text[i][0] = (char)('a' + i % 23);
        g_text[i][1] = (char)('a' + (i / 23) % 23);
        g_text[i][2] = '\0';
    }
}

static int g_red_fill;
static int fetch_row(void *ctx, int row, float *out)
{
    const int base = *(const int *)ctx;
    if (base + row >= POSITIONS)
        return -1;
    if (!g_red_fill)
        memcpy(out, g_rows + (size_t)(base + row) * NV, NV * sizeof(float));
    return 0;
}

static pn_sampling_params params_at(float temp, float rp, int batched)
{
    pn_sampling_params sp = pn_sampling_defaults();
    sp.temperature = temp;
    sp.top_k = 20;
    sp.top_p = 0.95f;
    sp.repeat_penalty = rp;
    sp.repeat_last_n = WINDOW;
    sp.rng_seeded = 1;
    sp.rng_state = pn_seed_to_rng_state(777);
    sp.dense_row = batched ? dense_noop : NULL;
    return sp;
}

typedef struct {
    uint32_t tok[POSITIONS];
    uint64_t rng[POSITIONS];       /* stream state after drawing position p */
    toy_walk walk[POSITIONS];      /* walk after advancing over position p's token */
} plain_run;

static void run_plain(float temp, float rp, int batched, plain_run *out)
{
    pn_sampling_params sp = params_at(temp, rp, batched);
    toy_walk w = { 0, 0 };
    pn_tool_grammar_hook h = toy_hook(&w);
    uint32_t recent[WINDOW];
    int n_recent = 0;
    float *row = malloc(NV * sizeof(float));

    sp.tool_grammar = &h;
    for (int p = 0; p < POSITIONS; p++) {
        memcpy(row, g_rows + (size_t)p * NV, NV * sizeof(float));
        out->tok[p] = pn_sample_next_token(row, NV, &sp, recent, n_recent);
        pn_mtp_recent_push(recent, &n_recent, WINDOW, out->tok[p]);
        out->rng[p] = sp.rng_state;
        out->walk[p] = w;
    }
    free(row);
}

typedef struct {
    long cycles, drafted, accepted, mismatches, rows, fetched, dirty;
} spec_run;

/* The batched driver's cycles on short rows against plain's stream. */
static spec_run run_spec(float temp, float rp, int batched, int k, const plain_run *plain)
{
    pn_sampling_params sp = params_at(temp, rp, batched);
    toy_walk live = { 0, 0 };
    pn_tool_grammar_hook hook = toy_hook(&live);
    uint32_t recent[WINDOW], toks[PN_SPEC_DEPTH_MAX + 1], emit[PN_SPEC_DEPTH_MAX + 1];
    int n_recent = 0, p = 0;
    float *row = malloc(NV * sizeof(float));
    spec_run r = { 0, 0, 0, 0, 0, 0, 0 };

    g_rng = 99;
    while (p < POSITIONS && r.mismatches == 0) {
        int nd = (int)(unit_rand() * (PN_SPEC_DEPTH_MAX + 1));
        if (p + nd >= POSITIONS)
            nd = POSITIONS - p - 1;
        toks[0] = p > 0 ? plain->tok[p - 1] : 0;
        for (int i = 0; i < nd; i++)
            toks[i + 1] = unit_rand() < 0.75 ? plain->tok[p + i] : (plain->tok[p + i] + 1) % NV;
        const pn_mtp_short_rows sr = { &g_ids[p][0], &g_vals[p][0], &g_clean[p], K, k };
        pn_tool_grammar_hook scratch = hook;
        scratch.st = toy_clone(&live);
        sp.tool_grammar = &scratch;
        int base = p, fetched = 0;
        int ne = pn_mtp_draw_rows_grammar_short(fetch_row, &base, &sr, toks, nd, row, NV, &sp,
                                                recent, &n_recent, WINDOW, emit, &fetched);
        toy_clone_free(scratch.st);
        if (ne < 1) {
            r.mismatches++;
            break;
        }
        for (int j = 0; j < ne; j++)
            r.dirty += !g_clean[p + j];
        r.cycles++;
        r.drafted += nd;
        r.accepted += ne - 1;
        r.rows += ne;
        r.fetched += fetched;
        for (int j = 0; j < ne; j++) {   /* driver_spec_deposit: the live walk takes each */
            const char *text = toy_text(NULL, emit[j]);
            if (text)
                toy_advance(&live, text);
            if (emit[j] != plain->tok[p + j] || live.len != plain->walk[p + j].len ||
                live.hash != plain->walk[p + j].hash)
                r.mismatches++;
        }
        p += ne;
        if (r.mismatches == 0 && sp.rng_state != plain->rng[p - 1])
            r.mismatches++;
    }
    free(row);
    return r;
}

static void gate(float temp, float rp, int batched, const char *label)
{
    static plain_run plain;
    run_plain(temp, rp, batched, &plain);
    spec_run r = run_spec(temp, rp, batched, K, &plain);
    CHECK(r.mismatches == 0, "%s %s: tokens, RNG stream and walk equal plain (%ld cycles, "
          "%ld rows, %ld fetched dense)", label, batched ? "batched" : "single-user", r.cycles,
          r.rows, r.fetched);
    CHECK(r.fetched < r.rows - r.dirty && r.fetched > r.dirty && r.dirty > 0 &&
          r.accepted < r.drafted && r.accepted > 0,
          "%s %s: non-vacuous (short decided %ld, refills %ld, unclean rows %ld, accepted "
          "%ld/%ld)", label, batched ? "batched" : "single-user", r.rows - r.fetched,
          r.fetched - r.dirty, r.dirty, r.accepted, r.drafted);
}

static int selftest_red(int k, const char *label)
{
    static plain_run plain;
    long bad = 0;
    g_red_fill = 1;
    for (int b = 0; b <= 1; b++) {
        run_plain(0.6f, 1.0f, b, &plain);
        bad += run_spec(0.6f, 1.0f, b, k, &plain).mismatches;
    }
    g_red_fill = 0;
    printf("red %s: %ld mismatching runs of 2\n", label, bad);
    return bad == 2;
}

int main(int argc, char **argv)
{
    make_rows();
    if (argc > 1 && strcmp(argv[1], "--selftest") == 0) {
        int ok = selftest_red(K, "fill") & selftest_red(40, "k40");
        printf(ok ? "SELFTEST OK: both reds fail the identity\n"
                  : "SELFTEST FAIL: a red arm passed the identity gate\n");
        return ok ? 0 : 1;
    }
    for (int b = 1; b >= 0; b--) {
        gate(0.0f, 1.0f, b, "greedy");
        gate(0.6f, 1.0f, b, "seeded T0.6");
        gate(0.6f, 1.1f, b, "seeded T0.6 repeat 1.1");
    }
    printf("\n%s: %d checks, %d failures\n", g_fail ? "FAILED" : "PASSED", g_checks, g_fail);
    free(g_rows);
    return g_fail ? 1 : 0;
}
