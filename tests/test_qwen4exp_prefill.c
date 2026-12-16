/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 prefill on the CPU reference (tiny model): pn_qwen4exp_session_prefill run in chunks
 * gives the bits of one-token steps.
 *   - every chunk schedule: 1, odd sizes (3, 5: indexer blocks of 4 straddle chunks), chunks
 *     ending just before, on and after the last dense position (the tiny model's p = 10, the
 *     real model's 2,050: budget 8 tokens = 2 blocks, so position 11 is the first to select),
 *     and the whole prompt at once;
 *   - prompts past the budget with the PLE EOS inside (the n-gram context resets) and long
 *     enough to wrap the PLE conv ring many times; both tensor layouts;
 *   - compared bit for bit: the last token's logits, every token's pre-head residual h, the
 *     last token's per-layer residuals, then 8 greedy steps after the prefill (the state the
 *     prefill leaves: GDN, QSA K/V + indexer keys, PLE ring and n-gram context);
 *   - the engine path (pn_qwen4exp_prefill through pn_load_ex) equals model->forward per token,
 *     and refuses a prefill past the cap or from a drifted position.
 * Red proof: tests/host/qwen4exp_prefill_red.sh (mutations of the prefill must FAIL).
 */
#include "lib/test.h"
#include "../src/core/engine.h"
#include "../src/formats/gguf.h"
#include "../src/models/qwen4exp.h"
#include "../src/models/qwen4exp_forward.h"
#include "../src/models/qwen4exp_serve.h"
#include "qwen4exp_tiny.h"

#include <stdlib.h>
#include <string.h>

#define DIR "build/test_qwen4exp/prefill"
#define HCD (TINY_HC * TINY_N_EMBD)
#define MAX_PROMPT 160
#define N_AFTER 8
#define CAP (MAX_PROMPT + N_AFTER + 1)
#define EDGE (TINY_IDX_TOP_K + 2)   /* last dense position: (EDGE + 1) / 4 == budget blocks */

static int g_bad;   /* failing (prompt, schedule) pairs */

/* Prompt k: length and ids (PLE EOS at fixed places in prompts 1 and 2). */
static int prompt(int k, uint32_t *ids) {
    static const int len[4] = { 23, 41, 100, 150 };
    uint32_t seed = 977u * (uint32_t)(k + 1);
    for (int i = 0; i < len[k]; i++) {
        seed = seed * 1664525u + 1013904223u;
        ids[i] = (seed >> 8) % TINY_N_VOCAB;
    }
    if (k == 1)
        ids[17] = TINY_PLE_EOS;
    if (k == 2) {
        ids[30] = TINY_PLE_EOS;
        ids[31] = TINY_PLE_EOS;
        ids[77] = TINY_PLE_EOS;
    }
    return len[k];
}

/* A chunk schedule: sizes in order, the last one repeated until the prompt is done; 0 = all. */
typedef struct {
    const char *name;
    int n, size[3];
} schedule;

static const schedule SCHEDULES[] = {
    { "1", 1, { 1 } },
    { "3", 1, { 3 } },
    { "5", 1, { 5 } },
    { "edge-1|7", 2, { EDGE, 7 } },       /* chunk 2 starts at the last dense position */
    { "edge|9", 2, { EDGE + 1, 9 } },     /* chunk 2 starts at the first selecting one */
    { "edge+1|13", 2, { EDGE + 2, 13 } },
    { "2|edge|all", 3, { 2, EDGE, 0 } },  /* one chunk crosses the edge, then the rest */
    { "all", 1, { 0 } },
};

typedef struct {
    float logits[TINY_N_VOCAB];
    float h[MAX_PROMPT * HCD];
    float layers[TINY_N_LAYER * HCD];
    float after[N_AFTER * TINY_N_VOCAB];
} run_out;

static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++)
        b = x[i] > x[b] ? i : b;
    return b;
}

/* The prompt through steps (s == NULL) or the schedule, then N_AFTER greedy steps. */
static int run(const pn_qwen4exp_model *m, const uint32_t *ids, int n, const schedule *sc,
               run_out *o) {
    pn_qwen4exp_session *s = pn_qwen4exp_session_new(m, CAP);
    int rc = s ? 0 : -1;
    for (int at = 0, i = 0; at < n && rc == 0; i += i + 1 < (sc ? sc->n : 1)) {
        int c = sc ? sc->size[i] : 1;
        c = c == 0 || c > n - at ? n - at : c;
        float *lg = at + c == n ? o->logits : NULL;
        rc = sc ? pn_qwen4exp_session_prefill(s, ids + at, c, lg, o->h + (size_t)at * HCD)
                : pn_qwen4exp_session_step(s, ids[at], lg, o->h + (size_t)at * HCD);
        at += c;
    }
    for (int il = 0; il < TINY_N_LAYER && rc == 0; il++)
        memcpy(o->layers + (size_t)il * HCD, pn_qwen4exp_session_layer_out(s, il), HCD * sizeof(float));
    uint32_t tok = rc == 0 ? (uint32_t)argmax(o->logits, TINY_N_VOCAB) : 0;
    for (int t = 0; t < N_AFTER && rc == 0; t++) {
        float *lg = o->after + (size_t)t * TINY_N_VOCAB;
        rc = pn_qwen4exp_session_step(s, tok, lg, NULL);
        tok = (uint32_t)argmax(lg, TINY_N_VOCAB);
    }
    pn_qwen4exp_session_free(s);
    return rc;
}

static int same(const float *a, const float *b, size_t n) {
    return memcmp(a, b, n * sizeof(float)) == 0;
}

static void run_model(int flip_pairs) {
    const char *form = flip_pairs ? "split" : "merged";
    tiny_opts to = { .flip_pairs = flip_pairs };
    tiny_paths p;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, form, &to, &p), 0);
    pn_gguf_file *g = pn_gguf_open(p.trunk);
    ASSERT_NOT_NULL(g);
    pn_qwen4exp_model *m = g ? pn_qwen4exp_load(g, NULL) : NULL;
    ASSERT_NOT_NULL(m);
    run_out *want = calloc(1, sizeof(*want)), *got = calloc(1, sizeof(*got));
    ASSERT_TRUE(m && want && got);
    printf("  %s form\n", form);
    for (int k = 0; m && want && got && k < 4; k++) {
        uint32_t ids[MAX_PROMPT];
        const int n = prompt(k, ids);
        ASSERT_INT_EQ(run(m, ids, n, NULL, want), 0);
        printf("    p%d (%d tokens):", k, n);
        for (size_t j = 0; j < sizeof(SCHEDULES) / sizeof(SCHEDULES[0]); j++) {
            memset(got, 0, sizeof(*got));
            const int rc = run(m, ids, n, &SCHEDULES[j], got);
            const int ok = rc == 0 && same(got->logits, want->logits, TINY_N_VOCAB) &&
                           same(got->h, want->h, (size_t)n * HCD) &&
                           same(got->layers, want->layers, (size_t)TINY_N_LAYER * HCD) &&
                           same(got->after, want->after, (size_t)N_AFTER * TINY_N_VOCAB);
            printf(" %s=%s", SCHEDULES[j].name, ok ? "ok" : "DIFF");
            g_bad += !ok;
        }
        printf("\n");
    }
    free(want);
    free(got);
    pn_qwen4exp_free(m);
    pn_gguf_close(g);
}

static void test_merged(void) { run_model(0); }
static void test_split(void) { run_model(1); }

static pn_model *load_tiny(void) {
    tiny_opts o = { 0 };
    tiny_paths p;
    if (qwen4exp_tiny_write(DIR, "engine", &o, &p) != 0)
        return NULL;
    pn_load_opts lo = { .ctx_cap = CAP, .cpu_only = true };
    return pn_load_ex(p.trunk, &lo);
}

/* The engine seam: prefill chunks equal per-token forwards; refusals past the cap or after a
 * position drift. */
static void test_engine_prefill(void) {
    uint32_t ids[MAX_PROMPT];
    const int n = prompt(3, ids);
    static float a[TINY_N_VOCAB], b[TINY_N_VOCAB];
    pn_model *model = load_tiny();
    ASSERT_NOT_NULL(model);
    if (!model)
        return;
    pn_state *st = pn_state_new(model);
    ASSERT_NOT_NULL(st);
    for (int t = 0; st && t < n; t++) {
        tm_tensor *l = model->forward(model, ids[t], st);
        ASSERT_NOT_NULL(l);
        if (!l)
            break;
        if (t == n - 1)
            memcpy(a, tm_data_f32(l), sizeof(a));
        tm_free(l);
    }
    pn_state_reset(st);
    int ok = 1;
    for (int at = 0; st && at < n && ok; at += 37) {
        const int c = n - at < 37 ? n - at : 37;
        tm_tensor *l = pn_qwen4exp_prefill(model, ids + at, c, st);
        ok = l != NULL && st->pos == at + c;
        if (l && at + c == n)
            memcpy(b, tm_data_f32(l), sizeof(b));
        if (l)
            tm_free(l);
    }
    ASSERT_TRUE(ok);
    ASSERT_TRUE(same(a, b, TINY_N_VOCAB));
    g_bad += !ok || !same(a, b, TINY_N_VOCAB);
    /* past the cap: refused, nothing advanced */
    uint32_t many[CAP];
    for (int i = 0; i < CAP; i++)
        many[i] = (uint32_t)i % TINY_N_VOCAB;
    const int pos = st ? st->pos : 0;
    ASSERT_TRUE(st && pn_qwen4exp_prefill(model, many, CAP - n + 1, st) == NULL);
    ASSERT_INT_EQ(st ? st->pos : -1, pos);
    if (st)
        st->pos = 0;   /* a rewind the sequence cannot follow */
    ASSERT_TRUE(st && pn_qwen4exp_prefill(model, ids, 4, st) == NULL);
    pn_state_free(st);
    pn_model_free(model);
}

int main(void) {
    printf("test_qwen4exp_prefill (chunked = one-token steps, bit for bit)\n");
    RUN_TEST(merged);
    RUN_TEST(split);
    RUN_TEST(engine_prefill);
    TEST_REPORT();
    printf("test_qwen4exp_prefill: %s (%d failing checks)\n",
           g_bad == 0 && __ft_failed == 0 ? "PASS" : "FAIL", g_bad);
    return __ft_failed > 0 || g_bad > 0 ? 1 : 0;
}
