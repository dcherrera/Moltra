/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4: several sequences on one loaded model and the batched decode of several states (tiny
 * model, CPU reference; the K80 batched pass has its own bank gate, qwen4exp_slots_k80).
 *   - the engine grows to 3 sequences; three states each take one, a fourth holds none;
 *   - three conversations of different lengths, prefilled one after another, then decoded
 *     together in changing subsets and orders (pn_qwen4exp_decode_slots): every logits row is
 *     the bits of that conversation's tokens through a direct session alone;
 *   - a state listed twice, a drifted position or a state of no sequence is refused;
 *   - binding a state to a row takes the row from its holder (dropped to position 0) and starts
 *     it empty, and pins it; dropping a held sequence is refused;
 *   - a state with no sequence takes the least recently used unpinned one when it runs, never a
 *     pinned one; generations change with every reset and change of owner;
 *   - the batch scheduler's store for it is ENGINE_SEQ, and its reserve step frees the
 *     registry's sequence so every slot state gets one; the registry's state then cannot take
 *     a slot's (pinned) sequence;
 *   - the pipelined decode (pn_qwen4exp_decode_pipe) of three conversations in two alternating
 *     groups: every finished row is the bits of its twin's step through pn_qwen4exp_decode_slots
 *     on the same engine; on the K80 a group stays in flight, and while it does every other
 *     engine call refuses and a state in flight cannot be started again; a drain returns it.
 * QWEN4EXP_SLOTS_DIES=<6 dies> (CUDA build) runs the pipelined test on the K80 layout too (the
 * bank gate: tests/host/qwen4exp_serve_pipe_red.sh).
 */
#include "lib/test.h"
#include "../src/core/engine.h"
#include "../src/formats/gguf.h"
#include "../src/models/qwen4exp.h"
#include "../src/models/qwen4exp_forward.h"
#include "../src/models/qwen4exp_serve.h"
#include "../src/serve/batch_sched_slots.h"
#include "qwen4exp_tiny.h"

#include <stdlib.h>
#include <string.h>

#define DIR "build/test_qwen4exp/slots"
#define CAP 48
#define N_SEQ 3
#define N_TOTAL 40   /* tokens per conversation the reference covers */

static const int prompt_len[N_SEQ] = { 7, 19, 2 };

/* Conversation c's token t (distinct streams; one carries the PLE end-of-sequence id). */
static uint32_t token_of(int c, int t) {
    if (c == 1 && t == 9)
        return TINY_PLE_EOS;
    return (uint32_t)(t * 37 + 11 + c * 101) % TINY_N_VOCAB;
}

static pn_model *load_tiny(void) {
    tiny_opts o = {0};
    tiny_paths p;
    if (qwen4exp_tiny_write(DIR, "tiny", &o, &p) != 0)
        return NULL;
    pn_load_opts lo = { .ctx_cap = CAP, .cpu_only = true };
    return pn_load_ex(p.trunk, &lo);
}

/* want[c][t] = logits after conversation c's tokens 0..t through a direct session. */
static int reference(float *want) {
    tiny_opts o = {0};
    tiny_paths p;
    pn_gguf_file *g = NULL;
    pn_qwen4exp_model *m = NULL;
    int rc = -1;
    if (qwen4exp_tiny_write(DIR, "ref", &o, &p) != 0 || !(g = pn_gguf_open(p.trunk)) ||
        !(m = pn_qwen4exp_load(g, NULL)))
        goto out;
    rc = 0;
    for (int c = 0; c < N_SEQ && rc == 0; c++) {
        pn_qwen4exp_session *s = pn_qwen4exp_session_new(m, CAP);   /* at the engine's default KV */
        rc = s && pn_qwen4exp_session_set_kv_type(s, pn_qwen4exp_kv_type_of(PN_KV_FORMAT_DEFAULT)) == 0
                 ? 0 : -1;
        for (int t = 0; t < N_TOTAL && rc == 0; t++)
            rc = pn_qwen4exp_session_step(s, token_of(c, t),
                                          want + ((size_t)c * N_TOTAL + (size_t)t) * TINY_N_VOCAB,
                                          NULL);
        pn_qwen4exp_session_free(s);
    }
out:
    pn_qwen4exp_free(m);
    pn_gguf_close(g);
    return rc;
}

static const float *want_row(const float *want, int c, int t) {
    return want + ((size_t)c * N_TOTAL + (size_t)t) * TINY_N_VOCAB;
}

/* Prefill conversation c's prompt into st; its last logits must be the reference's. */
static int prefill_prompt(pn_model *model, pn_state *st, int c, const float *want) {
    uint32_t toks[N_TOTAL];
    for (int t = 0; t < prompt_len[c]; t++)
        toks[t] = token_of(c, t);
    tm_tensor *lg = pn_qwen4exp_prefill(model, toks, prompt_len[c], st);
    if (!lg)
        return -1;
    const int same = memcmp(tm_data_f32(lg), want_row(want, c, prompt_len[c] - 1),
                            TINY_N_VOCAB * sizeof(float)) == 0;
    tm_free(lg);
    return same ? 0 : -1;
}

/* One batched step of the listed conversations; each row checked against the reference.
 * Returns the count of rows that differ, or -1 when the step failed. */
static int decode_and_check(pn_model *model, pn_state **st, const int *conv, int n,
                            const float *want) {
    pn_state *rows[N_SEQ];
    uint32_t tok[N_SEQ];
    float *lo[N_SEQ];
    for (int u = 0; u < n; u++) {
        rows[u] = st[conv[u]];
        tok[u] = token_of(conv[u], rows[u]->pos);
    }
    if (pn_qwen4exp_decode_slots(model, tok, rows, n, lo) != 0)
        return -1;
    int bad = 0;
    for (int u = 0; u < n; u++)
        bad += memcmp(lo[u], want_row(want, conv[u], rows[u]->pos - 1),
                      TINY_N_VOCAB * sizeof(float)) != 0;
    return bad;
}

static void test_three_conversations_decode_together(void) {
    static float want[N_SEQ * N_TOTAL * TINY_N_VOCAB];
    ASSERT_INT_EQ(reference(want), 0);
    pn_model *model = load_tiny();
    ASSERT_NOT_NULL(model);
    if (!model)
        return;
    pn_qwen4exp_engine *e = model->weights;
    ASSERT_INT_EQ(pn_qwen4exp_engine_seqs(e, N_SEQ), 0);
    ASSERT_INT_EQ(pn_qwen4exp_engine_n_seq(e), N_SEQ);
    pn_state *st[N_SEQ];
    for (int c = 0; c < N_SEQ; c++)
        ASSERT_NOT_NULL(st[c] = pn_state_new(model));
    pn_state *spare = pn_state_new(model);       /* every sequence is held: holds none */
    ASSERT_NOT_NULL(spare);
    ASSERT_INT_EQ((int)pn_qwen4exp_state_seq_gen(spare), 0);
    pn_state_free(spare);
    for (int c = 0; c < N_SEQ; c++)
        ASSERT_INT_EQ(prefill_prompt(model, st[c], c, want), 0);
    /* subsets and orders change from step to step, as slots join, idle and leave */
    static const int plan[][N_SEQ + 1] = {   /* { n, conversations... } */
        { 3, 0, 1, 2 }, { 3, 2, 0, 1 }, { 2, 0, 2 }, { 1, 1 }, { 2, 1, 0 }, { 3, 1, 2, 0 },
        { 2, 2, 1 }, { 3, 0, 1, 2 }, { 1, 2 }, { 3, 2, 1, 0 } };
    int bad = 0, failed = 0;
    for (int r = 0; r < 2; r++)
        for (size_t i = 0; i < sizeof(plan) / sizeof(plan[0]); i++) {
            const int rc = decode_and_check(model, st, &plan[i][1], plan[i][0], want);
            failed += rc < 0;
            bad += rc > 0 ? rc : 0;
        }
    ASSERT_INT_EQ(failed, 0);
    ASSERT_INT_EQ(bad, 0);
    for (int c = 0; c < N_SEQ; c++)
        pn_state_free(st[c]);
    pn_model_free(model);
}

static void test_bad_rows_are_refused(void) {
    pn_model *model = load_tiny();
    ASSERT_NOT_NULL(model);
    if (!model)
        return;
    ASSERT_INT_EQ(pn_qwen4exp_engine_seqs(model->weights, 2), 0);
    pn_state *a = pn_state_new(model), *b = pn_state_new(model);
    ASSERT_NOT_NULL(a);
    ASSERT_NOT_NULL(b);
    uint32_t tok[2] = { 3, 4 };
    float *lo[2];
    pn_state *twice[2] = { a, a };
    ASSERT_INT_EQ(pn_qwen4exp_decode_slots(model, tok, twice, 2, lo), -1);
    ASSERT_INT_EQ(a->pos, 0);
    pn_state *pair[2] = { a, b };
    ASSERT_INT_EQ(pn_qwen4exp_decode_slots(model, tok, pair, 2, lo), 0);
    ASSERT_INT_EQ(a->pos, 1);
    ASSERT_INT_EQ(b->pos, 1);
    b->pos = 0;                                    /* a rewind the sequence cannot follow */
    ASSERT_INT_EQ(pn_qwen4exp_decode_slots(model, tok, pair, 2, lo), -1);
    ASSERT_INT_EQ(a->pos, 1);                      /* nothing stepped */
    b->pos = 1;
    pn_state stranger;
    memset(&stranger, 0, sizeof(stranger));
    stranger.kv_cache = model->weights;
    stranger.pos = 1;
    pn_state *odd[2] = { a, &stranger };
    ASSERT_INT_EQ(pn_qwen4exp_decode_slots(model, tok, odd, 2, lo), -1);
    pn_state_free(a);
    pn_state_free(b);
    pn_model_free(model);
}

static void test_bind_takes_the_row(void) {
    pn_model *model = load_tiny();
    ASSERT_NOT_NULL(model);
    if (!model)
        return;
    pn_qwen4exp_engine *e = model->weights;
    pn_state *holder = pn_state_new(model);       /* sequence 0, as the registry's state */
    ASSERT_NOT_NULL(holder);
    tm_tensor *lg = model->forward(model, 5, holder);
    ASSERT_NOT_NULL(lg);
    tm_free(lg);
    ASSERT_INT_EQ(pn_qwen4exp_engine_seqs(e, 2), 0);
    pn_state *slot = pn_state_new(model);         /* takes the free sequence 1 */
    ASSERT_NOT_NULL(slot);
    const unsigned gen_held = pn_qwen4exp_state_seq_gen(holder);
    ASSERT_INT_EQ(pn_qwen4exp_state_bind(slot, 0), 0);
    ASSERT_INT_EQ(slot->pos, 0);
    ASSERT_INT_EQ(holder->pos, 0);                 /* lost its row */
    ASSERT_TRUE(pn_qwen4exp_state_seq_gen(slot) != gen_held);
    lg = model->forward(model, 6, slot);           /* row 0 started empty: position 0 */
    ASSERT_NOT_NULL(lg);
    if (lg)
        tm_free(lg);
    const unsigned gen_slot = pn_qwen4exp_state_seq_gen(slot);
    ASSERT_INT_EQ(pn_qwen4exp_state_bind(slot, 0), 0);       /* already there: kept */
    ASSERT_INT_EQ(slot->pos, 1);
    ASSERT_INT_EQ((int)pn_qwen4exp_state_seq_gen(slot), (int)gen_slot);
    ASSERT_INT_EQ(pn_qwen4exp_state_bind(slot, 2), -1);      /* no such row */
    lg = model->forward(model, 6, holder);         /* takes the free sequence 1 */
    ASSERT_NOT_NULL(lg);
    if (lg)
        tm_free(lg);
    pn_state *other = pn_state_new(model);        /* none free: holds none */
    ASSERT_NOT_NULL(other);
    lg = model->forward(model, 7, other);          /* takes sequence 1 (unpinned), not pinned 0 */
    ASSERT_NOT_NULL(lg);
    if (lg)
        tm_free(lg);
    ASSERT_INT_EQ(holder->pos, 0);
    ASSERT_INT_EQ(slot->pos, 1);
    ASSERT_INT_EQ(pn_qwen4exp_engine_seqs(e, 1), -1);        /* sequence 1 is held */
    pn_state_free(other);
    ASSERT_INT_EQ(pn_qwen4exp_engine_seqs(e, 1), 0);
    ASSERT_INT_EQ(pn_qwen4exp_engine_n_seq(e), 1);
    pn_state_free(slot);
    pn_state_free(holder);
    pn_model_free(model);
}

static void test_scheduler_reserve_frees_the_registry_state(void) {
    pn_model *model = load_tiny();
    ASSERT_NOT_NULL(model);
    if (!model)
        return;
    ASSERT_INT_EQ(bs_slot_store_for(model), BS_SLOT_STORE_ENGINE_SEQ);
    pn_state *registry = pn_state_new(model);
    ASSERT_NOT_NULL(registry);
    tm_tensor *lg = model->forward(model, 5, registry);
    ASSERT_NOT_NULL(lg);
    if (lg)
        tm_free(lg);
    ASSERT_INT_EQ(bs_slots_reserve(model, N_SEQ, "tiny"), N_SEQ);
    ASSERT_INT_EQ(registry->pos, 0);               /* its sequence went to the slots */
    pn_state *slot[N_SEQ];
    for (int i = 0; i < N_SEQ; i++) {
        ASSERT_NOT_NULL(slot[i] = pn_state_new(model));
        ASSERT_TRUE(pn_qwen4exp_state_seq_gen(slot[i]) != 0);
    }
    for (int i = 0; i < N_SEQ; i++)
        ASSERT_INT_EQ(pn_qwen4exp_state_bind(slot[i], i), 0);
    lg = model->forward(model, 5, registry);       /* every sequence pinned: none to take */
    ASSERT_TRUE(lg == NULL);
    ASSERT_INT_EQ(slot[0]->pos, 0);
    for (int i = 0; i < N_SEQ; i++)
        pn_state_free(slot[i]);
    pn_state_free(registry);
    pn_model_free(model);
}

/* The tiny model on the dies QWEN4EXP_SLOTS_DIES names (the K80 layout), or NULL when unset. */
static pn_model *load_tiny_on_dies(void) {
    const char *env = getenv("QWEN4EXP_SLOTS_DIES");
    int dies[8], n = 0;
    for (const char *c = env; c && *c && n < 8;) {
        dies[n++] = atoi(c);
        c = strchr(c, ',');
        c = c ? c + 1 : NULL;
    }
    if (n == 0)
        return NULL;
    tiny_opts o = {0};
    tiny_paths p;
    if (qwen4exp_tiny_write(DIR, "tiny_dies", &o, &p) != 0)
        return NULL;
    pn_load_opts lo = { .ctx_cap = CAP };
    return pn_load_on(p.trunk, &lo, dies, n);
}

/* Finished pipelined rows waiting for their twins' steps (the twins step only when nothing is in
 * flight: decode_slots refuses while a group is). */
#define MAX_PEND 96
static struct {
    int n, conv[MAX_PEND], pos[MAX_PEND];
    float logits[MAX_PEND][TINY_N_VOCAB];
} g_pend;

/* One pipelined call: start the conversations conv[0 .. n) (each at its position); each finished
 * row's logits are kept for its twin; the finished conversations into fin[0 .. *n_fin). 0, or -1 on
 * a failed call, a row of no conversation or a position that did not advance by one. */
static int pipe_call(pn_model *model, pn_state **st, const int *conv, int n, int *fin, int *n_fin) {
    pn_state *rows[N_SEQ], *done[N_SEQ];
    uint32_t tok[N_SEQ];
    float *lo[N_SEQ];
    int nd = 0, before[N_SEQ];
    for (int c = 0; c < N_SEQ; c++)
        before[c] = st[c]->pos;
    for (int u = 0; u < n; u++) {
        rows[u] = st[conv[u]];
        tok[u] = token_of(conv[u], rows[u]->pos);
    }
    *n_fin = 0;
    if (pn_qwen4exp_decode_pipe(model, tok, rows, n, done, &nd, lo) != 0)
        return -1;
    for (int k = 0; k < nd; k++) {
        int c = 0;
        while (c < N_SEQ && st[c] != done[k])
            c++;
        if (c == N_SEQ || st[c]->pos != before[c] + 1 || g_pend.n == MAX_PEND)
            return -1;
        g_pend.conv[g_pend.n] = c;
        g_pend.pos[g_pend.n] = before[c];
        memcpy(g_pend.logits[g_pend.n++], lo[k], TINY_N_VOCAB * sizeof(float));
        fin[(*n_fin)++] = c;
    }
    return 0;
}

/* Step each kept row's twin (tw[c]) alone through decode_slots with the same token, in the order
 * the rows finished, and compare the bits. Nothing may be in flight. Returns the rows that differ,
 * or -1 when a twin step failed or was out of step. */
static int check_twins(pn_model *model, pn_state **tw) {
    int bad = 0;
    for (int i = 0; i < g_pend.n; i++) {
        const int c = g_pend.conv[i];
        if (tw[c]->pos != g_pend.pos[i])
            return -1;
        uint32_t t = token_of(c, tw[c]->pos);
        float *want;
        if (pn_qwen4exp_decode_slots(model, &t, &tw[c], 1, &want) != 0)
            return -1;
        bad += memcmp(g_pend.logits[i], want, TINY_N_VOCAB * sizeof(float)) != 0;
    }
    g_pend.n = 0;
    return bad;
}

/* Three conversations decoded by the pipe: each call starts every ready one (the first call only
 * {0}, so the groups alternate as {0} and {1, 2}); on the K80, call 12 drains and starts {2}
 * alone, regrouping to {2} and {0, 1}. Each finished row against its twin's batched step. */
static void pipelined_vs_twins(pn_model *model, bool want_flight) {
    pn_qwen4exp_engine *e = model->weights;
    g_pend.n = 0;
    ASSERT_INT_EQ(pn_qwen4exp_engine_seqs(e, 2 * N_SEQ), 0);
    ASSERT_TRUE(pn_qwen4exp_pipe_capable(model) == want_flight);
    pn_state *st[N_SEQ], *tw[N_SEQ];
    for (int c = 0; c < N_SEQ; c++) {
        ASSERT_NOT_NULL(st[c] = pn_state_new(model));
        ASSERT_NOT_NULL(tw[c] = pn_state_new(model));
    }
    uint32_t toks[N_TOTAL];
    for (int c = 0; c < N_SEQ; c++) {
        for (int t = 0; t < prompt_len[c]; t++)
            toks[t] = token_of(c, t);
        tm_tensor *a = pn_qwen4exp_prefill(model, toks, prompt_len[c], st[c]);
        tm_tensor *b = pn_qwen4exp_prefill(model, toks, prompt_len[c], tw[c]);
        ASSERT_NOT_NULL(a);
        ASSERT_NOT_NULL(b);
        tm_free(a);
        tm_free(b);
    }
    int ready[N_SEQ] = { 0, 1, 2 }, n_ready = N_SEQ, fin[N_SEQ], n_fin = 0;
    int bad = 0, failed = 0, calls = 0;
    for (int r = 0; r < 24; r++) {
        int start[N_SEQ], n_start = 0, keep = 0;
        if (r == 12 && want_flight) {   /* drain (the twins catch up), then {2} alone */
            failed += pipe_call(model, st, NULL, 0, fin, &n_fin) < 0;
            ASSERT_TRUE(!pn_qwen4exp_pipe_busy(model));
            const int rc = check_twins(model, tw);
            failed += rc < 0;
            bad += rc > 0 ? rc : 0;
            for (int k = 0; k < n_fin; k++)
                ready[n_ready++] = fin[k];
        }
        for (int k = 0; k < n_ready; k++) {
            const int c = ready[k];
            const bool now = st[c]->pos < N_TOTAL &&
                             (r == 0 ? c == 0 : r == 12 && want_flight ? c == 2 : true);
            if (now)
                start[n_start++] = c;
            else
                ready[keep++] = c;
        }
        n_ready = keep;
        failed += pipe_call(model, st, start, n_start, fin, &n_fin) < 0;
        calls++;
        if (!want_flight) {   /* the CPU reference holds nothing in flight */
            const int rc = check_twins(model, tw);
            failed += rc < 0;
            bad += rc > 0 ? rc : 0;
        }
        for (int k = 0; k < n_fin; k++)
            ready[n_ready++] = fin[k];
        if (want_flight && r == 5) {   /* a group in flight: everything else refuses */
            ASSERT_TRUE(pn_qwen4exp_pipe_busy(model));
            ASSERT_TRUE(n_start > 0 && n_ready > 0);
            if (n_start == 0 || n_ready == 0)
                continue;
            pn_state *other = st[ready[0]];   /* finished, not in flight */
            const int pos = other->pos;
            uint32_t t = 3;
            float *lo[1];
            ASSERT_INT_EQ(pn_qwen4exp_decode_slots(model, &t, &other, 1, lo), -1);
            ASSERT_TRUE(pn_qwen4exp_prefill(model, &t, 1, other) == NULL);
            ASSERT_TRUE(pn_qwen4exp_forward(model, t, other) == NULL);
            ASSERT_INT_EQ(pn_qwen4exp_checkpoint_save(other, 0), -1);
            pn_state *again[1] = { st[start[0]] }, *dn[N_SEQ];
            int nd = 0;
            ASSERT_INT_EQ(pn_qwen4exp_decode_pipe(model, &t, again, 1, dn, &nd, lo), -1);
            ASSERT_INT_EQ(other->pos, pos);
        }
    }
    failed += pipe_call(model, st, NULL, 0, fin, &n_fin) < 0;   /* drain */
    ASSERT_TRUE(!pn_qwen4exp_pipe_busy(model));
    const int rc = check_twins(model, tw);
    failed += rc < 0;
    bad += rc > 0 ? rc : 0;
    printf("  %s: %d pipelined calls, %d rows differ from their twins, %d calls failed\n",
           want_flight ? "K80" : "CPU reference", calls, bad, failed);
    ASSERT_INT_EQ(failed, 0);
    ASSERT_INT_EQ(bad, 0);
    for (int c = 0; c < N_SEQ; c++) {
        ASSERT_INT_EQ(st[c]->pos, tw[c]->pos);
        ASSERT_TRUE(st[c]->pos > prompt_len[c] + 4);
    }
    for (int c = 0; c < N_SEQ; c++) {
        pn_state_free(st[c]);
        pn_state_free(tw[c]);
    }
}

static void test_pipelined_decode_matches_the_batched_step(void) {
    pn_model *model = load_tiny();
    ASSERT_NOT_NULL(model);
    if (model)
        pipelined_vs_twins(model, false);
    pn_model_free(model);
    if (!getenv("QWEN4EXP_SLOTS_DIES"))
        return;
    model = load_tiny_on_dies();
    ASSERT_NOT_NULL(model);
    if (model)
        pipelined_vs_twins(model, true);
    pn_model_free(model);
}

int main(void) {
    printf("test_qwen4exp_slots\n");
    RUN_TEST(three_conversations_decode_together);
    RUN_TEST(bad_rows_are_refused);
    RUN_TEST(bind_takes_the_row);
    RUN_TEST(scheduler_reserve_frees_the_registry_state);
    RUN_TEST(pipelined_decode_matches_the_batched_step);
    TEST_REPORT();
    printf("test_qwen4exp_slots: %s (%d failing checks)\n", __ft_failed ? "FAIL" : "PASS", __ft_failed);
    return __ft_failed > 0 ? 1 : 0;
}
