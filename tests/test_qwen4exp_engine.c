/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 port 6.4: the engine loads a qwen4exp GGUF (tiny model, CPU reference) and serves it
 * through the same pn_model / pn_state / pn_forward_fn seam every other arch uses.
 *   - the loaded model reports the config, the chat style and "not on an accelerator";
 *   - model->forward on a state gives the bits of the direct session, token for token;
 *   - the model holds ONE sequence: a second state is valid but holds none; when it runs it takes
 *     the sequence over (the first drops to position 0, its next run takes it back);
 *   - pn_state_reset starts the sequence over (same tokens, same logits);
 *   - a state that does not hold the sequence, or whose position drifted, gets NULL;
 *   - the sequence cap is the window admission promises, and the sequence refuses past it;
 *   - a K80 load of Q8_0 HC mixers / experts is refused when the build's PTX lacks the Q8_0 HC /
 *     moe_q80h kernels (a stale fc_cuda_ptx.h), never run widened.
 */
#include "lib/test.h"
#include "../src/core/chat.h"
#include "../src/core/engine.h"
#include "../src/core/mem/pn_session_host_fit.h"
#include "../src/core/session_snapshot.h"
#include "../src/formats/gguf.h"
#include "../src/models/qwen4exp.h"
#include "../src/models/qwen4exp_forward.h"
#include "../src/models/qwen4exp_serve.h"
#include "qwen4exp_tiny.h"

#include <stdlib.h>
#include <string.h>

#define DIR "build/test_qwen4exp/engine"
#define CAP 40
#define N_TOK 24

static uint32_t token_at(int t) {
    return t == 9 ? TINY_PLE_EOS : (uint32_t)(t * 37 + 11) % TINY_N_VOCAB;
}

static pn_model *load_tiny(void) {
    tiny_opts o = {0};
    tiny_paths p;
    if (qwen4exp_tiny_write(DIR, "tiny", &o, &p) != 0)
        return NULL;
    pn_load_opts lo = { .ctx_cap = CAP, .cpu_only = true };
    return pn_load_ex(p.trunk, &lo);
}

/* The direct CPU session's logits for tokens 0..n-1, at the engine's default KV type. */
static int reference_logits(float *out, int n) {
    tiny_opts o = {0};
    tiny_paths p;
    pn_gguf_file *g = NULL;
    pn_qwen4exp_model *m = NULL;
    pn_qwen4exp_session *s = NULL;
    int rc = -1;
    if (qwen4exp_tiny_write(DIR, "ref", &o, &p) != 0 || !(g = pn_gguf_open(p.trunk)) ||
        !(m = pn_qwen4exp_load(g, NULL)) || !(s = pn_qwen4exp_session_new(m, CAP)) ||
        pn_qwen4exp_session_set_kv_type(s, pn_qwen4exp_kv_type_of(PN_KV_FORMAT_DEFAULT)) != 0)
        goto out;
    rc = 0;
    for (int t = 0; t < n && rc == 0; t++)
        rc = pn_qwen4exp_session_step(s, token_at(t), out + (size_t)t * TINY_N_VOCAB, NULL);
out:
    pn_qwen4exp_session_free(s);
    pn_qwen4exp_free(m);
    pn_gguf_close(g);
    return rc;
}

static int run_through_engine(pn_model *model, pn_state *state, float *out, int n) {
    for (int t = 0; t < n; t++) {
        tm_tensor *logits = model->forward(model, token_at(t), state);
        if (!logits)
            return -1;
        memcpy(out + (size_t)t * TINY_N_VOCAB, tm_data_f32(logits), TINY_N_VOCAB * sizeof(float));
        tm_free(logits);
    }
    return 0;
}

static void test_loaded_model_describes_itself(void) {
    pn_model *model = load_tiny();
    ASSERT_NOT_NULL(model);
    if (!model)
        return;
    ASSERT_INT_EQ(model->config.arch, PN_ARCH_QWEN4EXP);
    ASSERT_INT_EQ(model->config.n_vocab, TINY_N_VOCAB);
    ASSERT_INT_EQ(model->config.n_layer, TINY_N_LAYER);
    ASSERT_INT_EQ(model->config.ctx_cap, CAP);
    ASSERT_TRUE(!pn_model_on_accelerator(model));
    /* the serve preflight must not charge a host KV ring for it (j-0764 refused 12.2 GiB at 131072) */
    ASSERT_INT_EQ((int)pn_session_host_bytes(&model->config), 0);
    ASSERT_TRUE(pn_session_snapshot_supported(PN_ARCH_QWEN4EXP));
    ASSERT_NOT_NULL(model->tokenizer);
    ASSERT_TRUE(pn_get_forward_fn(PN_ARCH_QWEN4EXP) == model->forward);
    pn_model_free(model);
}

static void test_forward_equals_the_direct_session(void) {
    static float want[N_TOK * TINY_N_VOCAB], got[N_TOK * TINY_N_VOCAB];
    ASSERT_INT_EQ(reference_logits(want, N_TOK), 0);
    pn_model *model = load_tiny();
    ASSERT_NOT_NULL(model);
    if (!model)
        return;
    pn_state *state = pn_state_new(model);
    ASSERT_NOT_NULL(state);
    ASSERT_INT_EQ(run_through_engine(model, state, got, N_TOK), 0);
    ASSERT_INT_EQ(state->pos, N_TOK);
    ASSERT_TRUE(memcmp(want, got, sizeof(want)) == 0);
    pn_state_free(state);
    pn_model_free(model);
}

static void test_one_sequence_at_a_time(void) {
    static float want[N_TOK * TINY_N_VOCAB], got[N_TOK * TINY_N_VOCAB];
    ASSERT_INT_EQ(reference_logits(want, N_TOK), 0);
    pn_model *model = load_tiny();
    ASSERT_NOT_NULL(model);
    if (!model)
        return;
    pn_state *first = pn_state_new(model);
    ASSERT_NOT_NULL(first);
    const unsigned gen0 = pn_qwen4exp_state_seq_gen(first);
    ASSERT_TRUE(gen0 != 0);
    ASSERT_INT_EQ(run_through_engine(model, first, got, 3), 0);
    pn_state *second = pn_state_new(model);       /* valid, holds no sequence yet */
    ASSERT_NOT_NULL(second);
    ASSERT_INT_EQ((int)pn_qwen4exp_state_seq_gen(second), 0);
    ASSERT_INT_EQ(run_through_engine(model, second, got, N_TOK), 0);   /* takes it over, empty */
    ASSERT_TRUE(memcmp(want, got, sizeof(want)) == 0);
    ASSERT_INT_EQ(first->pos, 0);                 /* displaced */
    ASSERT_INT_EQ((int)pn_qwen4exp_state_seq_gen(first), 0);
    ASSERT_TRUE(pn_qwen4exp_state_seq_gen(second) != gen0);
    ASSERT_INT_EQ(run_through_engine(model, first, got, N_TOK), 0);    /* and back */
    ASSERT_TRUE(memcmp(want, got, sizeof(want)) == 0);
    ASSERT_INT_EQ(second->pos, 0);
    pn_state_free(first);
    pn_state_free(second);
    pn_model_free(model);
}

static void test_reset_restarts_the_sequence(void) {
    static float a[N_TOK * TINY_N_VOCAB], b[N_TOK * TINY_N_VOCAB];
    pn_model *model = load_tiny();
    ASSERT_NOT_NULL(model);
    if (!model)
        return;
    pn_state *state = pn_state_new(model);
    ASSERT_NOT_NULL(state);
    ASSERT_INT_EQ(run_through_engine(model, state, a, N_TOK), 0);
    pn_state_reset(state);
    ASSERT_INT_EQ(state->pos, 0);
    ASSERT_INT_EQ(run_through_engine(model, state, b, N_TOK), 0);
    ASSERT_TRUE(memcmp(a, b, sizeof(a)) == 0);
    pn_state_free(state);
    pn_model_free(model);
}

static void test_a_foreign_or_drifted_state_gets_null(void) {
    pn_model *model = load_tiny();
    ASSERT_NOT_NULL(model);
    if (!model)
        return;
    pn_state *state = pn_state_new(model);
    ASSERT_NOT_NULL(state);
    tm_tensor *ok = model->forward(model, 5, state);
    ASSERT_NOT_NULL(ok);
    if (ok)
        tm_free(ok);
    state->pos = 0;                               /* a rewind the sequence cannot follow */
    ASSERT_TRUE(model->forward(model, 5, state) == NULL);
    state->pos = 1;
    pn_state stranger;
    memset(&stranger, 0, sizeof(stranger));
    stranger.pos = 1;                             /* the sequence's own position */
    ASSERT_TRUE(model->forward(model, 5, &stranger) == NULL);
    pn_state_free(state);
    pn_model_free(model);
}

static void test_sequence_refuses_past_its_cap(void) {
    pn_model *model = load_tiny();
    ASSERT_NOT_NULL(model);
    if (!model)
        return;
    pn_state *state = pn_state_new(model);
    ASSERT_NOT_NULL(state);
    int made = 0;
    for (int t = 0; t < CAP + 5; t++) {
        tm_tensor *logits = model->forward(model, token_at(t), state);
        if (!logits)
            break;
        tm_free(logits);
        made++;
    }
    ASSERT_INT_EQ(made, CAP);
    pn_state_free(state);
    pn_model_free(model);
}

static void test_k80_load_needs_the_q80_kernels(void) {
    char why[200] = "";
    ASSERT_INT_EQ(pn_qwen4exp_k80_kernels_check(true, true, true, true, why, sizeof(why)), 0);
    ASSERT_INT_EQ(pn_qwen4exp_k80_kernels_check(false, false, false, false, why, sizeof(why)), 0);
    ASSERT_INT_EQ(pn_qwen4exp_k80_kernels_check(false, false, true, true, why, sizeof(why)), 0);
    ASSERT_INT_EQ(pn_qwen4exp_k80_kernels_check(true, false, true, true, why, sizeof(why)), -1);
    ASSERT_TRUE(strstr(why, "Q8_0 HC kernels") != NULL && strstr(why, "PN_PTX_REGEN") != NULL);
    ASSERT_INT_EQ(pn_qwen4exp_k80_kernels_check(true, true, true, false, why, sizeof(why)), -1);
    ASSERT_TRUE(strstr(why, "no moe_q80h kernels") != NULL);
    ASSERT_INT_EQ(pn_qwen4exp_k80_kernels_check(true, false, true, false, why, sizeof(why)), -1);
    ASSERT_TRUE(strstr(why, "Q8_0 HC and moe_q80h") != NULL);
}

int main(void) {
    printf("test_qwen4exp_engine\n");
    RUN_TEST(loaded_model_describes_itself);
    RUN_TEST(forward_equals_the_direct_session);
    RUN_TEST(one_sequence_at_a_time);
    RUN_TEST(reset_restarts_the_sequence);
    RUN_TEST(a_foreign_or_drifted_state_gets_null);
    RUN_TEST(sequence_refuses_past_its_cap);
    RUN_TEST(k80_load_needs_the_q80_kernels);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
