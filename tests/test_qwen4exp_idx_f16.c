/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * The CPU reference's f16 indexer option (the K80 runner's idx_f16 = 1, llama.cpp's cache type):
 * on the tiny model's first sparse-attention layer, 48 tokens (12 blocks, past the 2-block
 * budget), every stored raw and pooled indexer key is f16-representable with the option on;
 * with it off some are not (so the check can fail), and the pooled keys differ. A session
 * refuses the option once it has stepped.
 */
#include "lib/test.h"
#include "../src/models/qwen4exp.h"
#include "../src/models/qwen4exp_forward.h"
#include "../src/oracle/oracle_ops.h"
#include "../src/formats/gguf.h"
#include "qwen4exp_tiny.h"

#include <stdlib.h>
#include <string.h>

#define DIR "build/test_qwen4exp/idx_f16"
#define N_TOK 48
#define N_BLK (N_TOK / TINY_COMPRESS)

static pn_gguf_file *g_g;
static pn_qwen4exp_model *g_m;

static int load(void) {
    tiny_opts o = { 0 };
    tiny_paths p;
    if (qwen4exp_tiny_write(DIR, "m", &o, &p) != 0 || !(g_g = pn_gguf_open(p.trunk)) ||
        !(g_m = pn_qwen4exp_load(g_g, NULL)))
        return -1;
    return 0;
}

static int first_qsa_layer(void) {
    for (int il = 0; il < g_m->hp.n_layer; il++)
        if (!g_m->hp.is_recurrent[il])
            return il;
    return -1;
}

/* Count stored keys (raw rows [0, N_TOK), pooled rows [0, N_BLK)) that f16 would change. */
static int run_layer(int idx_f16, float *pool_out, int *not_f16) {
    const pn_qwen4exp_hparams *hp = &g_m->hp;
    const int il = first_qsa_layer(), d = hp->idx_head_dim;
    pn_qwen4exp_qsa_state st;
    if (il < 0 || pn_qwen4exp_qsa_init(&st, hp, il, N_TOK) != 0)
        return -1;
    st.idx_f16 = idx_f16;
    float *scratch = calloc(pn_qwen4exp_qsa_scratch_floats(hp, N_TOK), sizeof(float));
    float x[TINY_N_EMBD], out[TINY_N_EMBD];
    int rc = scratch ? 0 : -1;
    srand(7);
    for (int t = 0; t < N_TOK && rc == 0; t++) {
        for (int i = 0; i < TINY_N_EMBD; i++)
            x[i] = (float)rand() / (float)RAND_MAX * 2.0f - 1.0f;
        rc = pn_qwen4exp_qsa_step(g_m, &st, x, NULL, NULL, out, scratch);
    }
    *not_f16 = 0;
    for (int i = 0; rc == 0 && i < N_TOK * d; i++)
        *not_f16 += pn_oracle_round_fp16(st.idx_raw[i]) != st.idx_raw[i];
    for (int i = 0; rc == 0 && i < N_BLK * d; i++)
        *not_f16 += pn_oracle_round_fp16(st.idx_pool[i]) != st.idx_pool[i];
    if (rc == 0)
        memcpy(pool_out, st.idx_pool, (size_t)N_BLK * d * sizeof(float));
    free(scratch);
    pn_qwen4exp_qsa_free(&st);
    return rc;
}

static void test_keys_rounded_to_f16(void) {
    static float pool_on[N_BLK * TINY_IDX_DIM], pool_off[N_BLK * TINY_IDX_DIM];
    int on = -1, off = -1;
    ASSERT_INT_EQ(run_layer(1, pool_on, &on), 0);
    ASSERT_INT_EQ(run_layer(0, pool_off, &off), 0);
    printf("    keys not f16-representable: on %d, off %d (of %d)\n", on, off,
           (N_TOK + N_BLK) * TINY_IDX_DIM);
    ASSERT_INT_EQ(on, 0);
    ASSERT_TRUE(off > 0);
    ASSERT_TRUE(memcmp(pool_on, pool_off, sizeof(pool_on)) != 0);
}

static void test_session_refuses_after_step(void) {
    pn_qwen4exp_session *s = pn_qwen4exp_session_new(g_m, N_TOK);
    ASSERT_TRUE(s != NULL);
    ASSERT_INT_EQ(pn_qwen4exp_session_set_idx_f16(s, 1), 0);
    ASSERT_INT_EQ(pn_qwen4exp_session_step(s, 11, NULL, NULL), 0);
    ASSERT_INT_EQ(pn_qwen4exp_session_set_idx_f16(s, 0), -1);
    pn_qwen4exp_session_free(s);
}

int main(void) {
    printf("test_qwen4exp_idx_f16\n");
    if (load() != 0) {
        printf("  tiny model load failed\n");
        return 1;
    }
    RUN_TEST(keys_rounded_to_f16);
    RUN_TEST(session_refuses_after_step);
    pn_qwen4exp_free(g_m);
    pn_gguf_close(g_g);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
