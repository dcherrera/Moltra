/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 port plan 1.1: every qwen4exp.* hyperparameter the published Q8_0 file carries
 * (the metadata of ggml-org's published Qwen4-35B-A3B-Q8_0.gguf) is read from the
 * tiny GGUF, with the values the generator wrote. Optional: PN_QWEN4_HEADER_GGUF = a
 * header-only copy of the real file's metadata, checked against the census values.
 */
#include "lib/test.h"
#include "../src/models/qwen4exp.h"
#include "../src/formats/gguf_kv_write.h"
#include "qwen4exp_tiny.h"

#include <stdlib.h>
#include <string.h>

#define DIR "build/test_qwen4exp/hparams"

static void test_tiny_trunk_hparams(void) {
    tiny_opts o = {0};
    tiny_paths p;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "tiny", &o, &p), 0);
    pn_gguf_file *g = pn_gguf_open(p.trunk);
    ASSERT_NOT_NULL(g);
    pn_qwen4exp_hparams hp;
    memset(&hp, 0xAB, sizeof(hp));
    ASSERT_INT_EQ(pn_qwen4exp_read_hparams(g, &hp), 0);
    ASSERT_INT_EQ(hp.n_layer, TINY_N_LAYER);
    ASSERT_INT_EQ(hp.n_layer_all, TINY_N_LAYER);
    ASSERT_INT_EQ(hp.n_nextn, 0);
    ASSERT_INT_EQ(hp.n_embd, TINY_N_EMBD);
    ASSERT_INT_EQ(hp.n_vocab, TINY_N_VOCAB);
    ASSERT_INT_EQ(hp.n_ctx_train, 4096);
    ASSERT_INT_EQ(hp.n_head, TINY_N_HEAD);
    ASSERT_INT_EQ(hp.n_head_kv, TINY_N_HEAD_KV);
    ASSERT_INT_EQ(hp.head_dim_k, TINY_HEAD_DIM);
    ASSERT_INT_EQ(hp.head_dim_v, TINY_HEAD_DIM);
    ASSERT_INT_EQ(hp.rope_dim, TINY_ROPE_DIM);
    ASSERT_INT_EQ(hp.rope_sections[0], 2);
    ASSERT_INT_EQ(hp.rope_sections[1], 1);
    ASSERT_INT_EQ(hp.rope_sections[2], 1);
    ASSERT_INT_EQ(hp.rope_sections[3], 0);
    ASSERT_FLT_NEAR(hp.rope_theta, 1e7f, 1.0f);
    ASSERT_FLT_NEAR(hp.rms_eps, 1e-6f, 1e-12f);
    ASSERT_INT_EQ(hp.n_expert, TINY_N_EXPERT);
    ASSERT_INT_EQ(hp.n_expert_used, TINY_N_EXPERT_USED);
    ASSERT_INT_EQ(hp.expert_ff, TINY_EXPERT_FF);
    ASSERT_INT_EQ(hp.shared_ff, TINY_SHARED_FF);
    ASSERT_INT_EQ(hp.ssm_conv, TINY_SSM_CONV);
    ASSERT_INT_EQ(hp.ssm_state, TINY_SSM_STATE);
    ASSERT_INT_EQ(hp.ssm_n_group, TINY_SSM_GROUP);
    ASSERT_INT_EQ(hp.ssm_dt_rank, TINY_SSM_DT_RANK);
    ASSERT_INT_EQ(hp.ssm_inner, TINY_SSM_INNER);
    for (int il = 0; il < TINY_N_LAYER; il++)
        ASSERT_INT_EQ(hp.is_recurrent[il], (il + 1) % 4 != 0);
    ASSERT_INT_EQ(hp.hc_count, TINY_HC);
    ASSERT_INT_EQ(hp.hc_low_rank, TINY_HC_LR);
    ASSERT_INT_EQ(hp.idx_n_head, TINY_IDX_HEADS);
    ASSERT_INT_EQ(hp.idx_head_dim, TINY_IDX_DIM);
    ASSERT_INT_EQ(hp.idx_top_k, TINY_IDX_TOP_K);
    ASSERT_INT_EQ(hp.compress_ratio, TINY_COMPRESS);
    pn_gguf_close(g);
}

static void test_tiny_ple_hparams(void) {
    tiny_opts o = {0};
    tiny_paths p;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "tiny", &o, &p), 0);
    pn_gguf_file *g = pn_gguf_open(p.trunk);
    ASSERT_NOT_NULL(g);
    pn_qwen4exp_hparams hp;
    ASSERT_INT_EQ(pn_qwen4exp_read_hparams(g, &hp), 0);
    uint64_t mult[TINY_PLE_NGRAM], off[TINY_PLE_HEADS], vocab[TINY_PLE_HEADS];
    qwen4exp_tiny_ple_consts(mult, off, vocab);
    ASSERT_INT_EQ(hp.ple_layer, TINY_PLE_LAYER);
    ASSERT_INT_EQ(hp.ple_ngram, TINY_PLE_NGRAM);
    ASSERT_INT_EQ(hp.ple_heads_per_ngram, TINY_PLE_HPN);
    ASSERT_INT_EQ(hp.ple_n_heads, TINY_PLE_HEADS);
    ASSERT_INT_EQ(hp.ple_head_dim, TINY_PLE_DIM);
    ASSERT_INT_EQ(hp.ple_conv_kernel, TINY_PLE_CONV);
    ASSERT_INT_EQ(hp.ple_dilation, TINY_PLE_NGRAM);
    ASSERT_INT_EQ((int)hp.ple_eos, TINY_PLE_EOS);
    ASSERT_INT_EQ((int)hp.ple_image_token, TINY_IMAGE_TOKEN);
    /* uint64 hash constants: compare every bit, never through float */
    for (int i = 0; i < TINY_PLE_NGRAM; i++)
        ASSERT_TRUE(hp.ple_multipliers[i] == mult[i]);
    for (int h = 0; h < TINY_PLE_HEADS; h++) {
        ASSERT_TRUE(hp.ple_head_offsets[h] == off[h]);
        ASSERT_TRUE(hp.ple_head_vocab[h] == vocab[h]);
    }
    ASSERT_TRUE(hp.ple_rows_min == off[TINY_PLE_HEADS - 1] + vocab[TINY_PLE_HEADS - 1]);
    pn_gguf_close(g);
}

static void test_mtp_file_layer_counts(void) {
    tiny_opts o = { .mtp_file = 1 };
    tiny_paths p;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "tinymtp", &o, &p), 0);
    pn_gguf_file *g = pn_gguf_open(p.mtp);
    ASSERT_NOT_NULL(g);
    pn_qwen4exp_hparams hp;
    ASSERT_INT_EQ(pn_qwen4exp_read_hparams(g, &hp), 0);
    ASSERT_INT_EQ(hp.n_layer_all, TINY_N_LAYER + 1);
    ASSERT_INT_EQ(hp.n_nextn, 1);
    ASSERT_INT_EQ(hp.n_layer, TINY_N_LAYER);
    ASSERT_INT_EQ(hp.is_recurrent[TINY_N_LAYER], 0);
    pn_gguf_close(g);
}

/* A file with only the arch key: every missing key is an error, not a zero. */
static void test_missing_keys_fail(void) {
    ft_gguf_kv_buffer kv = {0};
    ft_gguf_kv_add_string(&kv, "general.architecture", "qwen4exp");
    ASSERT_INT_EQ(ft_gguf_write_file(DIR "/empty.gguf", kv.bytes, kv.used, kv.count, NULL, 0, 32),
                  FT_GGUF_WRITE_OK);
    ft_gguf_kv_free(&kv);
    pn_gguf_file *g = pn_gguf_open(DIR "/empty.gguf");
    ASSERT_NOT_NULL(g);
    pn_qwen4exp_hparams hp;
    ASSERT_INT_EQ(pn_qwen4exp_read_hparams(g, &hp), -1);
    pn_gguf_close(g);
}

/* The real file's metadata (census values), when a header-only copy is given. */
static void test_real_header_census(void) {
    const char *path = getenv("PN_QWEN4_HEADER_GGUF");
    if (!path || !*path) {
        printf("  SKIP real header (PN_QWEN4_HEADER_GGUF unset)\n");
        return;
    }
    pn_gguf_file *g = pn_gguf_open(path);
    ASSERT_NOT_NULL(g);
    pn_qwen4exp_hparams hp;
    ASSERT_INT_EQ(pn_qwen4exp_read_hparams(g, &hp), 0);
    ASSERT_INT_EQ(hp.n_layer, 40);
    ASSERT_INT_EQ(hp.n_embd, 2048);
    ASSERT_INT_EQ(hp.n_vocab, 248320);
    ASSERT_INT_EQ(hp.n_ctx_train, 1048576);
    ASSERT_INT_EQ(hp.head_dim_k, 256);
    ASSERT_INT_EQ(hp.rope_dim, 64);
    ASSERT_INT_EQ(hp.n_expert, 256);
    ASSERT_INT_EQ(hp.hc_low_rank, 256);
    ASSERT_INT_EQ(hp.idx_top_k, 2048);
    ASSERT_INT_EQ(hp.compress_ratio, 4);
    ASSERT_INT_EQ(hp.ple_layer, 1);
    ASSERT_INT_EQ(hp.ple_n_heads, 16);
    ASSERT_INT_EQ(hp.ple_head_dim, 128);
    ASSERT_INT_EQ((int)hp.ple_eos, 248044);
    ASSERT_TRUE(hp.ple_multipliers[0] == 23703573157769ull);
    ASSERT_TRUE(hp.ple_multipliers[2] == 8052911324071ull);
    ASSERT_TRUE(hp.ple_head_offsets[15] == 150002747ull);
    ASSERT_TRUE(hp.ple_head_vocab[15] == 10000339ull);
    ASSERT_TRUE(hp.ple_rows_min == 160003086ull);
    pn_gguf_close(g);
}

int main(void) {
    printf("test_qwen4exp_hparams\n");
    RUN_TEST(tiny_trunk_hparams);
    RUN_TEST(tiny_ple_hparams);
    RUN_TEST(mtp_file_layer_counts);
    RUN_TEST(missing_keys_fail);
    RUN_TEST(real_header_census);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
