/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 port plan 1.2: the qwen4exp name map binds every tensor in both layouts (the
 * published merged/split choice and every pair flipped), the two layouts hold the same
 * rows, a missing tensor fails the load with its name on stderr, and the MTP block binds
 * from its own file.
 */
#include "lib/test.h"
#include "../src/models/qwen4exp.h"
#include "../src/formats/gguf_dequant.h"
#include "qwen4exp_tiny.h"
#include "stderr_capture.h"

#include <string.h>

#define DIR "build/test_qwen4exp/names"
#define ERR DIR "/stderr.txt"

static size_t row_bytes(const pn_qwen4exp_tensor *t) {
    return pn_gguf_type_size(t->type, (size_t)t->ne[0]);
}

/* Row r of t (rows counted over every dim past ne[0]). */
static const uint8_t *row(const pn_qwen4exp_tensor *t, uint64_t r) {
    return (const uint8_t *)t->data + r * row_bytes(t);
}

typedef struct {
    pn_gguf_file *g;
    pn_qwen4exp_model *m;
} loaded;

static loaded load_form(const char *base, int flip) {
    loaded l = {0};
    tiny_opts o = { .flip_pairs = flip };
    tiny_paths p;
    if (qwen4exp_tiny_write(DIR, base, &o, &p) != 0)
        return l;
    l.g = pn_gguf_open(p.trunk);
    if (l.g)
        l.m = pn_qwen4exp_load(l.g, NULL);
    return l;
}

static void unload(loaded *l) {
    pn_qwen4exp_free(l->m);
    if (l->g)
        pn_gguf_close(l->g);
}

static void test_published_layout_binds(void) {
    loaded a = load_form("pub", 0);
    ASSERT_NOT_NULL(a.m);
    if (!a.m)
        return;
    const pn_qwen4exp_layer *gdn = &a.m->layers[0], *qsa = &a.m->layers[3];
    ASSERT_NOT_NULL(gdn->attn_qkv_gate.data);
    ASSERT_NULL(gdn->attn_qkv.data);
    ASSERT_NOT_NULL(gdn->ssm_beta_alpha.data);
    ASSERT_NOT_NULL(gdn->hc_attn_down_inject.data);
    ASSERT_NOT_NULL(gdn->ssm_a.data);
    ASSERT_NOT_NULL(gdn->ffn_gate_exps.data);
    ASSERT_NULL(gdn->ffn_gate_up_exps.data);
    ASSERT_NOT_NULL(qsa->attn_q.data);
    ASSERT_NULL(qsa->attn_qkv.data);
    ASSERT_NOT_NULL(qsa->idx_k_norm.data);
    ASSERT_NULL(qsa->ssm_out.data);
    ASSERT_NOT_NULL(a.m->layers[TINY_PLE_LAYER].ple_conv1d.data);
    ASSERT_NULL(a.m->layers[0].ple_key.data);
    ASSERT_NOT_NULL(a.m->output_hc_up.data);
    ASSERT_NOT_NULL(a.m->engram.data);
    ASSERT_INT_EQ((int)a.m->engram.ne[1], TINY_PLE_ROWS);
    ASSERT_INT_EQ(a.m->has_mtp, 0);
    ASSERT_INT_EQ(a.m->layers[0].attn_qkv_gate.type, GGUF_QUANT_Q8_0);
    ASSERT_INT_EQ(a.m->layers[0].hc_attn_up.type, GGUF_QUANT_BF16);
    unload(&a);
}

static void test_flipped_layout_binds(void) {
    loaded b = load_form("flip", 1);
    ASSERT_NOT_NULL(b.m);
    if (!b.m)
        return;
    const pn_qwen4exp_layer *gdn = &b.m->layers[0], *qsa = &b.m->layers[3];
    ASSERT_NULL(gdn->attn_qkv_gate.data);
    ASSERT_NOT_NULL(gdn->attn_qkv.data);
    ASSERT_NOT_NULL(gdn->attn_gate.data);
    ASSERT_NOT_NULL(gdn->ssm_beta.data);
    ASSERT_NOT_NULL(gdn->ssm_alpha.data);
    ASSERT_NOT_NULL(gdn->hc_ffn_down.data);
    ASSERT_NOT_NULL(gdn->hc_ffn_inject.data);
    ASSERT_NOT_NULL(gdn->ffn_gate_up_exps.data);
    ASSERT_NOT_NULL(qsa->attn_qkv.data);
    ASSERT_NULL(qsa->attn_q.data);
    unload(&b);
}

/* Merged row r == the matching half's row, byte for byte. */
static int rows_match(const pn_qwen4exp_tensor *merged, uint64_t r0,
                      const pn_qwen4exp_tensor *half, uint64_t n_rows) {
    if (!merged->data || !half->data || row_bytes(merged) != row_bytes(half))
        return 0;
    for (uint64_t r = 0; r < n_rows; r++)
        if (memcmp(row(merged, r0 + r), row(half, r), row_bytes(half)) != 0)
            return 0;
    return 1;
}

static void test_layouts_hold_same_rows(void) {
    loaded a = load_form("pub", 0), b = load_form("flip", 1);
    ASSERT_NOT_NULL(a.m);
    ASSERT_NOT_NULL(b.m);
    if (!a.m || !b.m)
        return;
    const uint64_t qkv = 2 * TINY_SSM_STATE * TINY_SSM_GROUP + TINY_SSM_INNER;
    const pn_qwen4exp_layer *ag = &a.m->layers[0], *bg = &b.m->layers[0];
    ASSERT_TRUE(rows_match(&ag->attn_qkv_gate, 0, &bg->attn_qkv, qkv));
    ASSERT_TRUE(rows_match(&ag->attn_qkv_gate, qkv, &bg->attn_gate, TINY_SSM_INNER));
    ASSERT_TRUE(rows_match(&ag->ssm_beta_alpha, 0, &bg->ssm_beta, TINY_SSM_DT_RANK));
    ASSERT_TRUE(rows_match(&ag->ssm_beta_alpha, TINY_SSM_DT_RANK, &bg->ssm_alpha,
                           TINY_SSM_DT_RANK));
    ASSERT_TRUE(rows_match(&ag->hc_attn_down_inject, 0, &bg->hc_attn_down, TINY_HC_LR));
    ASSERT_TRUE(rows_match(&ag->hc_attn_down_inject, TINY_HC_LR, &bg->hc_attn_inject, TINY_HC));
    const pn_qwen4exp_layer *aq = &a.m->layers[7], *bq = &b.m->layers[7];
    const uint64_t q = 2 * TINY_HEAD_DIM * TINY_N_HEAD, kv = TINY_HEAD_DIM * TINY_N_HEAD_KV;
    ASSERT_TRUE(rows_match(&bq->attn_qkv, 0, &aq->attn_q, q));
    ASSERT_TRUE(rows_match(&bq->attn_qkv, q, &aq->attn_k, kv));
    ASSERT_TRUE(rows_match(&bq->attn_qkv, q + kv, &aq->attn_v, kv));
    /* expert e of the merged gate|up = rows [2e*ff, 2e*ff+ff) gate, then ff up */
    for (uint64_t e = 0; e < TINY_N_EXPERT; e++) {
        const pn_qwen4exp_tensor *gu = &b.m->layers[2].ffn_gate_up_exps;
        pn_qwen4exp_tensor g = a.m->layers[2].ffn_gate_exps, u = a.m->layers[2].ffn_up_exps;
        g.data = row(&g, e * TINY_EXPERT_FF);
        u.data = row(&u, e * TINY_EXPERT_FF);
        ASSERT_TRUE(rows_match(gu, 2 * e * TINY_EXPERT_FF, &g, TINY_EXPERT_FF));
        ASSERT_TRUE(rows_match(gu, (2 * e + 1) * TINY_EXPERT_FF, &u, TINY_EXPERT_FF));
    }
    unload(&a);
    unload(&b);
}

/* Each omitted tensor fails the load and is named on stderr. */
static void test_missing_tensor_named(void) {
    static const char *const names[] = {
        "blk.3.indexer.k_norm.weight", "blk.1.ple_conv1d.weight", "output_hc_up.weight",
        "blk.0.ssm_a", "blk.5.ssm_dt.bias", "blk.6.ffn_down_shexp.weight",
        "blk.2.hc_ffn_norm.weight", "per_layer_token_embd.weight", "token_embd.weight",
        "blk.7.attn_output.weight", "blk.4.attn_qkv_gate.weight",
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        tiny_opts o = { .omit = names[i] };
        tiny_paths p;
        ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "omit", &o, &p), 0);
        pn_gguf_file *g = pn_gguf_open(p.trunk);
        ASSERT_NOT_NULL(g);
        char err[4096];
        int saved = stderr_capture_begin(ERR);
        pn_qwen4exp_model *m = pn_qwen4exp_load(g, NULL);
        stderr_capture_end(saved, ERR, err, sizeof(err));
        ASSERT_NULL(m);
        if (!strstr(err, names[i]))
            printf("    stderr for %s: %s\n", names[i], err);
        ASSERT_NOT_NULL(strstr(err, names[i]));
        pn_qwen4exp_free(m);
        pn_gguf_close(g);
    }
}

static void test_mtp_file_binds(void) {
    tiny_opts o = { .mtp_file = 1 };
    tiny_paths p;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "mtp", &o, &p), 0);
    pn_gguf_file *g = pn_gguf_open(p.trunk), *mg = pn_gguf_open(p.mtp);
    ASSERT_NOT_NULL(g);
    ASSERT_NOT_NULL(mg);
    pn_qwen4exp_model *m = pn_qwen4exp_load(g, NULL);
    ASSERT_NOT_NULL(m);
    if (!m)
        return;
    ASSERT_INT_EQ(pn_qwen4exp_bind_mtp_file(m, mg), 0);
    ASSERT_INT_EQ(m->has_mtp, 1);
    ASSERT_NOT_NULL(m->mtp.eh_proj.data);
    ASSERT_NOT_NULL(m->mtp.hnorm.data);
    ASSERT_NOT_NULL(m->mtp.hc_head_up.data);
    ASSERT_NOT_NULL(m->mtp.attn_q.data);
    ASSERT_NOT_NULL(m->mtp.idx_q_proj.data);
    ASSERT_NOT_NULL(m->mtp.ffn_down_exps.data);
    ASSERT_INT_EQ((int)m->mtp.eh_proj.ne[0], 2 * TINY_N_EMBD);
    pn_qwen4exp_free(m);   /* closes mg */
    pn_gguf_close(g);
}

static void test_mtp_file_missing_tensor_named(void) {
    tiny_opts o = { .mtp_file = 1, .omit = "blk.8.nextn.hnorm.weight" };
    tiny_paths p;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "mtpomit", &o, &p), 0);
    pn_gguf_file *g = pn_gguf_open(p.trunk), *mg = pn_gguf_open(p.mtp);
    pn_qwen4exp_model *m = pn_qwen4exp_load(g, NULL);
    ASSERT_NOT_NULL(m);
    if (!m)
        return;
    char err[4096];
    int saved = stderr_capture_begin(ERR);
    int rc = pn_qwen4exp_bind_mtp_file(m, mg);
    stderr_capture_end(saved, ERR, err, sizeof(err));
    ASSERT_INT_EQ(rc, -1);
    ASSERT_INT_EQ(m->has_mtp, 0);
    ASSERT_NOT_NULL(strstr(err, "blk.8.nextn.hnorm.weight"));
    pn_qwen4exp_free(m);
    pn_gguf_close(mg);
    pn_gguf_close(g);
}

int main(void) {
    printf("test_qwen4exp_names\n");
    RUN_TEST(published_layout_binds);
    RUN_TEST(flipped_layout_binds);
    RUN_TEST(layouts_hold_same_rows);
    RUN_TEST(missing_tensor_named);
    RUN_TEST(mtp_file_binds);
    RUN_TEST(mtp_file_missing_tensor_named);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
