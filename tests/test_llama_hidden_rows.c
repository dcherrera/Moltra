/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_llama_hidden_rows.c
 * @brief  pn_llama_hidden_rows on a tiny synthetic Qwen3 (4 layers, Q8_0, qk-norm, GQA, tied head):
 *         the last row through all layers, final-normed, is byte-equal to pn_llama_last_hidden; an
 *         early exit after 2 layers is byte-equal to the full stack of a 2-layer copy of the same
 *         weights; and the prefill logits path is unchanged (equal to the verify path's last row).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "lib/test.h"
#include "tt/convert/ft_gguf_write.h"

#include "../include/moltra.h"
#include "../src/accel/simd.h"
#include "../src/core/engine.h"
#include "../src/formats/gguf_encode.h"
#include "../src/formats/gguf_kv_write.h"
#include "../src/models/llama.h"

#define D 64
#define FF 128
#define NH 4
#define NKV 2
#define HD 16
#define VOCAB 40
#define MAXT 64

static float rnd(unsigned *s) {
    *s = *s * 1664525u + 1013904223u;
    return ((float)((*s >> 8) & 0xffff) / 32768.0f - 1.0f) * 0.2f;
}

typedef struct {
    char name[MAXT][64];
    void *data[MAXT];
    ft_gguf_write_tensor t[MAXT];
    int n;
} tiny_tensors;

/* A Q8_0 [rows][cols] tensor (GGUF dims cols, rows) of seeded values; norm = 1 + small. */
static void add_q8(tiny_tensors *tt, const char *name, int rows, int cols, unsigned seed) {
    float *f = malloc((size_t)rows * cols * 4);
    void *q = malloc((size_t)rows * cols / 32 * PN_Q8_0_BLOCK_BYTES);
    for (int i = 0; i < rows * cols; i++)
        f[i] = rnd(&seed);
    pn_encode_q8_0(f, q, (size_t)rows * cols);
    free(f);
    snprintf(tt->name[tt->n], 64, "%s", name);
    tt->data[tt->n] = q;
    tt->t[tt->n] = (ft_gguf_write_tensor){ tt->name[tt->n], 2, { (uint64_t)cols, (uint64_t)rows, 0, 0 }, 8, q,
                                           (uint64_t)rows * cols / 32 * PN_Q8_0_BLOCK_BYTES, NULL, NULL };
    tt->n++;
}

static void add_norm(tiny_tensors *tt, const char *name, int n, unsigned seed) {
    float *f = malloc((size_t)n * 4);
    for (int i = 0; i < n; i++)
        f[i] = 1.0f + rnd(&seed);
    snprintf(tt->name[tt->n], 64, "%s", name);
    tt->data[tt->n] = f;
    tt->t[tt->n] = (ft_gguf_write_tensor){ tt->name[tt->n], 1, { (uint64_t)n, 0, 0, 0 }, 0, f, (uint64_t)n * 4, NULL, NULL };
    tt->n++;
}

/* The tiny model with `layers` layers; layer i's weights depend only on i, so a 2-layer file is the
 * first two layers of the 4-layer one. */
static int write_tiny(const char *path, int layers) {
    static const char *const toks[VOCAB] = { "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n",
                                             "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "0", "1",
                                             "2", "3", "4", "5", "6", "7", "8", "9", ".", ",", "<|im_end|>", "<|endoftext|>" };
    tiny_tensors tt = { .n = 0 };
    add_q8(&tt, "token_embd.weight", VOCAB, D, 1);
    add_norm(&tt, "output_norm.weight", D, 2);
    for (int l = 0; l < layers; l++) {
        char n[64];
        const unsigned s = 100u * (unsigned)(l + 1);
#define LNAME(sfx) (snprintf(n, sizeof(n), "blk.%d." sfx, l), n)
        add_norm(&tt, LNAME("attn_norm.weight"), D, s + 1);
        add_q8(&tt, LNAME("attn_q.weight"), NH * HD, D, s + 2);
        add_q8(&tt, LNAME("attn_k.weight"), NKV * HD, D, s + 3);
        add_q8(&tt, LNAME("attn_v.weight"), NKV * HD, D, s + 4);
        add_q8(&tt, LNAME("attn_output.weight"), D, NH * HD, s + 5);
        add_norm(&tt, LNAME("attn_q_norm.weight"), HD, s + 6);
        add_norm(&tt, LNAME("attn_k_norm.weight"), HD, s + 7);
        add_norm(&tt, LNAME("ffn_norm.weight"), D, s + 8);
        add_q8(&tt, LNAME("ffn_gate.weight"), FF, D, s + 9);
        add_q8(&tt, LNAME("ffn_up.weight"), FF, D, s + 10);
        add_q8(&tt, LNAME("ffn_down.weight"), D, FF, s + 11);
#undef LNAME
    }
    ft_gguf_kv_buffer kv = { 0 };
    ft_gguf_kv_add_string(&kv, "general.architecture", "qwen3");
    ft_gguf_kv_add_u32(&kv, "qwen3.block_count", (uint32_t)layers);
    ft_gguf_kv_add_u32(&kv, "qwen3.embedding_length", D);
    ft_gguf_kv_add_u32(&kv, "qwen3.feed_forward_length", FF);
    ft_gguf_kv_add_u32(&kv, "qwen3.attention.head_count", NH);
    ft_gguf_kv_add_u32(&kv, "qwen3.attention.head_count_kv", NKV);
    ft_gguf_kv_add_u32(&kv, "qwen3.attention.key_length", HD);
    ft_gguf_kv_add_u32(&kv, "qwen3.attention.value_length", HD);
    ft_gguf_kv_add_u32(&kv, "qwen3.context_length", 256);
    ft_gguf_kv_add_f32(&kv, "qwen3.rope.freq_base", 1000000.0f);
    ft_gguf_kv_add_f32(&kv, "qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
    ft_gguf_kv_add_string(&kv, "tokenizer.ggml.model", "gpt2");
    ft_gguf_kv_add_string(&kv, "tokenizer.ggml.pre", "qwen2");
    pn_gguf_kv_add_arr_str(&kv, "tokenizer.ggml.tokens", toks, VOCAB);
    pn_gguf_kv_add_arr_str(&kv, "tokenizer.ggml.merges", toks, 0);
    ft_gguf_kv_add_u32(&kv, "tokenizer.ggml.eos_token_id", 38);
    int rc = kv.failed ? -1 : ft_gguf_write_file(path, kv.bytes, kv.used, kv.count, tt.t, (uint32_t)tt.n, 32);
    ft_gguf_kv_free(&kv);
    for (int i = 0; i < tt.n; i++)
        free(tt.data[i]);
    return rc;
}

static const uint32_t TOKENS[9] = { 3, 17, 5, 22, 9, 1, 30, 12, 7 };

static void test_last_row_equals_last_hidden(void) {
    pn_model *m = pn_load("build/test_llama_hidden_rows/tiny4.gguf");
    ASSERT_NOT_NULL(m);
    pn_state *s1 = pn_state_new(m), *s2 = pn_state_new(m);
    float rows[9 * D], last[D], normed[D];
    ASSERT_INT_EQ(0, pn_llama_hidden_rows(m, TOKENS, 9, 0, s1, rows));
    ASSERT_INT_EQ(0, pn_llama_last_hidden(m, TOKENS, 9, s2, last));
    pn_llama_qweights *qw = (pn_llama_qweights *)m->weights;
    pn_vrms_norm_f32(rows + 8 * D, qw->output_norm, normed, D, m->config.rms_norm_eps);
    ASSERT_TRUE(memcmp(normed, last, sizeof(last)) == 0);
    /* rows are distinct (not one row copied) */
    ASSERT_TRUE(memcmp(rows, rows + D, D * 4) != 0);
    pn_state_free(s1), pn_state_free(s2);
    pn_model_free(m);
}

static void test_early_exit_equals_shorter_model(void) {
    pn_model *m4 = pn_load("build/test_llama_hidden_rows/tiny4.gguf"), *m2 = pn_load("build/test_llama_hidden_rows/tiny2.gguf");
    ASSERT_TRUE(m4 && m2);
    pn_state *s4 = pn_state_new(m4), *s2 = pn_state_new(m2), *sf = pn_state_new(m4);
    float exit2[9 * D], full2[9 * D], full4[9 * D];
    ASSERT_INT_EQ(0, pn_llama_hidden_rows(m4, TOKENS, 9, 2, s4, exit2));
    ASSERT_INT_EQ(0, pn_llama_hidden_rows(m2, TOKENS, 9, 0, s2, full2));
    ASSERT_INT_EQ(0, pn_llama_hidden_rows(m4, TOKENS, 9, 4, sf, full4));
    ASSERT_TRUE(memcmp(exit2, full2, sizeof(exit2)) == 0);
    ASSERT_TRUE(memcmp(exit2, full4, sizeof(exit2)) != 0);
    pn_state_free(s4), pn_state_free(s2), pn_state_free(sf);
    pn_model_free(m4), pn_model_free(m2);
}

static void test_prefill_unchanged(void) {
    pn_model *m = pn_load("build/test_llama_hidden_rows/tiny4.gguf");
    ASSERT_NOT_NULL(m);
    pn_state *s1 = pn_state_new(m), *s2 = pn_state_new(m);
    tm_tensor *last = pn_llama_prefill(m, TOKENS, NULL, 9, s1);
    float *all = malloc((size_t)9 * VOCAB * 4);
    ASSERT_TRUE(last && all);
    ASSERT_INT_EQ(0, pn_llama_verify(m, TOKENS, NULL, 9, s2, all));
    const float *lv = (const float *)last->data;
    for (int i = 0; i < VOCAB; i++)
        ASSERT_TRUE(fabsf(lv[i] - all[8 * VOCAB + i]) < 1e-4f);
    free(all);
    tm_free(last);
    pn_state_free(s1), pn_state_free(s2);
    pn_model_free(m);
}

int main(void) {
    printf("Llama hidden-rows (text-encoder early exit) tests\n");
    mkdir("build", 0755);
    mkdir("build/test_llama_hidden_rows", 0755);
    if (write_tiny("build/test_llama_hidden_rows/tiny4.gguf", 4) != 0 ||
        write_tiny("build/test_llama_hidden_rows/tiny2.gguf", 2) != 0) {
        printf("cannot write the tiny models\n");
        return 1;
    }
    RUN_TEST(last_row_equals_last_hidden);
    RUN_TEST(early_exit_equals_shorter_model);
    RUN_TEST(prefill_unchanged);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
