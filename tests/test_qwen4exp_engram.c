/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 port plan 1.3: the engram table (per_layer_token_embd) read from a second GGUF
 * (shard 2 of a two-shard split, the Unsloth layout) gives the same rows as the one-file
 * model; a shard model without --engram, or an engram in both files, fails loudly; and
 * pn_load_opts.engram_path reaches the qwen4exp loader through the engine.
 */
#include "lib/test.h"
#include "../src/core/engine.h"
#include "../src/models/qwen4exp.h"
#include "../src/formats/gguf_dequant.h"
#include "qwen4exp_tiny.h"
#include "stderr_capture.h"

#include <string.h>

#define DIR "build/test_qwen4exp/engram"
#define ERR DIR "/stderr.txt"

static void test_shard_rows_equal_one_file(void) {
    tiny_opts one = {0}, two = { .engram_shard = 1 };
    tiny_paths p1, p2;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "one", &one, &p1), 0);
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "two", &two, &p2), 0);
    ASSERT_TRUE(p2.engram[0] != 0);
    pn_gguf_file *g1 = pn_gguf_open(p1.trunk), *g2 = pn_gguf_open(p2.trunk);
    ASSERT_NOT_NULL(g1);
    ASSERT_NOT_NULL(g2);
    pn_qwen4exp_model *m1 = pn_qwen4exp_load(g1, NULL);
    pn_qwen4exp_model *m2 = pn_qwen4exp_load(g2, p2.engram);
    ASSERT_NOT_NULL(m1);
    ASSERT_NOT_NULL(m2);
    if (!m1 || !m2)
        return;
    ASSERT_NOT_NULL(m2->engram_file);
    ASSERT_NULL(m1->engram_file);
    ASSERT_INT_EQ(m2->engram.type, GGUF_QUANT_Q8_0);
    const size_t rb = pn_gguf_type_size(m1->engram.type, TINY_PLE_DIM);
    static const uint64_t rows[] = { 0, 1, 2002, 2003, 4013, TINY_PLE_ROWS - 1 };
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
        const uint8_t *r1 = (const uint8_t *)m1->engram.data + rows[i] * rb;
        const uint8_t *r2 = (const uint8_t *)m2->engram.data + rows[i] * rb;
        ASSERT_INT_EQ(memcmp(r1, r2, rb), 0);
        float f1[TINY_PLE_DIM], f2[TINY_PLE_DIM];
        pn_dequantize(r1, f1, TINY_PLE_DIM, m1->engram.type);
        pn_dequantize(r2, f2, TINY_PLE_DIM, m2->engram.type);
        ASSERT_INT_EQ(memcmp(f1, f2, sizeof(f1)), 0);
    }
    /* the trunk tensors of the two forms are the same bytes too */
    ASSERT_INT_EQ(memcmp(m1->layers[1].ple_key.data, m2->layers[1].ple_key.data,
                         pn_gguf_type_size(GGUF_QUANT_Q8_0, TINY_N_EMBD * TINY_HC * TINY_N_EMBD)),
                  0);
    pn_qwen4exp_free(m1);
    pn_qwen4exp_free(m2);
    pn_gguf_close(g1);
    pn_gguf_close(g2);
}

static void expect_load_error(pn_gguf_file *g, const char *engram, const char *needle) {
    char err[4096];
    int saved = stderr_capture_begin(ERR);
    pn_qwen4exp_model *m = pn_qwen4exp_load(g, engram);
    stderr_capture_end(saved, ERR, err, sizeof(err));
    ASSERT_NULL(m);
    if (!strstr(err, needle))
        printf("    stderr: %s\n", err);
    ASSERT_NOT_NULL(strstr(err, needle));
    pn_qwen4exp_free(m);
}

static void test_shard_without_engram_fails(void) {
    tiny_opts two = { .engram_shard = 1 };
    tiny_paths p;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "two", &two, &p), 0);
    pn_gguf_file *g = pn_gguf_open(p.trunk);
    ASSERT_NOT_NULL(g);
    expect_load_error(g, NULL, "per_layer_token_embd");
    expect_load_error(g, NULL, "--engram");
    expect_load_error(g, DIR "/does-not-exist.gguf", "does-not-exist.gguf");
    expect_load_error(g, p.trunk, "per_layer_token_embd");   /* a file without the table */
    pn_gguf_close(g);
}

static void test_engram_in_both_fails(void) {
    tiny_opts one = {0}, two = { .engram_shard = 1 };
    tiny_paths p1, p2;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "one", &one, &p1), 0);
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "two", &two, &p2), 0);
    pn_gguf_file *g = pn_gguf_open(p1.trunk);
    ASSERT_NOT_NULL(g);
    expect_load_error(g, p2.engram, "both");
    pn_gguf_close(g);
}

/* Through the engine: the arch is detected, the engram path is honoured (the model loads), and
 * without it the sibling shard beside the trunk is found. */
static void test_engine_passes_engram_path(void) {
    tiny_opts two = { .engram_shard = 1 };
    tiny_paths p;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "two", &two, &p), 0);
    char err[16384];
    pn_load_opts with = { .cpu_only = true, .engram_path = p.engram };
    int saved = stderr_capture_begin(ERR);
    pn_model *m = pn_load_ex(p.trunk, &with);
    stderr_capture_end(saved, ERR, err, sizeof(err));
    ASSERT_NOT_NULL(m);
    ASSERT_NULL(strstr(err, "missing tensor"));
    pn_model_free(m);
    pn_load_opts without = { .cpu_only = true };
    saved = stderr_capture_begin(ERR);
    m = pn_load_ex(p.trunk, &without);
    stderr_capture_end(saved, ERR, err, sizeof(err));
    ASSERT_NOT_NULL(m);   /* the `-00002-of-00002` sibling is found beside the trunk */
    ASSERT_NULL(strstr(err, "--engram"));
    pn_model_free(m);
}

int main(void) {
    printf("test_qwen4exp_engram\n");
    RUN_TEST(shard_rows_equal_one_file);
    RUN_TEST(shard_without_engram_fails);
    RUN_TEST(engram_in_both_fails);
    RUN_TEST(engine_passes_engram_path);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
