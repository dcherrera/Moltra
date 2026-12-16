/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * The qwen4exp engram from an .ingot file (Ingot mode 3 Q8_0 with row access: every row decoded
 * at use) against the same table from its GGUF, on the tiny model, CPU: every row and every
 * gathered head the same bytes, and the logits of 48 decode steps and of a 32-token prefill
 * bit-identical. Red: one flipped word in the .ingot table changes the logits (the coded table is
 * what the forward reads). The engine loads the .ingot engram through pn_load_opts.engram_path.
 */
#include "lib/test.h"
#include "../src/core/engine.h"
#include "../src/models/qwen4exp.h"
#include "../src/models/qwen4exp_forward.h"
#include "../src/formats/gguf_dequant.h"
#include "ingot/codec/ingot_qtensor.h"
#include "ingot/container/ingot_reader.h"
#include "ingot/container/ingot_writer.h"
#include "qwen4exp_tiny.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DIR "build/test_qwen4exp/engram_ingot"
#define TABLE "per_layer_token_embd.weight"
#define STEPS 48
#define CAP 96

static tiny_paths g_p;
static char g_ingot[600], g_red[600];

/* The tiny engram shard as .ingot, its table with row access in groups of 16. */
static int write_ingot(void) {
    tiny_opts two = { .engram_shard = 1 };
    if (qwen4exp_tiny_write(DIR, "two", &two, &g_p) != 0)
        return -1;
    snprintf(g_ingot, sizeof(g_ingot), "%s.ingot", g_p.engram);
    ingot_row_access ra = { TABLE, 16, NULL };
    ingot_encode_options opt = { .threads = 2, .row_access = &ra, .row_access_count = 1 };
    ingot_encode_stats st;
    return ingot_encode_file(g_p.engram, g_ingot, &opt, &st);
}

static pn_qwen4exp_model *load(pn_gguf_file **g, const char *engram) {
    *g = pn_gguf_open(g_p.trunk);
    return *g ? pn_qwen4exp_load(*g, engram) : NULL;
}

static void test_rows_and_heads_equal(void) {
    pn_gguf_file *g1 = NULL, *g2 = NULL;
    pn_qwen4exp_model *raw = load(&g1, g_p.engram), *ing = load(&g2, g_ingot);
    ASSERT_NOT_NULL(raw);
    ASSERT_NOT_NULL(ing);
    if (!raw || !ing)
        return;
    ASSERT_NULL(ing->engram.data);
    ASSERT_NOT_NULL(ing->engram.coded);
    ASSERT_TRUE(ing->engram.ne[0] == raw->engram.ne[0] && ing->engram.ne[1] == raw->engram.ne[1]);
    const size_t rb = pn_gguf_type_size(GGUF_QUANT_Q8_0, TINY_PLE_DIM);
    uint8_t row[512];
    int bad = 0;
    for (uint64_t r = 0; r < raw->engram.ne[1]; r++)
        bad += ingot_qrow_reader_row(ing->engram.coded, r, row) != 0 ||
               memcmp(row, (const uint8_t *)raw->engram.data + r * rb, rb) != 0;
    ASSERT_INT_EQ(0, bad);
    const pn_qwen4exp_hparams *hp = &raw->hp;
    uint64_t rows[64];
    float a[64 * TINY_PLE_DIM], b[64 * TINY_PLE_DIM];
    for (int k = 0; k < 64 && k < hp->ple_n_heads; k++)
        rows[k] = (uint64_t)(k * 997 + 13) % raw->engram.ne[1];
    uint64_t ma = pn_qwen4exp_engram_gather(hp, &raw->engram, rows, 0, raw->engram.ne[1], a);
    uint64_t mb = pn_qwen4exp_engram_gather(hp, &ing->engram, rows, 0, ing->engram.ne[1], b);
    ASSERT_TRUE(ma == mb && ma != 0);
    ASSERT_INT_EQ(0, memcmp(a, b, (size_t)hp->ple_n_heads * TINY_PLE_DIM * sizeof(float)));
    pn_qwen4exp_free(raw);
    pn_qwen4exp_free(ing);
    pn_gguf_close(g1);
    pn_gguf_close(g2);
}

/* Steps (and prefill, at the end) of the same tokens on both models; how many logit rows differ
 * (-1: a model or session failed). */
static int logits_differ(const char *engram_a, const char *engram_b) {
    pn_gguf_file *g1 = NULL, *g2 = NULL;
    pn_qwen4exp_model *ma = load(&g1, engram_a), *mb = load(&g2, engram_b);
    pn_qwen4exp_session *sa = ma ? pn_qwen4exp_session_new(ma, CAP) : NULL;
    pn_qwen4exp_session *sb = mb ? pn_qwen4exp_session_new(mb, CAP) : NULL;
    int differ = sa && sb ? 0 : -1;
    const int V = ma ? ma->hp.n_vocab : 0;
    float *la = malloc((size_t)V * sizeof(float) + 1), *lb = malloc((size_t)V * sizeof(float) + 1);
    uint32_t toks[STEPS];
    for (int t = 0; t < STEPS; t++)
        toks[t] = (uint32_t)((t * 37 + 5) % (V ? V : 1));
    for (int t = 0; differ >= 0 && t < STEPS; t++) {
        if (pn_qwen4exp_session_step(sa, toks[t], la, NULL) != 0 ||
            pn_qwen4exp_session_step(sb, toks[t], lb, NULL) != 0) {
            differ = -1;
            break;
        }
        differ += memcmp(la, lb, (size_t)V * sizeof(float)) != 0;
    }
    pn_qwen4exp_session_free(sa);
    pn_qwen4exp_session_free(sb);
    sa = differ >= 0 ? pn_qwen4exp_session_new(ma, CAP) : NULL;
    sb = differ >= 0 ? pn_qwen4exp_session_new(mb, CAP) : NULL;
    if (differ >= 0 && (!sa || !sb || pn_qwen4exp_session_prefill(sa, toks, 32, la, NULL) != 0 ||
                        pn_qwen4exp_session_prefill(sb, toks, 32, lb, NULL) != 0))
        differ = -1;
    else if (differ >= 0)
        differ += memcmp(la, lb, (size_t)V * sizeof(float)) != 0;
    pn_qwen4exp_session_free(sa);
    pn_qwen4exp_session_free(sb);
    free(la);
    free(lb);
    pn_qwen4exp_free(ma);
    pn_qwen4exp_free(mb);
    pn_gguf_close(g1);
    pn_gguf_close(g2);
    return differ;
}

static void test_logits_bit_identical(void) {
    int differ = logits_differ(g_p.engram, g_ingot);
    printf("    %d steps + a 32-token prefill: %d logit rows differ\n", STEPS, differ);
    ASSERT_INT_EQ(0, differ);
}

/* File offset of a word a few symbols into the group stream of the first row the first token
 * gathers (so the forward reads it), or 0. */
static uint64_t gathered_word_offset(void) {
    pn_gguf_file *g = NULL;
    pn_qwen4exp_model *m = load(&g, g_ingot);
    uint64_t at_file = 0;
    size_t i = 0;
    if (m && ingot_reader_find(m->engram_ingot, TABLE, &i) == 0) {
        pn_qwen4exp_ple_ctx ctx;
        uint64_t rows[64];
        pn_qwen4exp_ple_ctx_init(&ctx, &m->hp);
        pn_qwen4exp_ple_rows(&m->hp, &ctx, (uint32_t)(5 % m->hp.n_vocab), rows);
        uint64_t blocks = 0, size = 0;
        const uint8_t *area = ingot_qrow_reader_area(m->engram.coded, &blocks);
        const uint64_t rpb = ingot_qrow_reader_rows_per_block(m->engram.coded);
        const uint32_t group = ingot_qrow_reader_group_rows(m->engram.coded);
        const uint64_t b = rows[0] / rpb, in = rows[0] % rpb;
        const uint8_t *blk = area + 8 * (blocks + 1) + ingot_load_u64(area + 8 * b);
        const uint32_t raw_bytes = ingot_load_u32(blk);
        const uint32_t off = ingot_load_u32(blk + INGOT_BLOCK_HEADER_BYTES + 4 * (in / group));
        const uint8_t *word = blk + INGOT_BLOCK_HEADER_BYTES + ((raw_bytes + 1) & ~1u) +
                              2 * ((uint64_t)off + 4);
        const uint8_t *payload = ingot_reader_payload(m->engram_ingot, i, &size);
        at_file = ingot_reader_entry(m->engram_ingot, i)->payload_offset +
                  (uint64_t)(word - payload);
    }
    pn_qwen4exp_free(m);
    pn_gguf_close(g);
    return at_file;
}

/* Red: a copy of the .ingot with one word of a gathered row's group stream flipped. */
static void test_red_flipped_word_changes_logits(void) {
    const uint64_t flip_at = gathered_word_offset();
    ASSERT_TRUE(flip_at != 0);
    FILE *in = fopen(g_ingot, "rb");
    snprintf(g_red, sizeof(g_red), "%s.red.ingot", g_p.engram);
    FILE *out = fopen(g_red, "wb");
    ASSERT_NOT_NULL(in);
    ASSERT_NOT_NULL(out);
    for (uint64_t i = 0; in && out; i++) {
        int c = fgetc(in);
        if (c == EOF)
            break;
        fputc(i == flip_at ? c ^ 0x10 : c, out);
    }
    if (in)
        fclose(in);
    if (out)
        fclose(out);
    int differ = logits_differ(g_p.engram, g_red);
    printf("    flipped word at file byte %llu: %d logit rows differ (-1: failed)\n",
           (unsigned long long)flip_at, differ);
    ASSERT_TRUE(differ != 0);
}

/* Red: a valid .ingot of an engram with one code changed in a gathered row decodes cleanly, so
 * only the logits comparison can see it. */
static void test_red_changed_code_changes_logits(void) {
    pn_gguf_file *g = NULL;
    pn_qwen4exp_model *m = load(&g, g_p.engram);
    ASSERT_NOT_NULL(m);
    if (!m)
        return;
    pn_qwen4exp_ple_ctx ctx;
    uint64_t rows[64];
    pn_qwen4exp_ple_ctx_init(&ctx, &m->hp);
    pn_qwen4exp_ple_rows(&m->hp, &ctx, (uint32_t)(5 % m->hp.n_vocab), rows);
    const size_t rb = pn_gguf_type_size(GGUF_QUANT_Q8_0, TINY_PLE_DIM);
    const uint8_t *data = m->engram.data;
    FILE *in = fopen(g_p.engram, "rb");
    long at = -1;
    char buf[1 << 16];
    size_t n = in ? fread(buf, 1, sizeof(buf), in) : 0; /* where the table starts in the file */
    for (size_t k = 0; in && k + rb <= n; k++)
        if (!memcmp(buf + k, data, rb)) {
            at = (long)k;
            break;
        }
    if (in)
        fclose(in);
    ASSERT_TRUE(at >= 0);
    const long flip = at + (long)(rows[0] * rb) + 2 + 7; /* row rows[0], block 0, code 7 */
    char changed[600], changed_ingot[640];
    snprintf(changed, sizeof(changed), "%s.changed.gguf", g_p.engram);
    snprintf(changed_ingot, sizeof(changed_ingot), "%s.ingot", changed);
    in = fopen(g_p.engram, "rb");
    FILE *out = fopen(changed, "wb");
    for (long i = 0; in && out; i++) {
        int c = fgetc(in);
        if (c == EOF)
            break;
        fputc(i == flip ? (c == 0x05 ? 0x06 : 0x05) : c, out);
    }
    if (in)
        fclose(in);
    if (out)
        fclose(out);
    pn_qwen4exp_free(m);
    pn_gguf_close(g);
    ingot_row_access ra = { TABLE, 16, NULL };
    ingot_encode_options opt = { .threads = 2, .row_access = &ra, .row_access_count = 1 };
    ingot_encode_stats st;
    ASSERT_INT_EQ(0, ingot_encode_file(changed, changed_ingot, &opt, &st));
    int differ = logits_differ(g_p.engram, changed_ingot);
    printf("    one code changed in row %llu: %d logit rows differ\n",
           (unsigned long long)rows[0], differ);
    ASSERT_TRUE(differ > 0);
}

static void test_engine_loads_ingot_engram(void) {
    pn_load_opts with = { .cpu_only = true, .engram_path = g_ingot };
    pn_model *m = pn_load_ex(g_p.trunk, &with);
    ASSERT_NOT_NULL(m);
    pn_model_free(m);
}

int main(void) {
    printf("test_qwen4exp_engram_ingot\n");
    if (write_ingot() != 0) {
        printf("  cannot write the tiny engram .ingot -- FAIL\n");
        return 1;
    }
    RUN_TEST(rows_and_heads_equal);
    RUN_TEST(logits_bit_identical);
    RUN_TEST(red_flipped_word_changes_logits);
    RUN_TEST(red_changed_code_changes_logits);
    RUN_TEST(engine_loads_ingot_engram);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
