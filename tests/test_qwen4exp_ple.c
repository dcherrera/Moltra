/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 port plan 2.1: the engram (PLE) row hash. Hand-worked rows on small constants
 * (EOS resets, the token's own EOS, consecutive EOS), and uint64 products that need all 64
 * bits. The real-token gate G0h (vs a port of the HF hash) is tests/host/qwen4_ple_gate.sh.
 */
#include "lib/test.h"
#include "../src/models/qwen4exp.h"
#include "../src/formats/gguf.h"
#include "../src/formats/gguf_dequant.h"
#include "qwen4exp_tiny.h"

#include <string.h>

#define DIR "build/test_qwen4exp/ple"

/* n-gram 3, one head per order, multipliers {3,5,7}, vocab {11,13}, offsets {0,11}, EOS 9 */
static pn_qwen4exp_hparams small_hp(void) {
    pn_qwen4exp_hparams hp;
    memset(&hp, 0, sizeof(hp));
    hp.ple_layer = 1;
    hp.ple_ngram = 3;
    hp.ple_heads_per_ngram = 1;
    hp.ple_n_heads = 2;
    hp.ple_eos = 9;
    hp.ple_multipliers[0] = 3;
    hp.ple_multipliers[1] = 5;
    hp.ple_multipliers[2] = 7;
    hp.ple_head_vocab[0] = 11;
    hp.ple_head_vocab[1] = 13;
    hp.ple_head_offsets[0] = 0;
    hp.ple_head_offsets[1] = 11;
    return hp;
}

static void test_hand_worked_rows(void) {
    const pn_qwen4exp_hparams hp = small_hp();
    /* t=1: ctx (1,9,9): mix2 = 3^45 = 46 -> 46%11 = 2; mix3 = 46^63 = 17 -> 17%13+11 = 15 */
    static const uint32_t seq[7] = { 1, 2, 9, 4, 9, 9, 6 };
    static const uint64_t want[7][2] = { {2, 15}, {3, 19}, {6, 20}, {0, 15}, {4, 20},
                                         {10, 20}, {8, 11} };
    pn_qwen4exp_ple_ctx ctx;
    pn_qwen4exp_ple_ctx_init(&ctx, &hp);
    for (int p = 0; p < 7; p++) {
        uint64_t rows[2] = { 99, 99 };
        pn_qwen4exp_ple_rows(&hp, &ctx, seq[p], rows);
        ASSERT_TRUE(rows[0] == want[p][0]);
        ASSERT_TRUE(rows[1] == want[p][1]);
        pn_qwen4exp_ple_ctx_push(&ctx, &hp, seq[p]);
    }
}

/* Products near 2^63: no wrap, no sign, all 64 bits of the xor kept. */
static void test_full_width_products(void) {
    pn_qwen4exp_hparams hp = small_hp();
    hp.ple_multipliers[0] = 37139000000001ull;      /* < 2^63 / 248320 */
    hp.ple_multipliers[1] = 1000003ull;
    hp.ple_multipliers[2] = 8052911324071ull;
    hp.ple_head_vocab[0] = 10000019;
    hp.ple_head_vocab[1] = 10000079;
    hp.ple_head_offsets[1] = 10000019;
    hp.ple_eos = 248044;
    pn_qwen4exp_ple_ctx ctx;
    pn_qwen4exp_ple_ctx_init(&ctx, &hp);
    pn_qwen4exp_ple_ctx_push(&ctx, &hp, 248319);
    uint64_t rows[2];
    pn_qwen4exp_ple_rows(&hp, &ctx, 248318, rows);
    const uint64_t mix2 = 248318ull * 37139000000001ull ^ 248319ull * 1000003ull;
    const uint64_t mix3 = mix2 ^ 248044ull * 8052911324071ull;
    ASSERT_TRUE(rows[0] == mix2 % 10000019ull);
    ASSERT_TRUE(rows[1] == mix3 % 10000079ull + 10000019ull);
    ASSERT_TRUE(mix2 > (1ull << 62));   /* the case is the one that needs 64 bits */
}

/* Ranges proportional to capacity, contiguous, covering every row; a short total fails. */
static void test_shard_plan(void) {
    uint64_t begin[7];
    const uint64_t cap[6] = { 500, 1000, 1000, 1000, 1000, 1000 };   /* head die holds less */
    ASSERT_INT_EQ(pn_qwen4exp_engram_plan(4096, 6, cap, begin), 0);
    ASSERT_TRUE(begin[0] == 0 && begin[6] == 4096);
    for (int s = 0; s < 6; s++) {
        ASSERT_TRUE(begin[s + 1] >= begin[s]);
        ASSERT_TRUE(begin[s + 1] - begin[s] <= cap[s]);
    }
    ASSERT_TRUE(begin[1] - begin[0] < begin[2] - begin[1]);   /* the head die took fewer */
    const uint64_t small[2] = { 100, 100 };
    ASSERT_INT_EQ(pn_qwen4exp_engram_plan(4096, 2, small, begin), -1);
    /* the real table on 6 dies, head die at half */
    const uint64_t real[6] = { 16000000, 32000000, 32000000, 32000000, 32000000, 32000000 };
    ASSERT_INT_EQ(pn_qwen4exp_engram_plan(160003584ull, 6, real, begin), 0);
    ASSERT_TRUE(begin[6] == 160003584ull);
}

/* 6-shard emulation == the unsharded gather, bit for bit, on the tiny model's Q8_0 table. */
static void test_six_shards_equal_unsharded(void) {
    tiny_opts o = {0};
    tiny_paths p;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "tiny", &o, &p), 0);
    pn_gguf_file *g = pn_gguf_open(p.trunk);
    ASSERT_NOT_NULL(g);
    pn_qwen4exp_model *m = g ? pn_qwen4exp_load(g, NULL) : NULL;
    ASSERT_NOT_NULL(m);
    if (!m)
        return;
    const pn_qwen4exp_hparams *hp = &m->hp;
    const uint64_t cap[6] = { 400, 800, 800, 800, 800, 800 };
    uint64_t begin[7];
    ASSERT_INT_EQ(pn_qwen4exp_engram_plan(m->engram.ne[1], 6, cap, begin), 0);
    pn_qwen4exp_ple_ctx ctx;
    pn_qwen4exp_ple_ctx_init(&ctx, hp);
    int checked_split = 0;
    for (uint32_t t = 0; t < 300; t++) {
        const uint32_t tok = (t * 37u + 11u) % TINY_N_VOCAB;
        uint64_t rows[PN_QWEN4EXP_MAX_PLE_HEADS];
        pn_qwen4exp_ple_rows(hp, &ctx, tok, rows);
        float whole[TINY_N_EMBD], part[6][TINY_N_EMBD], out[TINY_N_EMBD];
        const float *parts[6];
        uint64_t masks[6];
        ASSERT_TRUE(pn_qwen4exp_engram_gather(hp, &m->engram, rows, 0, m->engram.ne[1], whole) ==
                    (1ull << hp->ple_n_heads) - 1);
        for (int s = 0; s < 6; s++) {
            memset(part[s], 0xFF, sizeof(part[s]));   /* garbage where a shard owns nothing */
            masks[s] = pn_qwen4exp_engram_gather(hp, &m->engram, rows, begin[s], begin[s + 1],
                                                 part[s]);
            parts[s] = part[s];
        }
        ASSERT_INT_EQ(pn_qwen4exp_engram_combine(hp, 6, parts, masks, out), 0);
        ASSERT_INT_EQ(memcmp(out, whole, sizeof(out)), 0);
        checked_split += masks[0] != (1ull << hp->ple_n_heads) - 1;
        /* head 0's segment is the dequantized table row */
        float ref[TINY_PLE_DIM];
        pn_dequantize((const uint8_t *)m->engram.data +
                      rows[0] * pn_gguf_type_size(m->engram.type, TINY_PLE_DIM), ref, TINY_PLE_DIM,
                      m->engram.type);
        ASSERT_INT_EQ(memcmp(whole, ref, sizeof(ref)), 0);
        pn_qwen4exp_ple_ctx_push(&ctx, hp, tok);
    }
    ASSERT_TRUE(checked_split > 100);   /* the heads really were spread over shards */
    /* boundary rows: row begin[1] - 1 belongs to shard 0 only, row begin[1] to shard 1 only */
    const uint64_t edge[2] = { begin[1] - 1, begin[1] };
    float e0[TINY_N_EMBD], e1[TINY_N_EMBD];
    ASSERT_TRUE(pn_qwen4exp_engram_gather(hp, &m->engram, edge, begin[0], begin[1], e0) == 1);
    ASSERT_TRUE(pn_qwen4exp_engram_gather(hp, &m->engram, edge, begin[1], begin[2], e1) == 2);
    /* a head owned twice, or by nobody, is refused */
    float a[TINY_N_EMBD] = {0}, out[TINY_N_EMBD];
    const float *two[2] = { a, a };
    const uint64_t both[2] = { 1, 3 }, none[2] = { 1, 0 };
    ASSERT_INT_EQ(pn_qwen4exp_engram_combine(hp, 2, two, both, out), -1);
    ASSERT_INT_EQ(pn_qwen4exp_engram_combine(hp, 2, two, none, out), -1);
    pn_qwen4exp_free(m);
    pn_gguf_close(g);
}

int main(void) {
    printf("test_qwen4exp_ple\n");
    RUN_TEST(hand_worked_rows);
    RUN_TEST(full_width_products);
    RUN_TEST(shard_plan);
    RUN_TEST(six_shards_equal_unsharded);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
