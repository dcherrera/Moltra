/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * The CPU reference forward (fp32) gives bit-identical logits on the tiny model's two
 * layouts: merged pairs (attn_qkv_gate, ssm_beta_alpha, hc down_inject, split QSA q/k/v) and
 * the flipped one (split GDN pairs, merged QSA attn_qkv, merged gate_up experts). Both files
 * hold the same numbers, so any difference is a binding bug. 48 tokens: past the indexer
 * budget, with the PLE EOS inside.
 */
#include "lib/test.h"
#include "../src/models/qwen4exp.h"
#include "../src/models/qwen4exp_forward.h"
#include "../src/formats/gguf.h"
#include "qwen4exp_tiny.h"

#include <string.h>

#define DIR "build/test_qwen4exp/layouts"
#define N_TOK 48

static int run(const char *base, int flip, float *logits) {
    tiny_opts o = { .flip_pairs = flip };
    tiny_paths p;
    pn_gguf_file *g = NULL;
    pn_qwen4exp_model *m = NULL;
    pn_qwen4exp_session *s = NULL;
    int rc = -1;
    if (qwen4exp_tiny_write(DIR, base, &o, &p) != 0 || !(g = pn_gguf_open(p.trunk)) ||
        !(m = pn_qwen4exp_load(g, NULL)) || !(s = pn_qwen4exp_session_new(m, N_TOK)))
        goto out;
    rc = 0;
    for (int t = 0; t < N_TOK && rc == 0; t++) {
        const uint32_t tok = t == 20 ? TINY_PLE_EOS : (uint32_t)(t * 37 + 11) % TINY_N_VOCAB;
        rc = pn_qwen4exp_session_step(s, tok, logits + (size_t)t * TINY_N_VOCAB, NULL);
    }
out:
    pn_qwen4exp_session_free(s);
    pn_qwen4exp_free(m);
    pn_gguf_close(g);
    return rc;
}

static void test_merged_equals_split(void) {
    static float a[N_TOK * TINY_N_VOCAB], b[N_TOK * TINY_N_VOCAB];
    ASSERT_INT_EQ(run("merged", 0, a), 0);
    ASSERT_INT_EQ(run("split", 1, b), 0);
    int first = -1;
    for (int t = 0; t < N_TOK && first < 0; t++)
        if (memcmp(a + (size_t)t * TINY_N_VOCAB, b + (size_t)t * TINY_N_VOCAB,
                   TINY_N_VOCAB * sizeof(float)) != 0)
            first = t;
    if (first >= 0)
        printf("    logits differ from token %d\n", first);
    ASSERT_INT_EQ(first, -1);
}

int main(void) {
    printf("test_qwen4exp_layouts\n");
    RUN_TEST(merged_equals_split);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
