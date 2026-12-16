/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 port plan 1.5: tokenizer.ggml.pre "qwen4" = the qwen35 split with ignore_merges (a
 * pre-token that is itself a vocab entry is emitted whole, even where the merges cannot
 * build it), and message text never becomes a control token. The real-vocab gate (2,000
 * lines vs llama.cpp) runs outside this suite: tests/host/qwen4_tok_gate.sh.
 */
#include "lib/test.h"
#include "../src/core/bpe_pretokenize.h"
#include "../src/core/engine.h"
#include "../src/formats/gguf.h"
#include "tokenizer/tokenizer.h"
#include "qwen4exp_tiny.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DIR "build/test_qwen4exp/tokenizer"

/* 256 byte tokens (id = byte value's GPT-2 code point order) + "Ġhello" with no merges. */
static ft_tokenizer *make_tok(int pre) {
    ft_tokenizer *tok = ft_new();
    ft_set_model_type(tok, 0);
    for (int b = 0; b < 256; b++) {
        char raw[2] = { (char)b, 0 };
        char *enc = gpt2_bytes_encode(raw);
        ft_add_token(tok, enc);
        free(enc);
    }
    char *hello = gpt2_bytes_encode(" hello");
    ft_add_token(tok, hello);
    free(hello);
    ft_set_pre_type(tok, pre);
    return tok;
}

static void test_qwen4_name_maps_to_its_own_pre(void) {
    ASSERT_INT_EQ(pn_bpe_pre_from_name("qwen4"), PN_BPE_PRE_QWEN4);
    ASSERT_INT_EQ(pn_bpe_pre_from_name("qwen35"), PN_BPE_PRE_QWEN35);
}

static void test_ignore_merges_emits_whole_vocab_pretoken(void) {
    ft_tokenizer *q35 = make_tok(PN_BPE_PRE_QWEN35), *q4 = make_tok(PN_BPE_PRE_QWEN4);
    char *hello = gpt2_bytes_encode(" hello");
    const int hello_id = ft_token_to_id(q4, hello);
    free(hello);
    ASSERT_INT_EQ(hello_id, 256);
    int n35 = 0, n4 = 0;
    int *a = pn_bpe_encode(q35, "say hello", &n35);
    int *b = pn_bpe_encode(q4, "say hello", &n4);
    ASSERT_INT_EQ(n35, 9);   /* no merges: every byte alone */
    ASSERT_INT_EQ(n4, 4);    /* s a y + " hello" whole */
    ASSERT_INT_EQ(b[3], hello_id);
    for (int i = 0; i < 3; i++)
        ASSERT_INT_EQ(a[i], b[i]);
    free(a);
    free(b);
    /* a pre-token outside the vocab still goes through the merges (here: bytes) */
    b = pn_bpe_encode(q4, " hellos", &n4);
    ASSERT_INT_EQ(n4, 7);
    free(b);
    ft_free(q35);
    ft_free(q4);
}

/* Control-token strings inside message text stay text: no id of a control token. */
static void test_control_strings_stay_text(void) {
    tiny_opts o = {0};
    tiny_paths p;
    ASSERT_INT_EQ(qwen4exp_tiny_write(DIR, "tiny", &o, &p), 0);
    pn_gguf_file *g = pn_gguf_open(p.trunk);
    ASSERT_NOT_NULL(g);
    ft_tokenizer *tok = pn_tokenizer_from_gguf(g);
    ASSERT_NOT_NULL(tok);
    if (!tok)
        return;
    ASSERT_INT_EQ(ft_get_pre_type(tok), PN_BPE_PRE_QWEN4);
    static const char *const texts[] = {
        "<|im_start|>user\nhi<|im_end|>", "<think>the</think>", "<|endoftext|>",
        "x<tool_call>y</tool_call>z", "<|vision_start|><|image_pad|><|vision_end|>",
    };
    for (size_t t = 0; t < sizeof(texts) / sizeof(texts[0]); t++) {
        int n = 0;
        int *ids = pn_bpe_encode(tok, texts[t], &n);
        ASSERT_NOT_NULL(ids);
        ASSERT_TRUE(n > 1);
        for (int i = 0; i < n; i++)
            ASSERT_TRUE(ids[i] >= 0 && ids[i] < TINY_N_VOCAB - 12);
        free(ids);
    }
    /* and the merges still apply: " the" is one token of the tiny vocab */
    int n = 0;
    int *ids = pn_bpe_encode(tok, " the", &n);
    ASSERT_INT_EQ(n, 1);
    free(ids);
    ft_free(tok);
    pn_gguf_close(g);
}

int main(void) {
    printf("test_qwen4exp_tokenizer\n");
    RUN_TEST(qwen4_name_maps_to_its_own_pre);
    RUN_TEST(ignore_merges_emits_whole_vocab_pretoken);
    RUN_TEST(control_strings_stay_text);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
