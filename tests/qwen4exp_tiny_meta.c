/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_tiny_meta.c
 * @brief  Metadata of the tiny `qwen4exp` model: hparams keys and a 512-token BPE vocab.
 *
 * Keys and value types mirror the published Qwen4 Q8_0 GGUF (rope sections / PLE layers
 * INT32 arrays, compress ratios UINT32, recurrent layers BOOL, PLE constants UINT64).
 */
#include "qwen4exp_tiny_meta.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "qwen4exp_tiny.h"

#define TINY_N_MERGES (TINY_N_VOCAB - 256 - 12)

static int kv_u32(ft_gguf_kv_buffer *kv, const char *key, uint32_t v) {
    ft_gguf_kv_add_u32(kv, key, v);
    return kv->failed ? -1 : 0;
}

static int kv_f32(ft_gguf_kv_buffer *kv, const char *key, float v) {
    ft_gguf_kv_add_f32(kv, key, v);
    return kv->failed ? -1 : 0;
}

static int kv_str(ft_gguf_kv_buffer *kv, const char *key, const char *v) {
    ft_gguf_kv_add_string(kv, key, v);
    return kv->failed ? -1 : 0;
}

static const char *const tiny_words[] = {
    "the", "and", "of", "to", "in", "is", "that", "it", "for", "on", "with", "as", "was",
    "at", "by", "this", "be", "are", "from", "or", "have", "an", "not", "but", "they",
    "which", "you", "one", "all", "were", "we", "when", "there", "can", "more", "if", "out",
    "so", "what", "up", "about", "into", "than", "them", "some", "could", "time", "these",
    "two", "may", "first", "then", "do", "any", "like", "my", "now", "over", "such", "our",
    "even", "most", "made", "after", "also", "did", "many", "before", "must", "through",
    "back", "years", "where", "much", "your", "way", "well", "down", "should", "because",
    "each", "just", "those", "people", "how", "too", "little", "state", "good", "very",
    "make", "world", "still", "own", "see", "work", "long", "get", "here", "between",
};

static const char *const tiny_specials[12] = {
    "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>",
    "</tool_call>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>",
    "<tool_response>",
};

/* GPT-2 byte -> printable code point, UTF-8 encoded into out (>= 3 bytes). */
static void byte_token(int b, char *out) {
    int cp = b;
    if (!((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174)) {
        int n = 0;
        for (int i = 0; i < b; i++)
            n += !((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174);
        cp = 256 + n;
    }
    if (cp < 0x80) {
        out[0] = (char)cp;
        out[1] = 0;
    } else {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        out[2] = 0;
    }
}

static int find_token(char **tokens, int n, const char *s) {
    for (int i = 0; i < n; i++)
        if (strcmp(tokens[i], s) == 0)
            return i;
    return -1;
}

/* Prefix-chain merges over "Ġword" and "word": each merge is (prefix, next char). */
static int build_merges(char **tokens, int *n_tok, char **merges, int *n_merge) {
    char tmp[64];
    for (size_t w = 0; w < sizeof(tiny_words) / sizeof(tiny_words[0]) * 2; w++) {
        const char *word = tiny_words[w / 2];
        char full[64];
        snprintf(full, sizeof(full), "%s%s", (w & 1) ? "" : "\xC4\xA0", word);
        size_t first = (w & 1) ? 1 : 2;   /* "Ġ" is two bytes */
        for (size_t end = first + 1; end <= strlen(full); end++) {
            if (*n_merge == TINY_N_MERGES)
                return 0;
            memcpy(tmp, full, end);
            tmp[end] = 0;
            if (find_token(tokens, *n_tok, tmp) >= 0)
                continue;
            char left[64];
            memcpy(left, full, end - 1);
            left[end - 1] = 0;
            char merge[160];
            snprintf(merge, sizeof(merge), "%s %c", left, full[end - 1]);
            merges[(*n_merge)++] = strdup(merge);
            tokens[(*n_tok)++] = strdup(tmp);
        }
    }
    return *n_merge == TINY_N_MERGES ? 0 : -1;
}

int tiny_add_vocab(ft_gguf_kv_buffer *w) {
    char *tokens[TINY_N_VOCAB] = {0};
    char *merges[TINY_N_MERGES] = {0};
    int32_t types[TINY_N_VOCAB];
    int n_tok = 0, n_merge = 0, rc = -1;
    char buf[4];

    for (int b = 0; b < 256; b++) {
        byte_token(b, buf);
        tokens[n_tok++] = strdup(buf);
    }
    if (build_merges(tokens, &n_tok, merges, &n_merge) < 0)
        goto cleanup;
    for (int i = 0; i < 12; i++)
        tokens[n_tok++] = strdup(tiny_specials[i]);
    for (int i = 0; i < TINY_N_VOCAB; i++)
        types[i] = i >= TINY_N_VOCAB - 12 ? 3 : 1;
    if (kv_str(w, "tokenizer.ggml.model", "gpt2") < 0 ||
        kv_str(w, "tokenizer.ggml.pre", "qwen4") < 0 ||
        pn_gguf_kv_add_arr_str(w, "tokenizer.ggml.tokens", (const char *const *)tokens,
                                   TINY_N_VOCAB) < 0 ||
        pn_gguf_kv_add_arr(w, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types,
                               TINY_N_VOCAB) < 0 ||
        pn_gguf_kv_add_arr_str(w, "tokenizer.ggml.merges", (const char *const *)merges,
                                   TINY_N_MERGES) < 0 ||
        kv_u32(w, "tokenizer.ggml.eos_token_id", TINY_EOS) < 0 ||
        kv_u32(w, "tokenizer.ggml.padding_token_id", TINY_PLE_EOS) < 0 ||
        pn_gguf_kv_add_bool(w, "tokenizer.ggml.add_bos_token", false) < 0 ||
        pn_gguf_kv_add_bool(w, "tokenizer.ggml.add_eos_token", false) < 0)
        goto cleanup;
    rc = 0;

cleanup:
    for (int i = 0; i < TINY_N_VOCAB; i++)
        free(tokens[i]);
    for (int i = 0; i < TINY_N_MERGES; i++)
        free(merges[i]);
    return rc;
}

void qwen4exp_tiny_ple_consts(uint64_t mult[TINY_PLE_NGRAM], uint64_t off[TINY_PLE_HEADS],
                              uint64_t vocab[TINY_PLE_HEADS]) {
    /* odd, below 2^63 / 512 so token * m never wraps (m[0] above 2^53: no double holds it);
     * primes above 2000 */
    static const uint64_t m[TINY_PLE_NGRAM] = { 12345678901234567ull, 4503599627370449ull,
                                               2251799813685119ull };
    static const uint64_t v[TINY_PLE_HEADS] = { 2003, 2011 };
    uint64_t o = 0;
    for (int i = 0; i < TINY_PLE_NGRAM; i++)
        mult[i] = m[i];
    for (int h = 0; h < TINY_PLE_HEADS; h++) {
        off[h] = o;
        vocab[h] = v[h];
        o += v[h];
    }
}

#define K(s) "qwen4exp." s

int tiny_add_hparams(ft_gguf_kv_buffer *w, int n_layer_all, int n_nextn) {
    uint8_t recurrent[TINY_N_LAYER + 1];
    uint32_t compress[TINY_N_LAYER + 1];
    for (int i = 0; i < n_layer_all; i++) {
        int qsa = i >= TINY_N_LAYER || (i + 1) % 4 == 0;
        recurrent[i] = (uint8_t)!qsa;
        compress[i] = qsa ? TINY_COMPRESS : 0;
    }
    const int32_t sections[4] = { 2, 1, 1, 0 };
    const int32_t ple_layers[1] = { TINY_PLE_LAYER };
    uint64_t mult[TINY_PLE_NGRAM], off[TINY_PLE_HEADS], vocab[TINY_PLE_HEADS];
    qwen4exp_tiny_ple_consts(mult, off, vocab);
    const uint32_t file_type = 7;

    int bad = kv_str(w, "general.architecture", "qwen4exp") |
        kv_str(w, "general.name", "qwen4exp tiny") |
        kv_u32(w, K("block_count"), (uint32_t)n_layer_all) |
        kv_u32(w, K("context_length"), 4096) |
        kv_u32(w, K("embedding_length"), TINY_N_EMBD) |
        kv_u32(w, K("attention.head_count"), TINY_N_HEAD) |
        kv_u32(w, K("attention.head_count_kv"), TINY_N_HEAD_KV) |
        pn_gguf_kv_add_arr(w, K("rope.dimension_sections"), GGUF_TYPE_INT32, sections, 4) |
        kv_f32(w, K("rope.freq_base"), 10000000.0f) |
        kv_f32(w, K("attention.layer_norm_rms_epsilon"), 1e-6f) |
        kv_u32(w, K("expert_count"), TINY_N_EXPERT) |
        kv_u32(w, K("expert_used_count"), TINY_N_EXPERT_USED) |
        kv_u32(w, K("attention.key_length"), TINY_HEAD_DIM) |
        kv_u32(w, K("attention.value_length"), TINY_HEAD_DIM) |
        kv_u32(w, K("expert_feed_forward_length"), TINY_EXPERT_FF) |
        kv_u32(w, K("expert_shared_feed_forward_length"), TINY_SHARED_FF) |
        kv_u32(w, K("ssm.conv_kernel"), TINY_SSM_CONV) |
        kv_u32(w, K("ssm.state_size"), TINY_SSM_STATE) |
        kv_u32(w, K("ssm.group_count"), TINY_SSM_GROUP) |
        kv_u32(w, K("ssm.time_step_rank"), TINY_SSM_DT_RANK) |
        kv_u32(w, K("ssm.inner_size"), TINY_SSM_INNER) |
        pn_gguf_kv_add_arr(w, K("attention.recurrent_layers"), GGUF_TYPE_BOOL, recurrent,
                               (uint64_t)n_layer_all) |
        kv_u32(w, K("full_attention_interval"), 4) |
        kv_u32(w, K("rope.dimension_count"), TINY_ROPE_DIM) |
        kv_u32(w, K("hyper_connection.count"), TINY_HC) |
        kv_u32(w, K("hyper_connection.low_rank"), TINY_HC_LR) |
        kv_u32(w, K("attention.indexer.head_count"), TINY_IDX_HEADS) |
        kv_u32(w, K("attention.indexer.key_length"), TINY_IDX_DIM) |
        kv_u32(w, K("attention.indexer.top_k"), TINY_IDX_TOP_K) |
        pn_gguf_kv_add_arr(w, K("attention.compress_ratios"), GGUF_TYPE_UINT32, compress,
                               (uint64_t)n_layer_all);
    /* PLE keys only in the trunk: an MTP file with them makes llama.cpp require the engram
     * table there (qwen4exp.cpp:217); the published MTP file has none */
    if (!bad && n_nextn == 0)
        bad = pn_gguf_kv_add_arr(w, K("ple.layers"), GGUF_TYPE_INT32, ple_layers, 1) |
        kv_u32(w, K("ple.ngram_size"), TINY_PLE_NGRAM) |
        kv_u32(w, K("ple.heads_per_ngram"), TINY_PLE_HPN) |
        kv_u32(w, K("ple.conv_kernel"), TINY_PLE_CONV) |
        kv_u32(w, K("ple.eos_token_id"), TINY_PLE_EOS) |
        kv_u32(w, K("ple.image_token_id"), TINY_IMAGE_TOKEN) |
        kv_u32(w, K("embedding_length_per_layer_input"), TINY_PLE_DIM) |
        pn_gguf_kv_add_arr(w, K("ple.layer_multipliers"), GGUF_TYPE_UINT64, mult,
                               TINY_PLE_NGRAM) |
        pn_gguf_kv_add_arr(w, K("ple.head_offsets"), GGUF_TYPE_UINT64, off, TINY_PLE_HEADS) |
        pn_gguf_kv_add_arr(w, K("ple.head_vocab_sizes"), GGUF_TYPE_UINT64, vocab,
                               TINY_PLE_HEADS);
    if (!bad)
        bad = kv_u32(w, "general.quantization_version", 2) |
              kv_u32(w, "general.file_type", file_type);
    if (!bad && n_nextn > 0)
        bad = kv_u32(w, K("nextn_predict_layers"), (uint32_t)n_nextn);
    return bad ? -1 : 0;
}
