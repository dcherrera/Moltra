/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * acestep_lm_tiny.inc: a tiny ACE-Step-shaped LM GGUF for the planner tests. A byte-level GPT-2 tokenizer (no
 * merges: one token per byte, ids 0..255 in byte order) padded to the real vocabulary of 217,204 with the real
 * special ids (<|endoftext|> 151643, <|im_start|> / <|im_end|>, <think> / </think>, <|audio_code_0..65534|> from
 * 151669), and, when asked, a 1-layer BF16 Qwen3 with hidden 16 and a tied head. Include after <stdio.h>, <stdlib.h>,
 * <string.h>, ft_gguf_write.h and gguf_kv_write.h; TINY_HD (the head size, default 8) may be defined first.
 */
#define TINY_VOCAB 217204
#define TINY_H 16
#define TINY_FF 24
#ifndef TINY_HD
#define TINY_HD 8   /* 2 query heads, 1 KV head */
#endif

static char *tiny_tok[TINY_VOCAB];

/* GPT-2's byte -> unicode map, UTF-8 encoded into out (3 bytes at most). */
static void byte_char(int b, char *out)
{
    int cp = b;
    if (!((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255))) {
        int n = 0;
        for (int x = 0; x < b; x++)
            n += !((x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255));
        cp = 256 + n;
    }
    if (cp < 0x80)
        out[0] = (char)cp, out[1] = 0;
    else
        out[0] = (char)(0xc0 | (cp >> 6)), out[1] = (char)(0x80 | (cp & 0x3f)), out[2] = 0;
}

static void tiny_vocab(void)
{
    char b[40];
    for (int i = 0; i < TINY_VOCAB; i++) {
        if (i < 256)
            byte_char(i, b);
        else if (i == 151643)
            snprintf(b, sizeof(b), "<|endoftext|>");
        else if (i == 151644)
            snprintf(b, sizeof(b), "<|im_start|>");
        else if (i == 151645)
            snprintf(b, sizeof(b), "<|im_end|>");
        else if (i == 151667)
            snprintf(b, sizeof(b), "<think>");
        else if (i == 151668)
            snprintf(b, sizeof(b), "</think>");
        else if (i >= 151669)
            snprintf(b, sizeof(b), "<|audio_code_%d|>", i - 151669);
        else
            snprintf(b, sizeof(b), "<|x%d|>", i);
        tiny_tok[i] = strdup(b);
    }
}

typedef struct {
    char name[24][48];
    uint16_t *raw[24];
    ft_gguf_write_tensor t[24];
    int n;
} tiny_model_t;
static tiny_model_t TM;
static unsigned tiny_seed = 5u;

static void tiny_add(const char *name, int rows, int cols, float offset, float scale)
{
    const size_t n = (size_t)rows * (size_t)(cols ? cols : 1);
    const int i = TM.n++;
    snprintf(TM.name[i], sizeof(TM.name[i]), "%s", name);
    TM.raw[i] = malloc(sizeof(uint16_t) * n);
    for (size_t k = 0; k < n; k++) {
        tiny_seed = tiny_seed * 1664525u + 1013904223u;
        float f = offset + ((float)((tiny_seed >> 8) & 0xffff) / 32768.0f - 1.0f) * scale;
        uint32_t u;
        memcpy(&u, &f, 4);
        TM.raw[i][k] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
    TM.t[i] = (ft_gguf_write_tensor){ TM.name[i], cols ? 2u : 1u, { (uint64_t)(cols ? cols : rows), cols ? (uint64_t)rows : 0, 0, 0 },
                                      30, TM.raw[i], (uint64_t)n * 2, NULL, NULL };
}

static void tiny_build(void)
{
    tiny_add("token_embd.weight", TINY_VOCAB, TINY_H, 0, 1.0f);
    tiny_add("output_norm.weight", TINY_H, 0, 1, 0.3f);
    tiny_add("blk.0.attn_norm.weight", TINY_H, 0, 1, 0.2f);
    tiny_add("blk.0.attn_q.weight", 2 * TINY_HD, TINY_H, 0, 0.3f);
    tiny_add("blk.0.attn_k.weight", TINY_HD, TINY_H, 0, 0.3f);
    tiny_add("blk.0.attn_v.weight", TINY_HD, TINY_H, 0, 0.3f);
    tiny_add("blk.0.attn_output.weight", TINY_H, 2 * TINY_HD, 0, 0.3f);
    tiny_add("blk.0.attn_q_norm.weight", TINY_HD, 0, 1, 0.3f);
    tiny_add("blk.0.attn_k_norm.weight", TINY_HD, 0, 1, 0.3f);
    tiny_add("blk.0.ffn_norm.weight", TINY_H, 0, 1, 0.2f);
    tiny_add("blk.0.ffn_gate.weight", TINY_FF, TINY_H, 0, 0.3f);
    tiny_add("blk.0.ffn_up.weight", TINY_FF, TINY_H, 0, 0.3f);
    tiny_add("blk.0.ffn_down.weight", TINY_H, TINY_FF, 0, 0.3f);
}

/* Write the tokenizer (and the model when with_model) as an arch `arch` GGUF. 0 or -1. */
static int tiny_write(const char *path, const char *arch, int with_model)
{
    ft_gguf_kv_buffer kv = { 0 };
    if (with_model && TM.n == 0)
        tiny_build();   /* the weights, once (a tokenizer-only file needs none) */
    ft_gguf_kv_add_string(&kv, "general.architecture", arch);
    ft_gguf_kv_add_u32(&kv, "qwen3.block_count", 1);
    ft_gguf_kv_add_u32(&kv, "qwen3.embedding_length", TINY_H);
    ft_gguf_kv_add_u32(&kv, "qwen3.feed_forward_length", TINY_FF);
    ft_gguf_kv_add_u32(&kv, "qwen3.attention.head_count", 2);
    ft_gguf_kv_add_u32(&kv, "qwen3.attention.head_count_kv", 1);
    ft_gguf_kv_add_u32(&kv, "qwen3.attention.key_length", TINY_HD);
    ft_gguf_kv_add_u32(&kv, "qwen3.attention.value_length", TINY_HD);
    ft_gguf_kv_add_u32(&kv, "qwen3.context_length", 32768);
    ft_gguf_kv_add_f32(&kv, "qwen3.rope.freq_base", 1000000.0f);
    ft_gguf_kv_add_f32(&kv, "qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
    ft_gguf_kv_add_string(&kv, "tokenizer.ggml.model", "gpt2");
    ft_gguf_kv_add_string(&kv, "tokenizer.ggml.pre", "qwen2");
    pn_gguf_kv_add_arr_str(&kv, "tokenizer.ggml.tokens", (const char *const *)tiny_tok, TINY_VOCAB);
    pn_gguf_kv_add_arr_str(&kv, "tokenizer.ggml.merges", (const char *const *)tiny_tok, 0);
    ft_gguf_kv_add_u32(&kv, "tokenizer.ggml.eos_token_id", 151645);
    int rc = kv.failed ? -1 : ft_gguf_write_file(path, kv.bytes, kv.used, kv.count, TM.t, with_model ? (uint32_t)TM.n : 0, 32);
    ft_gguf_kv_free(&kv);
    return rc;
}
