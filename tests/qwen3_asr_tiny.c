/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_tiny.c
 * @brief  Tiny synthetic `qwen3asr` GGUF writer (see qwen3_asr_tiny.h).
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "qwen3_asr_tiny.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/formats/gguf_kv_write.h"
#include "qwen4exp_tiny_meta.h"

#define N_MELS 128
#define CONV_CH 8
#define F3 16          /* frequency rows after three stride-2 convs of 128 mels */
#define ENC_D 128
#define ENC_HEADS 2
#define ENC_FFN 256
#define ENC_LAYERS 2
#define DEC_D 128
#define DEC_HEADS 2
#define DEC_KV 1
#define DEC_HD 64
#define DEC_FF 256
#define DEC_LAYERS 2
#define VOCAB 512
#define MAX_TENSORS 96

typedef struct {
    ft_gguf_write_tensor t[MAX_TENSORS];
    void *data[MAX_TENSORS];
    int n, failed;
} writer;

static float value(const char *name, size_t i, float scale, float base)
{
    uint64_t s = 1469598103934665603ull;
    for (const char *p = name; *p; p++)
        s = (s ^ (uint8_t)*p) * 1099511628211ull;
    s ^= (uint64_t)i * 0x9E3779B97F4A7C15ull;
    s ^= s >> 31;
    s *= 0xBF58476D1CE4E5B9ull;
    s ^= s >> 29;
    return base + scale * ((float)(s & 0xffffff) / 16777216.0f * 2.0f - 1.0f);
}

/* A [rows][cols] BF16 matrix (rows 0: an F32 vector of cols, around `base`). */
static void add(writer *w, const char *name, uint64_t cols, uint64_t rows, float scale, float base)
{
    if (w->failed || w->n == MAX_TENSORS) {
        w->failed = 1;
        return;
    }
    size_t n = (size_t)cols * (rows ? rows : 1), elem = rows ? 2 : 4;
    char *copy = strdup(name);
    void *d = malloc(n * elem);
    if (!copy || !d) {
        free(copy);
        free(d);
        w->failed = 1;
        return;
    }
    for (size_t i = 0; i < n; i++) {
        float v = value(name, i, scale, base);
        if (rows) {
            uint32_t u;
            memcpy(&u, &v, 4);
            ((uint16_t *)d)[i] = (uint16_t)(u >> 16);
        } else {
            ((float *)d)[i] = v;
        }
    }
    ft_gguf_write_tensor *t = &w->t[w->n];
    memset(t, 0, sizeof *t);
    t->name = copy;
    t->n_dims = rows ? 2 : 1;
    t->dims[0] = cols;
    t->dims[1] = rows;
    t->ggml_type = rows ? GGUF_QUANT_BF16 : GGUF_QUANT_F32;
    t->data = d;
    t->byte_count = n * elem;
    w->data[w->n++] = d;
}

static void add_tower(writer *w)
{
    char n[96];
    for (int c = 0; c < 3; c++) {
        snprintf(n, sizeof n, "audio_tower.conv2d%d.weight", c + 1);
        add(w, n, (uint64_t)(c == 0 ? 1 : CONV_CH) * 9, CONV_CH, 0.3f, 0.0f);
        snprintf(n, sizeof n, "audio_tower.conv2d%d.bias", c + 1);
        add(w, n, CONV_CH, 0, 0.05f, 0.0f);
    }
    add(w, "audio_tower.conv_out.weight", CONV_CH * F3, ENC_D, 0.1f, 0.0f);
    for (int l = 0; l < ENC_LAYERS; l++) {
        static const char *const sq[] = { "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                                          "self_attn.out_proj" };
        for (int i = 0; i < 4; i++) {
            snprintf(n, sizeof n, "audio_tower.layers.%d.%s.weight", l, sq[i]);
            add(w, n, ENC_D, ENC_D, 0.1f, 0.0f);
            snprintf(n, sizeof n, "audio_tower.layers.%d.%s.bias", l, sq[i]);
            add(w, n, ENC_D, 0, 0.02f, 0.0f);
        }
        snprintf(n, sizeof n, "audio_tower.layers.%d.fc1.weight", l);
        add(w, n, ENC_D, ENC_FFN, 0.1f, 0.0f);
        snprintf(n, sizeof n, "audio_tower.layers.%d.fc1.bias", l);
        add(w, n, ENC_FFN, 0, 0.02f, 0.0f);
        snprintf(n, sizeof n, "audio_tower.layers.%d.fc2.weight", l);
        add(w, n, ENC_FFN, ENC_D, 0.07f, 0.0f);
        snprintf(n, sizeof n, "audio_tower.layers.%d.fc2.bias", l);
        add(w, n, ENC_D, 0, 0.02f, 0.0f);
        static const char *const ln[] = { "self_attn_layer_norm", "final_layer_norm" };
        for (int i = 0; i < 2; i++) {
            snprintf(n, sizeof n, "audio_tower.layers.%d.%s.weight", l, ln[i]);
            add(w, n, ENC_D, 0, 0.1f, 1.0f);
            snprintf(n, sizeof n, "audio_tower.layers.%d.%s.bias", l, ln[i]);
            add(w, n, ENC_D, 0, 0.05f, 0.0f);
        }
    }
    add(w, "audio_tower.ln_post.weight", ENC_D, 0, 0.1f, 1.0f);
    add(w, "audio_tower.ln_post.bias", ENC_D, 0, 0.05f, 0.0f);
    add(w, "audio_tower.proj1.weight", ENC_D, ENC_D, 0.1f, 0.0f);
    add(w, "audio_tower.proj1.bias", ENC_D, 0, 0.02f, 0.0f);
    add(w, "audio_tower.proj2.weight", ENC_D, DEC_D, 0.1f, 0.0f);
    add(w, "audio_tower.proj2.bias", DEC_D, 0, 0.02f, 0.0f);
}

static void add_decoder(writer *w, int tied)
{
    char n[64];
    add(w, "token_embd.weight", DEC_D, VOCAB, 0.5f, 0.0f);
    add(w, "output_norm.weight", DEC_D, 0, 0.1f, 1.0f);
    if (!tied)
        add(w, "output.weight", DEC_D, VOCAB, 0.2f, 0.0f);
    for (int l = 0; l < DEC_LAYERS; l++) {
#define DEC(s, c, r, sc, b) (snprintf(n, sizeof n, "blk.%d." s, l), add(w, n, c, r, sc, b))
        DEC("attn_norm.weight", DEC_D, 0, 0.1f, 1.0f);
        DEC("attn_q.weight", DEC_D, DEC_HEADS * DEC_HD, 0.1f, 0.0f);
        DEC("attn_k.weight", DEC_D, DEC_KV * DEC_HD, 0.1f, 0.0f);
        DEC("attn_v.weight", DEC_D, DEC_KV * DEC_HD, 0.1f, 0.0f);
        DEC("attn_output.weight", DEC_HEADS * DEC_HD, DEC_D, 0.1f, 0.0f);
        DEC("attn_q_norm.weight", DEC_HD, 0, 0.1f, 1.0f);
        DEC("attn_k_norm.weight", DEC_HD, 0, 0.1f, 1.0f);
        DEC("ffn_norm.weight", DEC_D, 0, 0.1f, 1.0f);
        DEC("ffn_gate.weight", DEC_D, DEC_FF, 0.1f, 0.0f);
        DEC("ffn_up.weight", DEC_D, DEC_FF, 0.1f, 0.0f);
        DEC("ffn_down.weight", DEC_FF, DEC_D, 0.07f, 0.0f);
#undef DEC
    }
}

static void add_keys(ft_gguf_kv_buffer *kv)
{
    ft_gguf_kv_add_string(kv, "general.architecture", "qwen3asr");
    ft_gguf_kv_add_u32(kv, "qwen3asr.vocab_size", VOCAB);
    ft_gguf_kv_add_u32(kv, "qwen3asr.embedding_length", DEC_D);
    ft_gguf_kv_add_u32(kv, "qwen3asr.block_count", DEC_LAYERS);
    ft_gguf_kv_add_u32(kv, "qwen3asr.attention.head_count", DEC_HEADS);
    ft_gguf_kv_add_u32(kv, "qwen3asr.attention.head_count_kv", DEC_KV);
    ft_gguf_kv_add_u32(kv, "qwen3asr.attention.key_length", DEC_HD);
    ft_gguf_kv_add_u32(kv, "qwen3asr.feed_forward_length", DEC_FF);
    ft_gguf_kv_add_u32(kv, "qwen3asr.context_length", 4096);
    ft_gguf_kv_add_f32(kv, "qwen3asr.rope.freq_base", 1000000.0f);
    ft_gguf_kv_add_f32(kv, "qwen3asr.attention.layer_norm_rms_epsilon", 1e-6f);
    ft_gguf_kv_add_u32(kv, "qwen3asr.audio.n_mels", N_MELS);
    ft_gguf_kv_add_u32(kv, "qwen3asr.audio.conv_channels", CONV_CH);
    ft_gguf_kv_add_u32(kv, "qwen3asr.audio.embedding_length", ENC_D);
    ft_gguf_kv_add_u32(kv, "qwen3asr.audio.block_count", ENC_LAYERS);
    ft_gguf_kv_add_u32(kv, "qwen3asr.audio.attention.head_count", ENC_HEADS);
    ft_gguf_kv_add_u32(kv, "qwen3asr.audio.feed_forward_length", ENC_FFN);
    ft_gguf_kv_add_u32(kv, "qwen3asr.audio.output_length", DEC_D);
    /* the vocab's specials: 500 endoftext, 501 im_start, 502 im_end, 503 think, 507-509 vision */
    ft_gguf_kv_add_u32(kv, "qwen3asr.token.im_start", 501);
    ft_gguf_kv_add_u32(kv, "qwen3asr.token.im_end", 502);
    ft_gguf_kv_add_u32(kv, "qwen3asr.token.asr_text", 503);
    ft_gguf_kv_add_u32(kv, "qwen3asr.token.audio_start", 507);
    ft_gguf_kv_add_u32(kv, "qwen3asr.token.audio_end", 508);
    ft_gguf_kv_add_u32(kv, "qwen3asr.token.audio_pad", 509);
    int32_t stop[2] = { 502, 500 };
    pn_gguf_kv_add_arr(kv, "qwen3asr.token.stop", GGUF_TYPE_INT32, stop, 2);
}

static int write_model(const char *path, int tied)
{
    static writer w;
    memset(&w, 0, sizeof w);
    ft_gguf_kv_buffer kv = { 0 };
    add_keys(&kv);
    int rc = tiny_add_vocab(&kv);
    add_tower(&w);
    add_decoder(&w, tied);
    if (rc == 0 && !w.failed && !kv.failed)
        rc = ft_gguf_write_file(path, kv.bytes, kv.used, kv.count, w.t, (uint32_t)w.n, 32) ==
                     FT_GGUF_WRITE_OK
                 ? 0
                 : -1;
    else
        rc = -1;
    for (int i = 0; i < w.n; i++) {
        free((void *)w.t[i].name);
        free(w.data[i]);
    }
    ft_gguf_kv_free(&kv);
    return rc;
}

int qwen3_asr_tiny_write(const char *path)
{
    return write_model(path, 0);
}

int qwen3_asr_tiny_write_tied(const char *path)
{
    return write_model(path, 1);
}
