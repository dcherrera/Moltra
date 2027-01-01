/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_tiny.h
 * @brief  A tiny synthetic Z-Image GGUF for the tests: seeded bf16-valued weights for the DiT,
 *         a 2-layer Qwen3 text encoder and a small VAE decoder, written in the converter's layout,
 *         with the f32 values kept in memory for the tests' naive references.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef TESTS_ZIMAGE_TINY_H
#define TESTS_ZIMAGE_TINY_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tt/convert/ft_gguf_write.h"

#include "../src/formats/gguf_kv_write.h"

/* DiT */
/* DiT shape: a test may set its own before including (the die's attention takes head dim 64, 128 or 512) */
#ifndef TZ_DIM
#define TZ_DIM 64
#define TZ_HEADS 2
#define TZ_HD 32
#define TZ_FFN 96
#define TZ_AXES_INIT { 8, 12, 12 }
#endif
#define TZ_LAYERS 2
#define TZ_REF 2
#define TZ_IN 4
#define TZ_CAP 32
/* text encoder (Qwen3) */
#define TZ_TE_LAYERS 2
#define TZ_TE_HEADS 2
#define TZ_TE_KV 1
#define TZ_TE_HD 16
#define TZ_TE_FFN 64
/* VAE */
#define TZ_GROUPS 8
#define TZ_MAXT 400

static const int TZ_AXES[3] = TZ_AXES_INIT;
static const int TZ_VAE_CH[4] = { 32, 64, 64, 64 };

typedef struct {
    char name[TZ_MAXT][96];
    float *f[TZ_MAXT];        /* bf16-valued f32 copy */
    uint16_t *b[TZ_MAXT];     /* stored bf16 */
    uint64_t dims[TZ_MAXT][4];
    uint32_t nd[TZ_MAXT];
    size_t n_el[TZ_MAXT];
    int n;
} tz_model;

static uint32_t tz_rng(uint32_t *s) {
    *s = *s * 1664525u + 1013904223u;
    return *s >> 8;
}

/* `base` + `sfx` into n: a name too long for n fails the test (cut, it would name another tensor). */
static inline const char *tz_name(char *n, size_t cap, const char *base, const char *sfx) {
    if (snprintf(n, cap, "%s%s", base, sfx) >= (int)cap) {
        fprintf(stderr, "tensor name too long: %s%s\n", base, sfx);
        exit(1);
    }
    return n;
}

/* Round to bf16 (nearest even). */
static uint16_t tz_bf16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    x += 0x7fffu + ((x >> 16) & 1u);
    return (uint16_t)(x >> 16);
}

/* A tensor of GGUF dims d0 (innermost) .. : values base + scale * U(-1, 1), seeded by its index. */
static void tz_add(tz_model *m, const char *name, int nd, uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, float base,
                   float scale) {
    const int i = m->n++;
    snprintf(m->name[i], sizeof(m->name[i]), "%s", name);
    uint64_t d[4] = { d0, d1, d2, d3 };
    size_t n = 1;
    for (int k = 0; k < nd; k++)
        n *= (size_t)d[k], m->dims[i][k] = d[k];
    m->nd[i] = (uint32_t)nd;
    m->n_el[i] = n;
    m->f[i] = malloc(n * sizeof(float));
    m->b[i] = malloc(n * sizeof(uint16_t));
    uint32_t s = 0x9e3779b9u * (uint32_t)(i + 1);
    for (size_t k = 0; k < n; k++) {
        const float v = base + scale * ((float)(tz_rng(&s) & 0xffff) / 32768.0f - 1.0f);
        m->b[i][k] = tz_bf16(v);
        const uint32_t x = (uint32_t)m->b[i][k] << 16;
        memcpy(&m->f[i][k], &x, 4);
    }
}

static const float *tz_get(const tz_model *m, const char *name) {
    for (int i = 0; i < m->n; i++)
        if (strcmp(m->name[i], name) == 0)
            return m->f[i];
    fprintf(stderr, "tz_get: no %s\n", name);
    return NULL;
}

/* A linear `out` x `in` (GGUF dims in, out) at 1/sqrt(in) scale, plus `.bias` when asked. */
static void tz_lin(tz_model *m, const char *base, int out, int in, int bias) {
    char n[96];
    tz_name(n, sizeof(n), base, ".weight");
    tz_add(m, n, 2, (uint64_t)in, (uint64_t)out, 0, 0, 0.0f, 1.7f / sqrtf((float)in));
    if (bias) {
        tz_name(n, sizeof(n), base, ".bias");
        tz_add(m, n, 1, (uint64_t)out, 0, 0, 0, 0.0f, 0.1f);
    }
}

static void tz_conv(tz_model *m, const char *base, int out, int in, int k) {
    char n[96];
    tz_name(n, sizeof(n), base, ".weight");
    tz_add(m, n, 4, (uint64_t)k, (uint64_t)k, (uint64_t)in, (uint64_t)out, 0.0f, 1.7f / sqrtf((float)(in * k * k)));
    tz_name(n, sizeof(n), base, ".bias");
    tz_add(m, n, 1, (uint64_t)out, 0, 0, 0, 0.0f, 0.1f);
}

static void tz_vec(tz_model *m, const char *name, int n, float base, float scale) {
    tz_add(m, name, 1, (uint64_t)n, 0, 0, 0, base, scale);
}

static void tz_block(tz_model *m, const char *pre, int modulated) {
    char n[96];
#define TZN(s) (snprintf(n, sizeof(n), "%s.%s", pre, s), n)
    tz_lin(m, TZN("attention.to_q"), TZ_DIM, TZ_DIM, 0);
    tz_lin(m, TZN("attention.to_k"), TZ_DIM, TZ_DIM, 0);
    tz_lin(m, TZN("attention.to_v"), TZ_DIM, TZ_DIM, 0);
    tz_lin(m, TZN("attention.to_out.0"), TZ_DIM, TZ_DIM, 0);
    tz_vec(m, TZN("attention.norm_q.weight"), TZ_HD, 1.0f, 0.2f);
    tz_vec(m, TZN("attention.norm_k.weight"), TZ_HD, 1.0f, 0.2f);
    tz_lin(m, TZN("feed_forward.w1"), TZ_FFN, TZ_DIM, 0);
    tz_lin(m, TZN("feed_forward.w2"), TZ_DIM, TZ_FFN, 0);
    tz_lin(m, TZN("feed_forward.w3"), TZ_FFN, TZ_DIM, 0);
    tz_vec(m, TZN("attention_norm1.weight"), TZ_DIM, 1.0f, 0.2f);
    tz_vec(m, TZN("attention_norm2.weight"), TZ_DIM, 1.0f, 0.2f);
    tz_vec(m, TZN("ffn_norm1.weight"), TZ_DIM, 1.0f, 0.2f);
    tz_vec(m, TZN("ffn_norm2.weight"), TZ_DIM, 1.0f, 0.2f);
    if (modulated)
        tz_lin(m, TZN("adaLN_modulation.0"), 4 * TZ_DIM, 256, 1);
#undef TZN
}

static void tz_resnet(tz_model *m, const char *pre, int cin, int cout) {
    char n[96];
#define TZN(s) (snprintf(n, sizeof(n), "%s.%s", pre, s), n)
    tz_vec(m, TZN("norm1.weight"), cin, 1.0f, 0.2f);
    tz_vec(m, TZN("norm1.bias"), cin, 0.0f, 0.1f);
    tz_conv(m, TZN("conv1"), cout, cin, 3);
    tz_vec(m, TZN("norm2.weight"), cout, 1.0f, 0.2f);
    tz_vec(m, TZN("norm2.bias"), cout, 0.0f, 0.1f);
    tz_conv(m, TZN("conv2"), cout, cout, 3);
    if (cin != cout)
        tz_conv(m, TZN("conv_shortcut"), cout, cin, 1);
#undef TZN
}

static const char *const TZ_VOCAB[] = { "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n",
                                        "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "\xc4\x8a",
                                        "\xc4\xa0", "<|im_start|>", "<|im_end|>", "<|endoftext|>" };
#define TZ_VOCAB_N 31

/* The weights (DiT, text encoder under llama.cpp names, VAE decoder). */
static void tz_build(tz_model *m) {
    memset(m, 0, sizeof(*m));
    char n[96];
    tz_lin(m, "dit.x_embedder", TZ_DIM, 4 * TZ_IN, 1);
    tz_vec(m, "dit.cap_embedder.0.weight", TZ_CAP, 1.0f, 0.2f);
    tz_lin(m, "dit.cap_embedder.1", TZ_DIM, TZ_CAP, 1);
    tz_lin(m, "dit.t_embedder.mlp.0", 128, 256, 1);
    tz_lin(m, "dit.t_embedder.mlp.2", 256, 128, 1);
    tz_add(m, "dit.x_pad_token", 2, TZ_DIM, 1, 0, 0, 0.0f, 0.5f);
    tz_add(m, "dit.cap_pad_token", 2, TZ_DIM, 1, 0, 0, 0.0f, 0.5f);
    for (int i = 0; i < TZ_REF; i++) {
        snprintf(n, sizeof(n), "dit.noise_refiner.%d", i), tz_block(m, n, 1);
        snprintf(n, sizeof(n), "dit.context_refiner.%d", i), tz_block(m, n, 0);
    }
    for (int i = 0; i < TZ_LAYERS; i++)
        snprintf(n, sizeof(n), "dit.layers.%d", i), tz_block(m, n, 1);
    tz_lin(m, "dit.final_layer.adaLN_modulation.1", TZ_DIM, 256, 1);
    tz_lin(m, "dit.final_layer.linear", 4 * TZ_IN, TZ_DIM, 1);
    /* text encoder */
    tz_add(m, "token_embd.weight", 2, TZ_CAP, TZ_VOCAB_N, 0, 0, 0.0f, 1.0f);
    tz_vec(m, "output_norm.weight", TZ_CAP, 1.0f, 0.2f);
    for (int l = 0; l < TZ_TE_LAYERS; l++) {
#define TZB(s) (snprintf(n, sizeof(n), "blk.%d.%s", l, s), n)
        tz_vec(m, TZB("attn_norm.weight"), TZ_CAP, 1.0f, 0.2f);
        tz_lin(m, (snprintf(n, sizeof(n), "blk.%d.attn_q", l), n), TZ_TE_HEADS * TZ_TE_HD, TZ_CAP, 0);
        tz_lin(m, (snprintf(n, sizeof(n), "blk.%d.attn_k", l), n), TZ_TE_KV * TZ_TE_HD, TZ_CAP, 0);
        tz_lin(m, (snprintf(n, sizeof(n), "blk.%d.attn_v", l), n), TZ_TE_KV * TZ_TE_HD, TZ_CAP, 0);
        tz_lin(m, (snprintf(n, sizeof(n), "blk.%d.attn_output", l), n), TZ_CAP, TZ_TE_HEADS * TZ_TE_HD, 0);
        tz_vec(m, TZB("attn_q_norm.weight"), TZ_TE_HD, 1.0f, 0.2f);
        tz_vec(m, TZB("attn_k_norm.weight"), TZ_TE_HD, 1.0f, 0.2f);
        tz_vec(m, TZB("ffn_norm.weight"), TZ_CAP, 1.0f, 0.2f);
        tz_lin(m, (snprintf(n, sizeof(n), "blk.%d.ffn_gate", l), n), TZ_TE_FFN, TZ_CAP, 0);
        tz_lin(m, (snprintf(n, sizeof(n), "blk.%d.ffn_up", l), n), TZ_TE_FFN, TZ_CAP, 0);
        tz_lin(m, (snprintf(n, sizeof(n), "blk.%d.ffn_down", l), n), TZ_CAP, TZ_TE_FFN, 0);
#undef TZB
    }
    /* VAE decoder: conv_in, mid (resnet, attention, resnet), 4 up levels of 2 resnets, out */
    const int top = TZ_VAE_CH[3];
    tz_conv(m, "vae.decoder.conv_in", top, TZ_IN, 3);
    tz_resnet(m, "vae.decoder.mid_block.resnets.0", top, top);
    tz_vec(m, "vae.decoder.mid_block.attentions.0.group_norm.weight", top, 1.0f, 0.2f);
    tz_vec(m, "vae.decoder.mid_block.attentions.0.group_norm.bias", top, 0.0f, 0.1f);
    tz_lin(m, "vae.decoder.mid_block.attentions.0.to_q", top, top, 1);
    tz_lin(m, "vae.decoder.mid_block.attentions.0.to_k", top, top, 1);
    tz_lin(m, "vae.decoder.mid_block.attentions.0.to_v", top, top, 1);
    tz_lin(m, "vae.decoder.mid_block.attentions.0.to_out.0", top, top, 1);
    tz_resnet(m, "vae.decoder.mid_block.resnets.1", top, top);
    int cin = top;
    for (int lvl = 0; lvl < 4; lvl++) {
        const int cout = TZ_VAE_CH[3 - lvl];
        for (int r = 0; r < 2; r++)
            snprintf(n, sizeof(n), "vae.decoder.up_blocks.%d.resnets.%d", lvl, r), tz_resnet(m, n, r ? cout : cin, cout);
        cin = cout;
        if (lvl < 3)
            snprintf(n, sizeof(n), "vae.decoder.up_blocks.%d.upsamplers.0.conv", lvl), tz_conv(m, n, cout, cout, 3);
    }
    tz_vec(m, "vae.decoder.conv_norm_out.weight", TZ_VAE_CH[0], 1.0f, 0.2f);
    tz_vec(m, "vae.decoder.conv_norm_out.bias", TZ_VAE_CH[0], 0.0f, 0.1f);
    tz_conv(m, "vae.decoder.conv_out", 3, TZ_VAE_CH[0], 3);
    /* VAE encoder: conv_in, 4 down levels of 1 resnet (+ stride-2 conv), mid, out (mean + logvar) */
    tz_conv(m, "vae.encoder.conv_in", TZ_VAE_CH[0], 3, 3);
    for (int lvl = 0; lvl < 4; lvl++) {
        const int ci = TZ_VAE_CH[lvl > 0 ? lvl - 1 : 0], co = TZ_VAE_CH[lvl];
        snprintf(n, sizeof(n), "vae.encoder.down_blocks.%d.resnets.0", lvl), tz_resnet(m, n, ci, co);
        if (lvl < 3)
            snprintf(n, sizeof(n), "vae.encoder.down_blocks.%d.downsamplers.0.conv", lvl), tz_conv(m, n, co, co, 3);
    }
    tz_resnet(m, "vae.encoder.mid_block.resnets.0", top, top);
    tz_vec(m, "vae.encoder.mid_block.attentions.0.group_norm.weight", top, 1.0f, 0.2f);
    tz_vec(m, "vae.encoder.mid_block.attentions.0.group_norm.bias", top, 0.0f, 0.1f);
    tz_lin(m, "vae.encoder.mid_block.attentions.0.to_q", top, top, 1);
    tz_lin(m, "vae.encoder.mid_block.attentions.0.to_k", top, top, 1);
    tz_lin(m, "vae.encoder.mid_block.attentions.0.to_v", top, top, 1);
    tz_lin(m, "vae.encoder.mid_block.attentions.0.to_out.0", top, top, 1);
    tz_resnet(m, "vae.encoder.mid_block.resnets.1", top, top);
    tz_vec(m, "vae.encoder.conv_norm_out.weight", top, 1.0f, 0.2f);
    tz_vec(m, "vae.encoder.conv_norm_out.bias", top, 0.0f, 0.1f);
    tz_conv(m, "vae.encoder.conv_out", 2 * TZ_IN, top, 3);
}

static void tz_free(tz_model *m) {
    for (int i = 0; i < m->n; i++)
        free(m->f[i]), free(m->b[i]);
}

static void tz_tokenizer_kv(ft_gguf_kv_buffer *kv) {
    ft_gguf_kv_add_string(kv, "tokenizer.ggml.model", "gpt2");
    ft_gguf_kv_add_string(kv, "tokenizer.ggml.pre", "qwen2");
    pn_gguf_kv_add_arr_str(kv, "tokenizer.ggml.tokens", TZ_VOCAB, TZ_VOCAB_N);
    pn_gguf_kv_add_arr_str(kv, "tokenizer.ggml.merges", TZ_VOCAB, 0);
    ft_gguf_kv_add_u32(kv, "tokenizer.ggml.eos_token_id", 29);
}

static void tz_te_kv(ft_gguf_kv_buffer *kv, const char *pre) {
    char k[96];
#define TZK(s) (snprintf(k, sizeof(k), "%s.%s", pre, s), k)
    ft_gguf_kv_add_u32(kv, TZK("block_count"), TZ_TE_LAYERS);
    ft_gguf_kv_add_u32(kv, TZK("embedding_length"), TZ_CAP);
    ft_gguf_kv_add_u32(kv, TZK("feed_forward_length"), TZ_TE_FFN);
    ft_gguf_kv_add_u32(kv, TZK("attention.head_count"), TZ_TE_HEADS);
    ft_gguf_kv_add_u32(kv, TZK("attention.head_count_kv"), TZ_TE_KV);
    ft_gguf_kv_add_u32(kv, TZK("attention.key_length"), TZ_TE_HD);
    ft_gguf_kv_add_u32(kv, TZK("attention.value_length"), TZ_TE_HD);
    ft_gguf_kv_add_u32(kv, TZK("context_length"), 4096);
    ft_gguf_kv_add_f32(kv, TZK("rope.freq_base"), 1000000.0f);
    ft_gguf_kv_add_f32(kv, TZK("attention.layer_norm_rms_epsilon"), 1e-6f);
#undef TZK
}

/* Write the Z-Image GGUF (all BF16). skip: a tensor name to leave out (NULL: none). */
static int tz_write(const tz_model *m, const char *path, const char *skip) {
    static const int32_t axes[3] = TZ_AXES_INIT, ch[4] = { 32, 64, 64, 64 };
    ft_gguf_kv_buffer kv = { 0 };
    ft_gguf_kv_add_string(&kv, "general.architecture", "zimage");
    ft_gguf_kv_add_u32(&kv, "zimage.dit.embedding_length", TZ_DIM);
    ft_gguf_kv_add_u32(&kv, "zimage.dit.block_count", TZ_LAYERS);
    ft_gguf_kv_add_u32(&kv, "zimage.dit.refiner_block_count", TZ_REF);
    ft_gguf_kv_add_u32(&kv, "zimage.dit.attention.head_count", TZ_HEADS);
    ft_gguf_kv_add_u32(&kv, "zimage.dit.in_channels", TZ_IN);
    ft_gguf_kv_add_u32(&kv, "zimage.dit.patch_size", 2);
    ft_gguf_kv_add_u32(&kv, "zimage.dit.caption_feature_length", TZ_CAP);
    ft_gguf_kv_add_u32(&kv, "zimage.dit.seq_multiple_of", 32);
    pn_gguf_kv_add_arr(&kv, "zimage.dit.rope.axes_dims", GGUF_TYPE_INT32, axes, 3);
    ft_gguf_kv_add_f32(&kv, "zimage.dit.rope.freq_base", 256.0f);
    ft_gguf_kv_add_f32(&kv, "zimage.dit.t_scale", 1000.0f);
    ft_gguf_kv_add_f32(&kv, "zimage.dit.attention.layer_norm_rms_epsilon", 1e-5f);
    tz_te_kv(&kv, "zimage.te");
    ft_gguf_kv_add_u32(&kv, "zimage.te.max_prompt_tokens", 512);
    ft_gguf_kv_add_string(&kv, "zimage.te.prompt_prefix", "<|im_start|>user\n");
    ft_gguf_kv_add_string(&kv, "zimage.te.prompt_suffix", "<|im_end|>\n<|im_start|>assistant\n");
    pn_gguf_kv_add_arr(&kv, "zimage.vae.block_out_channels", GGUF_TYPE_INT32, ch, 4);
    ft_gguf_kv_add_u32(&kv, "zimage.vae.layers_per_block", 1);
    ft_gguf_kv_add_u32(&kv, "zimage.vae.latent_channels", TZ_IN);
    ft_gguf_kv_add_u32(&kv, "zimage.vae.in_channels", 3);
    ft_gguf_kv_add_u32(&kv, "zimage.vae.norm_groups", TZ_GROUPS);
    ft_gguf_kv_add_f32(&kv, "zimage.vae.scaling_factor", 0.3611f);
    ft_gguf_kv_add_f32(&kv, "zimage.vae.shift_factor", 0.1159f);
    ft_gguf_kv_add_f32(&kv, "zimage.sched.shift", 3.0f);
    ft_gguf_kv_add_u32(&kv, "zimage.sched.steps", 8);
    tz_tokenizer_kv(&kv);
    ft_gguf_write_tensor *t = calloc((size_t)m->n, sizeof(*t));
    uint32_t nt = 0;
    for (int i = 0; t && i < m->n; i++) {
        if (skip && strcmp(skip, m->name[i]) == 0)
            continue;
        t[nt++] = (ft_gguf_write_tensor){ m->name[i], m->nd[i], { m->dims[i][0], m->dims[i][1], m->dims[i][2],
                                          m->dims[i][3] }, 30, m->b[i], (uint64_t)m->n_el[i] * 2, NULL, NULL };
    }
    int rc = t && !kv.failed ? ft_gguf_write_file(path, kv.bytes, kv.used, kv.count, t, nt, 32) : -1;
    ft_gguf_kv_free(&kv);
    free(t);
    return rc;
}

/* The text encoder alone as a plain F32 Qwen3 GGUF (the same values), for comparing paths. Inline: not
 * every test that includes this compares paths. */
static inline int tz_write_qwen3(const tz_model *m, const char *path) {
    ft_gguf_kv_buffer kv = { 0 };
    ft_gguf_kv_add_string(&kv, "general.architecture", "qwen3");
    tz_te_kv(&kv, "qwen3");
    tz_tokenizer_kv(&kv);
    ft_gguf_write_tensor *t = calloc((size_t)m->n, sizeof(*t));
    uint32_t nt = 0;
    for (int i = 0; t && i < m->n; i++) {
        if (strncmp(m->name[i], "dit.", 4) == 0 || strncmp(m->name[i], "vae.", 4) == 0)
            continue;
        t[nt++] = (ft_gguf_write_tensor){ m->name[i], m->nd[i], { m->dims[i][0], m->dims[i][1], m->dims[i][2],
                                          m->dims[i][3] }, 0, m->f[i], (uint64_t)m->n_el[i] * 4, NULL, NULL };
    }
    int rc = t && !kv.failed ? ft_gguf_write_file(path, kv.bytes, kv.used, kv.count, t, nt, 32) : -1;
    ft_gguf_kv_free(&kv);
    free(t);
    return rc;
}

#endif /* TESTS_ZIMAGE_TINY_H */
