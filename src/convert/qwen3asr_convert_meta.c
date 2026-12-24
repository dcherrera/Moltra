/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3asr_convert_meta.c
 * @brief  Qwen3-ASR GGUF metadata: general.*, qwen3asr.audio.* / .text.* / .token.* / .source.*, the
 *         Qwen2 byte-BPE tokenizer (token types as llama.cpp's converter assigns them) and the chat template.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "qwen3asr_convert_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf_kv_write.h"
#include "hf_bpe_tokenizer.h"

#define A(s) "qwen3asr.audio." s
#define T(s) "qwen3asr." s   /* the decoder: llama-style keys, as the dense loader reads them */

static void u32(ft_gguf_kv_buffer *kv, const char *k, int v)
{
    ft_gguf_kv_add_u32(kv, k, (uint32_t)v);
}

static void hparams(const q3a_config *c, int tied_head, ft_gguf_kv_buffer *kv)
{
    u32(kv, A("sample_rate"), c->fe_rate);
    u32(kv, A("n_fft"), c->fe_n_fft);
    u32(kv, A("hop_length"), c->fe_hop);
    u32(kv, A("n_mels"), c->a_mels);
    u32(kv, A("chunk_frames"), 2 * c->a_window);
    u32(kv, A("window_infer_frames"), c->a_window_infer);
    u32(kv, A("conv_channels"), c->a_conv);
    u32(kv, A("embedding_length"), c->a_d);
    u32(kv, A("block_count"), c->a_layers);
    u32(kv, A("attention.head_count"), c->a_heads);
    u32(kv, A("feed_forward_length"), c->a_ffn);
    u32(kv, A("output_length"), c->a_out);
    u32(kv, A("max_source_positions"), c->a_max_pos);
    u32(kv, T("block_count"), c->t_layers);
    u32(kv, T("embedding_length"), c->t_d);
    u32(kv, T("attention.head_count"), c->t_heads);
    u32(kv, T("attention.head_count_kv"), c->t_kv_heads);
    u32(kv, T("attention.key_length"), c->t_head_dim);
    u32(kv, T("feed_forward_length"), c->t_ffn);
    u32(kv, T("vocab_size"), c->t_vocab);
    u32(kv, T("context_length"), c->t_ctx);
    ft_gguf_kv_add_f32(kv, T("attention.layer_norm_rms_epsilon"), c->t_eps);
    ft_gguf_kv_add_f32(kv, T("rope.freq_base"), c->t_rope_theta);
    u32(kv, T("rope.dimension_count"), c->t_head_dim);
    pn_gguf_kv_add_arr(kv, T("rope.mrope_section"), GGUF_TYPE_INT32, c->mrope, 3);
    pn_gguf_kv_add_bool(kv, T("tied_head"), tied_head != 0);
}

/* The Qwen3-ASR token ids the engine needs, from the loaded tokenizer. */
static int token_ids(const q3a_model *m, const pn_hf_bpe *t, ft_gguf_kv_buffer *kv, char *err, size_t err_cap)
{
    int asr = pn_hf_bpe_token_id(t, "<asr_text>"), ims = pn_hf_bpe_token_id(t, "<|im_start|>");
    int ime = pn_hf_bpe_token_id(t, "<|im_end|>"), eot = pn_hf_bpe_token_id(t, "<|endoftext|>");
    if (asr < 0 || ims < 0 || ime < 0 || eot < 0) {
        snprintf(err, err_cap, "<asr_text> / <|im_start|> / <|im_end|> / <|endoftext|> not in the vocab");
        return -1;
    }
    u32(kv, "qwen3asr.token.audio_start", m->cfg.tok_audio_start);
    u32(kv, "qwen3asr.token.audio_end", m->cfg.tok_audio_end);
    u32(kv, "qwen3asr.token.audio_pad", m->cfg.tok_audio_pad);
    u32(kv, "qwen3asr.token.asr_text", asr);
    u32(kv, "qwen3asr.token.im_start", ims);
    u32(kv, "qwen3asr.token.im_end", ime);
    int32_t stops[2] = { eot, ime };
    pn_gguf_kv_add_arr(kv, "qwen3asr.token.stop", GGUF_TYPE_INT32, stops, 2);
    return 0;
}

static int tokenizer(const q3a_model *m, ft_gguf_kv_buffer *kv)
{
    char err[512] = "";
    pn_hf_bpe *t = pn_hf_bpe_load(m->dir, m->cfg.t_vocab, err, sizeof(err));
    int rc = t ? pn_hf_bpe_write_kv(t, kv, err, sizeof(err)) : -1;
    if (rc == 0)
        rc = token_ids(m, t, kv, err, sizeof(err));
    if (rc != 0)
        fprintf(stderr, "qwen3asr_convert: %s\n", err);
    pn_hf_bpe_free(t);
    return rc;
}

static void provenance(const q3a_model *m, const pn_q3asr_conv_opts *o, ft_gguf_kv_buffer *kv)
{
    const char *names[Q3A_MAX_SHARDS], *sums[Q3A_MAX_SHARDS];
    for (int s = 0; s < m->n_shards; s++) {
        names[s] = m->shard_names[s];
        sums[s] = m->shard_sha[s];
    }
    if (o->source)
        ft_gguf_kv_add_string(kv, "qwen3asr.source.repo", o->source);
    pn_gguf_kv_add_arr_str(kv, "qwen3asr.source.files", names, (uint64_t)m->n_shards);
    pn_gguf_kv_add_arr_str(kv, "qwen3asr.source.sha256", sums, (uint64_t)m->n_shards);
}

int q3a_metadata(const q3a_model *m, const pn_q3asr_conv_opts *o, int tied_head, ft_gguf_kv_buffer *kv)
{
    ft_gguf_kv_add_string(kv, "general.architecture", "qwen3asr");
    ft_gguf_kv_add_string(kv, "general.type", "model");
    ft_gguf_kv_add_string(kv, "general.name", "Qwen3-ASR 1.7B");
    ft_gguf_kv_add_string(kv, "general.license", "apache-2.0");
    ft_gguf_kv_add_u32(kv, "general.file_type", 32);   /* MOSTLY_BF16 */
    hparams(&m->cfg, tied_head, kv);
    provenance(m, o, kv);
    if (tokenizer(m, kv) != 0)
        return -1;
    return kv->failed ? -1 : 0;
}
