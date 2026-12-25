/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_convert_meta.c
 * @brief  Qwen3-TTS converter metadata: talker / code-predictor hyper-parameters, codec and token ids, sampling
 *         defaults, the three config files verbatim, the shared byte-BPE tokenizer, provenance.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "qwen3tts_convert_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf_kv_write.h"
#include "../serve/json_reader.h"
#include "hf_bpe_tokenizer.h"

#define K(s) "qwen3tts." s

static void u32(ft_gguf_kv_buffer *kv, const char *k, int v)
{
    ft_gguf_kv_add_u32(kv, k, (uint32_t)v);
}

static char *read_rel(const q3t_model *m, const char *rel)
{
    char path[1200];
    snprintf(path, sizeof(path), "%s/%s", m->dir, rel);
    FILE *f = fopen(path, "rb");
    char *buf = NULL;
    long n = f && fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
    if (n >= 0 && fseek(f, 0, SEEK_SET) == 0 && (buf = malloc((size_t)n + 1)) != NULL) {
        if (fread(buf, 1, (size_t)n, f) == (size_t)n) {
            buf[n] = 0;
        } else {
            free(buf);
            buf = NULL;
        }
    }
    if (f)
        fclose(f);
    if (!buf)
        fprintf(stderr, "qwen3tts_convert: cannot read %s\n", path);
    return buf;
}

/* A required integer member; -1 (stderr) when missing. */
static int need(const jr_value *o, const char *key, int *out)
{
    const jr_value *v = jr_object_get(o, key);
    if (jr_kind(v) != JR_NUMBER) {
        fprintf(stderr, "qwen3tts_convert: config lacks %s\n", key);
        return -1;
    }
    *out = (int)jr_as_number(v, 0);
    return 0;
}

/* The decoder keys of one dense stack (talker: `qwen3tts.*`, code predictor: `qwen3tts.cp.*`). */
static int dense_keys(const jr_value *c, const char *pre, ft_gguf_kv_buffer *kv)
{
    static const char *const ints[][2] = {
        { "num_hidden_layers", "block_count" },          { "hidden_size", "embedding_length" },
        { "num_attention_heads", "attention.head_count" }, { "num_key_value_heads", "attention.head_count_kv" },
        { "head_dim", "attention.key_length" },          { "intermediate_size", "feed_forward_length" },
        { "vocab_size", "vocab_size" },                  { "max_position_embeddings", "context_length" },
        { "num_code_groups", "num_code_groups" },
    };
    char key[96];
    for (size_t i = 0; i < sizeof(ints) / sizeof(ints[0]); i++) {
        int v;
        if (need(c, ints[i][0], &v) != 0)
            return -1;
        snprintf(key, sizeof(key), "%s%s", pre, ints[i][1]);
        u32(kv, key, v);
        if (strcmp(ints[i][0], "head_dim") == 0) {
            snprintf(key, sizeof(key), "%srope.dimension_count", pre);
            u32(kv, key, v);
        }
    }
    snprintf(key, sizeof(key), "%sattention.layer_norm_rms_epsilon", pre);
    ft_gguf_kv_add_f32(kv, key, (float)jr_as_number(jr_object_get(c, "rms_norm_eps"), 1e-6));
    snprintf(key, sizeof(key), "%srope.freq_base", pre);
    ft_gguf_kv_add_f32(kv, key, (float)jr_as_number(jr_object_get(c, "rope_theta"), 1e6));
    return 0;
}

/* Codec special ids and the language table (names and ids, in config order). */
static int talker_ids(const jr_value *t, ft_gguf_kv_buffer *kv)
{
    static const char *const ids[][2] = {
        { "codec_pad_id", K("codec.pad") },         { "codec_bos_id", K("codec.bos") },
        { "codec_eos_token_id", K("codec.eos") },   { "codec_think_id", K("codec.think") },
        { "codec_nothink_id", K("codec.nothink") }, { "codec_think_bos_id", K("codec.think_bos") },
        { "codec_think_eos_id", K("codec.think_eos") }, { "text_vocab_size", K("text_vocab_size") },
        { "text_hidden_size", K("text_embedding_length") },
    };
    for (size_t i = 0; i < sizeof(ids) / sizeof(ids[0]); i++) {
        int v;
        if (need(t, ids[i][0], &v) != 0)
            return -1;
        u32(kv, ids[i][1], v);
    }
    const jr_value *lang = jr_object_get(t, "codec_language_id");
    int n = jr_object_member_count(lang);
    const char *names[64];
    int32_t vals[64];
    if (n < 1 || n > 64) {
        fprintf(stderr, "qwen3tts_convert: config lacks codec_language_id\n");
        return -1;
    }
    for (int i = 0; i < n; i++) {
        names[i] = jr_object_key_at(lang, i);
        vals[i] = (int32_t)jr_as_number(jr_object_value_at(lang, i), -1);
    }
    pn_gguf_kv_add_arr_str(kv, K("codec.language_names"), names, (uint64_t)n);
    pn_gguf_kv_add_arr(kv, K("codec.language_ids"), GGUF_TYPE_INT32, vals, (uint64_t)n);
    return 0;
}

static int config_keys(const char *txt, ft_gguf_kv_buffer *kv, int *text_vocab)
{
    jr_value *root = jr_parse(txt);
    const jr_value *t = jr_object_get(root, "talker_config"), *cp = jr_object_get(t, "code_predictor_config");
    const jr_value *spk = jr_object_get(root, "speaker_encoder_config");
    int ids[3], rc = -1;
    if (!t || !cp || !spk) {
        fprintf(stderr, "qwen3tts_convert: config.json lacks talker_config / code_predictor_config / speaker_encoder_config\n");
    } else if (dense_keys(t, K(""), kv) == 0 && dense_keys(cp, K("cp."), kv) == 0 && talker_ids(t, kv) == 0 &&
               need(root, "tts_bos_token_id", &ids[0]) == 0 && need(root, "tts_eos_token_id", &ids[1]) == 0 &&
               need(root, "tts_pad_token_id", &ids[2]) == 0) {
        u32(kv, K("token.tts_bos"), ids[0]);
        u32(kv, K("token.tts_eos"), ids[1]);
        u32(kv, K("token.tts_pad"), ids[2]);
        u32(kv, K("speaker.embedding_length"), (int)jr_as_number(jr_object_get(spk, "enc_dim"), 0));
        u32(kv, K("speaker.sample_rate"), (int)jr_as_number(jr_object_get(spk, "sample_rate"), 0));
        *text_vocab = (int)jr_as_number(jr_object_get(t, "text_vocab_size"), 0);
        rc = 0;
    }
    jr_free(root);
    return rc;
}

/* The codec decoder's hyper-parameters (speech_tokenizer/config.json decoder_config) as typed keys, so the engine
 * reads them without a JSON parser. */
static int codec_keys(const char *txt, ft_gguf_kv_buffer *kv)
{
    static const char *const ints[][2] = {
        { "codebook_size", K("codec.codebook_size") },   { "codebook_dim", K("codec.codebook_dim") },
        { "latent_dim", K("codec.latent_dim") },         { "hidden_size", K("codec.embedding_length") },
        { "num_attention_heads", K("codec.attention.head_count") }, { "head_dim", K("codec.attention.key_length") },
        { "num_hidden_layers", K("codec.block_count") }, { "intermediate_size", K("codec.feed_forward_length") },
        { "sliding_window", K("codec.attention.sliding_window") }, { "decoder_dim", K("codec.decoder_dim") },
        { "num_quantizers", K("codec.num_quantizers") },
    };
    jr_value *root = jr_parse(txt);
    const jr_value *dc = jr_object_get(root, "decoder_config");
    int rc = dc ? 0 : -1;
    for (size_t i = 0; rc == 0 && i < sizeof(ints) / sizeof(ints[0]); i++) {
        int v;
        if ((rc = need(dc, ints[i][0], &v)) == 0)
            u32(kv, ints[i][1], v);
    }
    if (rc == 0) {
        int32_t rates[4], ups[2];
        const jr_value *r = jr_object_get(dc, "upsample_rates"), *u = jr_object_get(dc, "upsampling_ratios");
        rc = jr_array_len(r) == 4 && jr_array_len(u) == 2 ? 0 : -1;
        for (int i = 0; rc == 0 && i < 4; i++)
            rates[i] = (int32_t)jr_as_number(jr_array_get(r, i), 0);
        for (int i = 0; rc == 0 && i < 2; i++)
            ups[i] = (int32_t)jr_as_number(jr_array_get(u, i), 0);
        if (rc == 0) {
            pn_gguf_kv_add_arr(kv, K("codec.upsample_rates"), GGUF_TYPE_INT32, rates, 4);
            pn_gguf_kv_add_arr(kv, K("codec.upsampling_ratios"), GGUF_TYPE_INT32, ups, 2);
            ft_gguf_kv_add_f32(kv, K("codec.rope.freq_base"),
                               (float)jr_as_number(jr_object_get(dc, "rope_theta"), 10000.0));
            ft_gguf_kv_add_f32(kv, K("codec.attention.layer_norm_rms_epsilon"),
                               (float)jr_as_number(jr_object_get(dc, "rms_norm_eps"), 1e-5));
        }
    }
    if (rc != 0)
        fprintf(stderr, "qwen3tts_convert: speech_tokenizer/config.json lacks a usable decoder_config\n");
    jr_free(root);
    return rc;
}

/* Sampling defaults (generation_config.json): talker and code predictor ("subtalker"). */
static int sampling_keys(const char *txt, ft_gguf_kv_buffer *kv)
{
    jr_value *g = jr_parse(txt);
    if (!g) {
        fprintf(stderr, "qwen3tts_convert: generation_config.json is not JSON\n");
        return -1;
    }
    ft_gguf_kv_add_f32(kv, K("sampling.temperature"), (float)jr_as_number(jr_object_get(g, "temperature"), 0.9));
    u32(kv, K("sampling.top_k"), (int)jr_as_number(jr_object_get(g, "top_k"), 50));
    ft_gguf_kv_add_f32(kv, K("sampling.top_p"), (float)jr_as_number(jr_object_get(g, "top_p"), 1.0));
    ft_gguf_kv_add_f32(kv, K("sampling.repetition_penalty"),
                       (float)jr_as_number(jr_object_get(g, "repetition_penalty"), 1.05));
    u32(kv, K("sampling.max_new_tokens"), (int)jr_as_number(jr_object_get(g, "max_new_tokens"), 8192));
    ft_gguf_kv_add_f32(kv, K("cp.sampling.temperature"),
                       (float)jr_as_number(jr_object_get(g, "subtalker_temperature"), 0.9));
    u32(kv, K("cp.sampling.top_k"), (int)jr_as_number(jr_object_get(g, "subtalker_top_k"), 50));
    ft_gguf_kv_add_f32(kv, K("cp.sampling.top_p"), (float)jr_as_number(jr_object_get(g, "subtalker_top_p"), 1.0));
    jr_free(g);
    return 0;
}

static int tokenizer(const q3t_model *m, int text_vocab, ft_gguf_kv_buffer *kv)
{
    char err[512] = "";
    pn_hf_bpe *t = pn_hf_bpe_load(m->dir, text_vocab, err, sizeof(err));
    int rc = t ? pn_hf_bpe_write_kv(t, kv, err, sizeof(err)) : -1;
    if (rc == 0) {
        int ims = pn_hf_bpe_token_id(t, "<|im_start|>"), ime = pn_hf_bpe_token_id(t, "<|im_end|>");
        int asst = pn_hf_bpe_token_id(t, "assistant");
        if (ims < 0 || ime < 0 || asst < 0) {
            snprintf(err, sizeof(err), "<|im_start|> / <|im_end|> / assistant not in the vocab");
            rc = -1;
        } else {
            u32(kv, K("token.im_start"), ims);
            u32(kv, K("token.im_end"), ime);
            u32(kv, K("token.assistant"), asst);
        }
    }
    if (rc != 0)
        fprintf(stderr, "qwen3tts_convert: %s\n", err);
    pn_hf_bpe_free(t);
    return rc;
}

static void provenance(const q3t_model *m, const pn_q3tts_conv_opts *o, ft_gguf_kv_buffer *kv)
{
    const char *names[2] = { Q3T_MAIN, Q3T_CODEC }, *sums[2] = { m->sha[0], m->sha[1] };
    if (o->source)
        ft_gguf_kv_add_string(kv, K("source.repo"), o->source);
    pn_gguf_kv_add_arr_str(kv, K("source.files"), names, 2);
    pn_gguf_kv_add_arr_str(kv, K("source.sha256"), sums, 2);
}

int q3t_metadata(const q3t_model *m, const pn_q3tts_conv_opts *o, ft_gguf_kv_buffer *kv)
{
    static const char *const files[3][2] = { { "config.json", K("config_json") },
                                             { "generation_config.json", K("generation_config_json") },
                                             { "speech_tokenizer/config.json", K("codec.config_json") } };
    char *txt[3] = { 0 };
    int rc = 0, text_vocab = 0;

    ft_gguf_kv_add_string(kv, "general.architecture", "qwen3tts");
    ft_gguf_kv_add_string(kv, "general.type", "model");
    ft_gguf_kv_add_string(kv, "general.name", "Qwen3-TTS-12Hz 1.7B");
    ft_gguf_kv_add_string(kv, "general.license", "apache-2.0");
    ft_gguf_kv_add_u32(kv, "general.file_type", 32);   /* MOSTLY_BF16 (the codec stays F32) */
    for (int i = 0; i < 3 && rc == 0; i++) {
        if (!(txt[i] = read_rel(m, files[i][0])))
            rc = -1;
        else
            ft_gguf_kv_add_string(kv, files[i][1], txt[i]);
    }
    if (rc == 0)
        rc = config_keys(txt[0], kv, &text_vocab);
    if (rc == 0)
        rc = sampling_keys(txt[1], kv);
    if (rc == 0)
        rc = codec_keys(txt[2], kv);
    if (rc == 0) {
        provenance(m, o, kv);
        rc = tokenizer(m, text_vocab, kv);
    }
    for (int i = 0; i < 3; i++)
        free(txt[i]);
    return rc == 0 && !kv->failed ? 0 : -1;
}
