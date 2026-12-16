/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_convert_meta.c
 * @brief  Qwen4 converter: GGUF metadata from config.json, generation_config.json, the int64
 *         PLE constants and tokenizer-compat/ (tokens, types, merges, chat template).
 *
 * Keys and value types follow the published file; the tokenizer is the byte-level BPE of
 * tokenizer-compat/tokenizer.json padded to the config vocab with "[PAD<id>]" (unused).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "qwen4exp_convert_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf_kv_write.h"
#include "../serve/json_reader.h"

#define K(s) "qwen4exp." s

static void u32(ft_gguf_kv_buffer *kv, const char *k, int v) { ft_gguf_kv_add_u32(kv, k, (uint32_t)v); }

static int ple_consts(const q4c_model *m, ft_gguf_kv_buffer *kv) {
    static const char *const sfx[3] = { "layer_multipliers", "ngram_heads_offsets",
                                        "ngram_heads_vocab_sizes" };
    static const char *const key[3] = { K("ple.layer_multipliers"), K("ple.head_offsets"),
                                        K("ple.head_vocab_sizes") };
    for (int i = 0; i < 3; i++) {
        char name[160];
        fs_tensor_info *info = NULL;
        snprintf(name, sizeof(name), "model.language_model.layers.%d.ple.ple_embedding.%s",
                 m->cfg.ple_layer, sfx[i]);
        const void *d = q4c_tensor(m, name, &info);
        const int ok = d && info && info->dtype == FS_DTYPE_I64 && info->ndim == 1;
        /* int64 -> uint64 bit for bit: never through float */
        if (ok)
            pn_gguf_kv_add_arr(kv, key[i], GGUF_TYPE_UINT64, d, (uint64_t)info->shape[0]);
        fs_free_info(info);
        if (!ok) {
            fprintf(stderr, "qwen4exp_convert: %s missing or not int64\n", name);
            return -1;
        }
    }
    return 0;
}

static int hparams(const q4c_model *m, int is_mtp, ft_gguf_kv_buffer *kv) {
    const q4c_config *c = &m->cfg;
    const int n_all = c->n_layer + (is_mtp ? c->mtp_layers : 0);
    uint8_t rec[Q4C_MAX_LAYERS + 4];
    int32_t cr[Q4C_MAX_LAYERS + 4];   /* INT32, as the pinned reference converter writes it */
    for (int i = 0; i < n_all; i++) {
        rec[i] = i < c->n_layer && c->is_linear[i];
        cr[i] = rec[i] ? 0 : c->idx_ratio;
    }
    const int32_t sec[4] = { c->rope_sections[0], c->rope_sections[1], c->rope_sections[2], 0 };
    u32(kv, K("block_count"), n_all);
    u32(kv, K("context_length"), c->ctx);
    u32(kv, K("embedding_length"), c->n_embd);
    u32(kv, K("attention.head_count"), c->n_head);
    u32(kv, K("attention.head_count_kv"), c->n_head_kv);
    pn_gguf_kv_add_arr(kv, K("rope.dimension_sections"), GGUF_TYPE_INT32, sec, 4);
    ft_gguf_kv_add_f32(kv, K("rope.freq_base"), c->rope_theta);
    ft_gguf_kv_add_f32(kv, K("attention.layer_norm_rms_epsilon"), c->eps);
    u32(kv, K("expert_count"), c->n_expert);
    u32(kv, K("expert_used_count"), c->n_expert_used);
    u32(kv, K("attention.key_length"), c->head_dim);
    u32(kv, K("attention.value_length"), c->head_dim);
    u32(kv, K("expert_feed_forward_length"), c->expert_ff);
    u32(kv, K("expert_shared_feed_forward_length"), c->shared_ff);
    if (is_mtp)
        u32(kv, K("nextn_predict_layers"), c->mtp_layers);
    u32(kv, K("ssm.conv_kernel"), c->conv_kernel);
    u32(kv, K("ssm.state_size"), c->lin_k_dim);
    u32(kv, K("ssm.group_count"), c->lin_k_heads);
    u32(kv, K("ssm.time_step_rank"), c->lin_v_heads);
    u32(kv, K("ssm.inner_size"), c->lin_v_dim * c->lin_v_heads);
    pn_gguf_kv_add_arr(kv, K("attention.recurrent_layers"), GGUF_TYPE_BOOL, rec, (uint64_t)n_all);
    u32(kv, K("full_attention_interval"), c->interval);
    u32(kv, K("rope.dimension_count"), c->rope_dim);
    u32(kv, K("hyper_connection.count"), c->hc_count);
    u32(kv, K("hyper_connection.low_rank"), c->hc_lowrank);
    u32(kv, K("attention.indexer.head_count"), c->idx_heads);
    u32(kv, K("attention.indexer.key_length"), c->idx_dim);
    u32(kv, K("attention.indexer.top_k"), c->idx_budget);
    pn_gguf_kv_add_arr(kv, K("attention.compress_ratios"), GGUF_TYPE_INT32, cr, (uint64_t)n_all);
    if (is_mtp || c->ple_layer < 0)
        return kv->failed ? -1 : 0;
    const int32_t ple_layer = c->ple_layer;
    pn_gguf_kv_add_arr(kv, K("ple.layers"), GGUF_TYPE_INT32, &ple_layer, 1);
    u32(kv, K("ple.ngram_size"), c->ngram);
    u32(kv, K("ple.heads_per_ngram"), c->heads_per_ngram);
    u32(kv, K("ple.conv_kernel"), c->ple_conv);
    u32(kv, K("ple.eos_token_id"), c->eos);
    if (c->image_token >= 0)
        u32(kv, K("ple.image_token_id"), c->image_token);
    u32(kv, K("embedding_length_per_layer_input"),
        c->n_embd / ((c->ngram - 1) * c->heads_per_ngram));
    return ple_consts(m, kv) == 0 && !kv->failed ? 0 : -1;
}

/* An added token shaped like "<|...|>" is a control token even when not marked special. */
static int looks_special(const char *t) {
    const size_t n = t ? strlen(t) : 0;
    return n >= 4 && strncmp(t, "<|", 2) == 0 && strcmp(t + n - 2, "|>") == 0;
}

/* Text-mode line endings: CRLF and lone CR become LF (as a text-mode read of the file). */
static void normalize_newlines(char *s) {
    char *w = s;
    for (const char *r = s; *r; r++) {
        if (*r == '\r') {
            *w++ = '\n';
            if (r[1] == '\n')
                r++;
        } else {
            *w++ = *r;
        }
    }
    *w = 0;
}

/* tokens / types padded to the config vocab; the strings are owned by the parsed tree or
 * by pads[] */
static int vocab_arrays(const q4c_model *m, const jr_value *tj, const char **tok, int32_t *type,
                        char **pads) {
    const jr_value *vocab = jr_object_get(jr_object_get(tj, "model"), "vocab");
    const jr_value *added = jr_object_get(tj, "added_tokens");
    const int n = m->cfg.vocab;
    for (int i = 0; i < jr_object_member_count(vocab); i++) {
        const int id = (int)jr_as_number(jr_object_value_at(vocab, i), -1);
        if (id < 0 || id >= n)
            return -1;
        tok[id] = jr_object_key_at(vocab, i);
        type[id] = 1;
    }
    for (int i = 0; i < jr_array_len(added); i++) {
        const jr_value *a = jr_array_get(added, i);
        const int id = (int)jr_as_number(jr_object_get(a, "id"), -1);
        if (id < 0 || id >= n)
            return -1;
        tok[id] = jr_as_string(jr_object_get(a, "content"));
        type[id] = jr_as_bool(jr_object_get(a, "special"), false) || looks_special(tok[id]) ? 3 : 4;
    }
    for (int id = 0; id < n; id++) {
        if (tok[id])
            continue;
        char buf[32];
        snprintf(buf, sizeof(buf), "[PAD%d]", id);
        pads[id] = strdup(buf);
        if (!pads[id])
            return -1;
        tok[id] = pads[id];
        type[id] = 5;
    }
    return 0;
}

/* id of tokenizer_config.json's `key` token string, or -1 */
static int special_id(const q4c_model *m, const char *key, const char **tok, int n) {
    char *txt = q4c_read_file(m, "tokenizer-compat/tokenizer_config.json", NULL);
    jr_value *tc = txt ? jr_parse(txt) : NULL;
    const char *want = jr_as_string(jr_object_get(tc, key));
    int id = -1;
    for (int i = 0; want && i < n && id < 0; i++)
        if (strcmp(tok[i], want) == 0)
            id = i;
    jr_free(tc);
    free(txt);
    return id;
}

static int tokenizer(const q4c_model *m, ft_gguf_kv_buffer *kv) {
    const int n = m->cfg.vocab;
    int eos_id = -1, pad_id = -1;
    char *txt = q4c_read_file(m, "tokenizer-compat/tokenizer.json", NULL);
    char *tmpl = q4c_read_file(m, "tokenizer-compat/chat_template.jinja", NULL);
    jr_value *tj = txt ? jr_parse(txt) : NULL;
    const char **tok = calloc((size_t)n, sizeof(*tok));
    char **pads = calloc((size_t)n, sizeof(*pads));
    int32_t *type = calloc((size_t)n, sizeof(*type));
    const jr_value *merges = jr_object_get(jr_object_get(tj, "model"), "merges");
    const int nm = jr_array_len(merges);
    const char **mg = calloc((size_t)nm + 1, sizeof(*mg));
    int rc = -1;
    if (!tj || !tok || !pads || !type || !mg || vocab_arrays(m, tj, tok, type, pads) != 0) {
        fprintf(stderr, "qwen4exp_convert: cannot read tokenizer-compat/tokenizer.json\n");
        goto out;
    }
    for (int i = 0; i < nm; i++)
        if (!(mg[i] = jr_as_string(jr_array_get(merges, i))))
            goto out;   /* only the "a b" string form is written by the published tokenizer */
    ft_gguf_kv_add_string(kv, "tokenizer.ggml.model", "gpt2");
    ft_gguf_kv_add_string(kv, "tokenizer.ggml.pre",
                          jr_as_bool(jr_object_get(jr_object_get(tj, "model"), "ignore_merges"), false)
                              ? "qwen4" : "qwen35");
    pn_gguf_kv_add_arr_str(kv, "tokenizer.ggml.tokens", tok, (uint64_t)n);
    pn_gguf_kv_add_arr(kv, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, type, (uint64_t)n);
    pn_gguf_kv_add_arr_str(kv, "tokenizer.ggml.merges", mg, (uint64_t)nm);
    eos_id = special_id(m, "eos_token", tok, n);
    pad_id = special_id(m, "pad_token", tok, n);
    rc = eos_id >= 0 && pad_id >= 0 ? 0 : -1;
    if (rc)
        fprintf(stderr, "qwen4exp_convert: tokenizer_config eos_token / pad_token not in the vocab\n");
out:
    for (int id = 0; pads && id < n; id++)
        free(pads[id]);
    free(pads);
    free((void *)tok);
    free((void *)mg);
    free(type);
    jr_free(tj);
    free(txt);
    if (rc == 0) {
        /* eos / pad from tokenizer_config.json; no bos or eos is added */
        u32(kv, "tokenizer.ggml.eos_token_id", eos_id);
        u32(kv, "tokenizer.ggml.padding_token_id", pad_id);
        pn_gguf_kv_add_bool(kv, "tokenizer.ggml.add_bos_token", false);
        pn_gguf_kv_add_bool(kv, "tokenizer.ggml.add_eos_token", false);
        pn_gguf_kv_add_bool(kv, "tokenizer.ggml.clean_spaces", false);
        if (tmpl) {
            normalize_newlines(tmpl);
            ft_gguf_kv_add_string(kv, "tokenizer.chat_template", tmpl);
        }
    }
    free(tmpl);
    return rc == 0 && !kv->failed ? 0 : -1;
}

static void general(const q4c_model *m, pn_q4conv_mode mode, ft_gguf_kv_buffer *kv) {
    const int32_t top_k = m->cfg.gen_top_k;
    ft_gguf_kv_add_string(kv, "general.architecture", "qwen4exp");
    ft_gguf_kv_add_string(kv, "general.type", "model");
    pn_gguf_kv_add_scalar(kv, "general.sampling.top_k", GGUF_TYPE_INT32, &top_k);
    ft_gguf_kv_add_f32(kv, "general.sampling.top_p", m->cfg.gen_top_p);
    ft_gguf_kv_add_f32(kv, "general.sampling.temp", m->cfg.gen_temp);
    ft_gguf_kv_add_string(kv, "general.name", "Qwen4 35B A3B");
    ft_gguf_kv_add_u32(kv, "general.quantization_version", 2);
    ft_gguf_kv_add_u32(kv, "general.file_type", mode == PN_Q4CONV_BF16 ? 32 : 7);
}

int q4c_metadata(const q4c_model *m, pn_q4conv_mode mode, int kind, ft_gguf_kv_buffer *kv) {
    if (kind == 1)
        return 0;   /* the engram shard carries only the split keys (the driver adds them) */
    general(m, mode, kv);
    if (hparams(m, kind == 2, kv) != 0 || tokenizer(m, kv) != 0)
        return -1;
    return kv->failed ? -1 : 0;
}
