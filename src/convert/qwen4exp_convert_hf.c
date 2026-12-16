/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_convert_hf.c
 * @brief  Qwen4 converter input: config.json, generation_config.json, the shard index and
 *         the mmapped safetensors shards.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "qwen4exp_convert_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../serve/json_reader.h"

char *q4c_read_file(const q4c_model *m, const char *rel, long *len) {
    char path[1400];
    snprintf(path, sizeof(path), "%s/%s", m->dir, rel);
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = n >= 0 ? malloc((size_t)n + 1) : NULL;
    if (buf && fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf);
        buf = NULL;
    }
    fclose(f);
    if (buf) {
        buf[n] = 0;
        if (len)
            *len = n;
    }
    return buf;
}

static jr_value *parse_file(const q4c_model *m, const char *rel) {
    char *txt = q4c_read_file(m, rel, NULL);
    jr_value *v = txt ? jr_parse(txt) : NULL;
    free(txt);
    if (!v)
        fprintf(stderr, "qwen4exp_convert: cannot read %s/%s\n", m->dir, rel);
    return v;
}

static int num(const jr_value *o, const char *key, int *out) {
    const jr_value *v = jr_object_get(o, key);
    if (jr_kind(v) != JR_NUMBER) {
        fprintf(stderr, "qwen4exp_convert: config lacks %s\n", key);
        return -1;
    }
    *out = (int)jr_as_number(v, 0);
    return 0;
}

static int read_text_config(q4c_config *c, const jr_value *root) {
    const jr_value *t = jr_object_get(root, "text_config");
    if (!t)
        t = root;
    double partial = jr_as_number(jr_object_get(t, "partial_rotary_factor"), 0.25);
    const jr_value *rp = jr_object_get(t, "rope_parameters");
    if (num(t, "num_hidden_layers", &c->n_layer) || num(t, "hidden_size", &c->n_embd) ||
        num(t, "num_attention_heads", &c->n_head) || num(t, "num_key_value_heads", &c->n_head_kv) ||
        num(t, "head_dim", &c->head_dim) || num(t, "max_position_embeddings", &c->ctx) ||
        num(t, "num_experts", &c->n_expert) || num(t, "num_experts_per_tok", &c->n_expert_used) ||
        num(t, "moe_intermediate_size", &c->expert_ff) ||
        num(t, "shared_expert_intermediate_size", &c->shared_ff) ||
        num(t, "linear_num_key_heads", &c->lin_k_heads) ||
        num(t, "linear_num_value_heads", &c->lin_v_heads) ||
        num(t, "linear_key_head_dim", &c->lin_k_dim) || num(t, "linear_value_head_dim", &c->lin_v_dim) ||
        num(t, "linear_conv_kernel_dim", &c->conv_kernel) ||
        num(t, "full_attention_interval", &c->interval) || num(t, "hc_count", &c->hc_count) ||
        num(t, "hc_lowrank", &c->hc_lowrank) || num(t, "indexer_n_heads", &c->idx_heads) ||
        num(t, "indexer_head_dim", &c->idx_dim) || num(t, "indexer_budget", &c->idx_budget) ||
        num(t, "indexer_compress_ratio", &c->idx_ratio) || num(t, "ngram_size", &c->ngram) ||
        num(t, "heads_per_ngram", &c->heads_per_ngram) ||
        num(t, "ple_conv_kernel_size", &c->ple_conv) || num(t, "split_ngram_parts", &c->split_parts) ||
        num(t, "vocab_size", &c->vocab) || num(t, "eos_token_id", &c->eos))
        return -1;
    c->mtp_layers = (int)jr_as_number(jr_object_get(t, "mtp_num_hidden_layers"), 0);
    c->image_token = (int)jr_as_number(jr_object_get(root, "image_token_id"), -1);
    c->eps = (float)jr_as_number(jr_object_get(t, "rms_norm_eps"), 1e-6);
    c->rope_theta = (float)jr_as_number(jr_object_get(rp, "rope_theta"), 1e7);
    c->rope_dim = (int)((double)c->head_dim * jr_as_number(jr_object_get(rp, "partial_rotary_factor"),
                                                           partial));
    const jr_value *sec = jr_object_get(rp, "mrope_section");
    for (int i = 0; i < 3; i++)
        c->rope_sections[i] = (int)jr_as_number(jr_array_get(sec, i), 0);
    const jr_value *ple = jr_object_get(t, "ple_layer_ids");
    c->ple_layer = jr_array_len(ple) > 0 ? (int)jr_as_number(jr_array_get(ple, 0), 0) - 1 : -1;
    const jr_value *lt = jr_object_get(t, "layer_types");
    if (c->n_layer > Q4C_MAX_LAYERS || jr_array_len(lt) != c->n_layer) {
        fprintf(stderr, "qwen4exp_convert: layer_types has %d entries for %d layers\n",
                jr_array_len(lt), c->n_layer);
        return -1;
    }
    for (int i = 0; i < c->n_layer; i++) {
        const char *s = jr_as_string(jr_array_get(lt, i));
        c->is_linear[i] = s && strcmp(s, "linear_attention") == 0;
    }
    return 0;
}

static int read_generation(q4c_model *m) {
    jr_value *g = parse_file(m, "generation_config.json");
    if (!g)
        return -1;
    m->cfg.gen_top_k = (int)jr_as_number(jr_object_get(g, "top_k"), 20);
    m->cfg.gen_top_p = (float)jr_as_number(jr_object_get(g, "top_p"), 0.95);
    m->cfg.gen_temp = (float)jr_as_number(jr_object_get(g, "temperature"), 1.0);
    jr_free(g);
    return 0;
}

static int shard_index(q4c_model *m, const char *name) {
    for (int i = 0; i < m->n_shards; i++)
        if (strcmp(m->shard_names[i], name) == 0)
            return i;
    m->shard_names[m->n_shards] = strdup(name);
    return m->shard_names[m->n_shards] ? m->n_shards++ : -1;
}

static int read_index(q4c_model *m) {
    jr_value *idx = parse_file(m, "model.safetensors.index.json");
    const jr_value *wm = idx ? jr_object_get(idx, "weight_map") : NULL;
    const int n = jr_object_member_count(wm);
    int rc = -1;
    m->names = calloc((size_t)n + 1, sizeof(char *));
    m->shard_of = calloc((size_t)n + 1, sizeof(int));
    m->shard_names = calloc((size_t)n + 1, sizeof(char *));
    if (!wm || !m->names || !m->shard_of || !m->shard_names)
        goto out;
    for (int i = 0; i < n; i++) {
        m->names[i] = strdup(jr_object_key_at(wm, i));
        m->shard_of[i] = shard_index(m, jr_as_string(jr_object_value_at(wm, i)));
        if (!m->names[i] || m->shard_of[i] < 0)
            goto out;
        m->n_names++;
    }
    /* shards are mmapped on first use (q4c_tensor) */
    m->shards = calloc((size_t)m->n_shards, sizeof(fs_file *));
    rc = m->shards ? 0 : -1;
out:
    jr_free(idx);
    return rc;
}

int q4c_model_open(q4c_model *m, const char *dir) {
    memset(m, 0, sizeof(*m));
    snprintf(m->dir, sizeof(m->dir), "%s", dir);
    jr_value *cfg = parse_file(m, "config.json");
    int rc = cfg ? read_text_config(&m->cfg, cfg) : -1;
    jr_free(cfg);
    if (rc == 0)
        rc = read_generation(m);
    if (rc == 0)
        rc = read_index(m);
    if (rc != 0)
        q4c_model_close(m);
    return rc;
}

void q4c_model_close(q4c_model *m) {
    for (int s = 0; m->shards && s < m->n_shards; s++)
        if (m->shards[s])
            fs_close(m->shards[s]);
    for (int i = 0; i < m->n_names; i++)
        free(m->names[i]);
    for (int s = 0; m->shard_names && s < m->n_shards; s++)
        free(m->shard_names[s]);
    free(m->shards);
    free(m->names);
    free(m->shard_of);
    free(m->shard_names);
    memset(m, 0, sizeof(*m));
}

const void *q4c_tensor(const q4c_model *m, const char *name, fs_tensor_info **info) {
    *info = NULL;
    for (int i = 0; i < m->n_names; i++) {
        if (strcmp(m->names[i], name) != 0)
            continue;
        const int sh = m->shard_of[i];
        if (!m->shards[sh]) {
            char path[1400];
            snprintf(path, sizeof(path), "%s/%s", m->dir, m->shard_names[sh]);
            m->shards[sh] = fs_open(path);
            if (!m->shards[sh]) {
                fprintf(stderr, "qwen4exp_convert: cannot open %s\n", path);
                return NULL;
            }
        }
        fs_file *f = m->shards[sh];
        *info = fs_get_info(f, name);
        return *info ? fs_get_data(f, name) : NULL;
    }
    fprintf(stderr, "qwen4exp_convert: tensor %s not in the checkpoint\n", name);
    return NULL;
}
