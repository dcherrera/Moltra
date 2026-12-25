/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3asr_convert_hf.c
 * @brief  The Qwen3-ASR checkpoint reader: config.json (thinker_config audio + text), the front-end
 *         settings (preprocessor_config.json), the safetensors index and shards (mmapped, sha256).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "qwen3asr_convert_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tt/convert/ft_sha256.h"

#include "../serve/json_reader.h"

char *q3a_read_file(const q3a_model *m, const char *rel)
{
    char path[1400];
    snprintf(path, sizeof(path), "%s/%s", m->dir, rel);
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    char *buf = NULL;
    long n = fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
    if (n >= 0 && fseek(f, 0, SEEK_SET) == 0 && (buf = malloc((size_t)n + 1)) != NULL) {
        if (fread(buf, 1, (size_t)n, f) == (size_t)n) {
            buf[n] = 0;
        } else {
            free(buf);
            buf = NULL;
        }
    }
    fclose(f);
    return buf;
}

static jr_value *parse_file(const q3a_model *m, const char *rel)
{
    char *txt = q3a_read_file(m, rel);
    jr_value *v = txt ? jr_parse(txt) : NULL;
    free(txt);
    if (!v)
        fprintf(stderr, "qwen3asr_convert: cannot read %s/%s\n", m->dir, rel);
    return v;
}

static int num(const jr_value *o, const char *key, int *out)
{
    const jr_value *v = jr_object_get(o, key);
    if (jr_kind(v) != JR_NUMBER) {
        fprintf(stderr, "qwen3asr_convert: config lacks %s\n", key);
        return -1;
    }
    *out = (int)jr_as_number(v, 0);
    return 0;
}

static int read_config(q3a_config *c, const jr_value *root)
{
    const jr_value *th = jr_object_get(root, "thinker_config");
    const jr_value *a = jr_object_get(th, "audio_config"), *t = jr_object_get(th, "text_config");
    if (!a || !t) {
        fprintf(stderr, "qwen3asr_convert: config.json lacks thinker_config.audio_config / text_config\n");
        return -1;
    }
    if (num(a, "num_mel_bins", &c->a_mels) || num(a, "d_model", &c->a_d) || num(a, "encoder_layers", &c->a_layers) ||
        num(a, "encoder_attention_heads", &c->a_heads) || num(a, "encoder_ffn_dim", &c->a_ffn) ||
        num(a, "output_dim", &c->a_out) || num(a, "downsample_hidden_size", &c->a_conv) ||
        num(a, "n_window", &c->a_window) || num(a, "n_window_infer", &c->a_window_infer) ||
        num(a, "max_source_positions", &c->a_max_pos) || num(t, "num_hidden_layers", &c->t_layers) ||
        num(t, "hidden_size", &c->t_d) || num(t, "num_attention_heads", &c->t_heads) ||
        num(t, "num_key_value_heads", &c->t_kv_heads) || num(t, "head_dim", &c->t_head_dim) ||
        num(t, "intermediate_size", &c->t_ffn) || num(t, "vocab_size", &c->t_vocab) ||
        num(t, "max_position_embeddings", &c->t_ctx) || num(th, "audio_start_token_id", &c->tok_audio_start) ||
        num(th, "audio_end_token_id", &c->tok_audio_end) || num(th, "audio_token_id", &c->tok_audio_pad))
        return -1;
    c->t_eps = (float)jr_as_number(jr_object_get(t, "rms_norm_eps"), 1e-6);
    c->t_rope_theta = (float)jr_as_number(jr_object_get(t, "rope_theta"), 1e6);
    const jr_value *sec = jr_object_get(jr_object_get(t, "rope_scaling"), "mrope_section");
    for (int i = 0; i < 3; i++)
        c->mrope[i] = (int)jr_as_number(jr_array_get(sec, i), 0);
    return 0;
}

static int read_frontend(q3a_model *m)
{
    jr_value *p = parse_file(m, "preprocessor_config.json");
    if (!p)
        return -1;
    int rc = num(p, "n_fft", &m->cfg.fe_n_fft) || num(p, "hop_length", &m->cfg.fe_hop) ? -1 : 0;
    m->cfg.fe_rate = (int)jr_as_number(jr_object_get(p, "sampling_rate"), 16000);
    jr_free(p);
    return rc;
}

int q3a_sha256_file(const char *path, char hex[65])
{
    FILE *f = fopen(path, "rb");
    unsigned char *buf = malloc((size_t)8 << 20);
    if (!f || !buf) {
        if (f)
            fclose(f);
        free(buf);
        return -1;
    }
    ft_sha256_ctx ctx;
    unsigned char dig[FT_SHA256_BYTES];
    size_t n;
    ft_sha256_init(&ctx);
    while ((n = fread(buf, 1, (size_t)8 << 20, f)) > 0)
        ft_sha256_update(&ctx, buf, n);
    int rc = ferror(f) ? -1 : 0;
    ft_sha256_final(&ctx, dig);
    ft_sha256_hex(dig, hex);
    free(buf);
    fclose(f);
    return rc;
}

static int shard_index(q3a_model *m, const char *name)
{
    for (int i = 0; i < m->n_shards; i++)
        if (strcmp(m->shard_names[i], name) == 0)
            return i;
    if (m->n_shards == Q3A_MAX_SHARDS || !(m->shard_names[m->n_shards] = strdup(name)))
        return -1;
    return m->n_shards++;
}

static int by_name(const void *a, const void *b)
{
    return strcmp(*(char *const *)a, *(char *const *)b);
}

static int open_shards(q3a_model *m)
{
    for (int s = 0; s < m->n_shards; s++) {
        char path[1400];
        snprintf(path, sizeof(path), "%s/%s", m->dir, m->shard_names[s]);
        m->shards[s] = fs_open(path);
        if (!m->shards[s] || q3a_sha256_file(path, m->shard_sha[s]) != 0) {
            fprintf(stderr, "qwen3asr_convert: cannot open %s\n", path);
            return -1;
        }
        printf("%s  %s\n", m->shard_sha[s], path);
    }
    return 0;
}

static int read_index(q3a_model *m)
{
    jr_value *idx = parse_file(m, "model.safetensors.index.json");
    const jr_value *wm = idx ? jr_object_get(idx, "weight_map") : NULL;
    const int n = jr_object_member_count(wm);
    int rc = -1;
    m->names = calloc((size_t)n + 1, sizeof(char *));
    m->shard_of = calloc((size_t)n + 1, sizeof(int));
    if (!wm || n < 1 || !m->names || !m->shard_of)
        goto out;
    for (int i = 0; i < n; i++) {
        if (!(m->names[i] = strdup(jr_object_key_at(wm, i))))
            goto out;
        m->n_names++;
        if (shard_index(m, jr_as_string(jr_object_value_at(wm, i))) < 0)
            goto out;
    }
    qsort(m->names, (size_t)n, sizeof(char *), by_name);
    for (int i = 0; i < n; i++)
        m->shard_of[i] = shard_index(m, jr_as_string(jr_object_get(wm, m->names[i])));
    rc = open_shards(m);
out:
    jr_free(idx);
    return rc;
}

int q3a_model_open(q3a_model *m, const char *dir)
{
    memset(m, 0, sizeof(*m));
    snprintf(m->dir, sizeof(m->dir), "%s", dir);
    jr_value *cfg = parse_file(m, "config.json");
    int rc = cfg ? read_config(&m->cfg, cfg) : -1;
    jr_free(cfg);
    if (rc == 0)
        rc = read_frontend(m);
    if (rc == 0)
        rc = read_index(m);
    if (rc != 0)
        q3a_model_close(m);
    return rc;
}

void q3a_model_close(q3a_model *m)
{
    for (int s = 0; s < m->n_shards; s++) {
        if (m->shards[s])
            fs_close(m->shards[s]);
        free(m->shard_names[s]);
    }
    for (int i = 0; i < m->n_names; i++)
        free(m->names[i]);
    free(m->names);
    free(m->shard_of);
    memset(m, 0, sizeof(*m));
}

const void *q3a_tensor(const q3a_model *m, const char *name, fs_tensor_info **info)
{
    *info = NULL;
    for (int i = 0; i < m->n_names; i++) {
        if (strcmp(m->names[i], name) != 0)
            continue;
        fs_file *f = m->shards[m->shard_of[i]];
        *info = fs_get_info(f, name);
        return *info ? fs_get_data(f, name) : NULL;
    }
    return NULL;
}
