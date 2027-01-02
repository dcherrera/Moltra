/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   voicechat_convert_hf.c
 * @brief  The VoiceChat converter's sources: both config.json files, tokenizer.json, the mmapped checkpoint
 *         (sorted names), file reads, dotted config lookups and source sha256s.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "voicechat_convert_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tt/convert/ft_sha256.h"

char *vcc_read_file(const char *dir, const char *rel, size_t *len)
{
    char path[1400];
    snprintf(path, sizeof(path), "%s/%s", dir, rel);
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    char *buf = NULL;
    long n = fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
    if (n >= 0 && fseek(f, 0, SEEK_SET) == 0 && (buf = malloc((size_t)n + 1)) != NULL) {
        if (fread(buf, 1, (size_t)n, f) == (size_t)n) {
            buf[n] = 0;
            if (len)
                *len = (size_t)n;
        } else {
            free(buf);
            buf = NULL;
        }
    }
    fclose(f);
    return buf;
}

int vcc_sha256_file(const char *path, char hex[65])
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return -1;
    ft_sha256_ctx c;
    unsigned char d[FT_SHA256_BYTES];
    size_t cap = (size_t)8 << 20, n;
    unsigned char *buf = malloc(cap);
    if (!buf) {
        fclose(f);
        return -1;
    }
    ft_sha256_init(&c);
    while ((n = fread(buf, 1, cap, f)) > 0)
        ft_sha256_update(&c, buf, n);
    int bad = ferror(f);
    fclose(f);
    free(buf);
    ft_sha256_final(&c, d);
    ft_sha256_hex(d, hex);
    return bad ? -1 : 0;
}

const jr_value *vcc_cfg(const jr_value *root, const char *path)
{
    char key[128];
    const jr_value *v = root;
    while (v && path && *path) {
        const char *dot = strchr(path, '.');
        size_t n = dot ? (size_t)(dot - path) : strlen(path);
        if (n >= sizeof(key))
            return NULL;
        memcpy(key, path, n);
        key[n] = 0;
        if (jr_kind(v) == JR_ARRAY && key[0] >= '0' && key[0] <= '9')
            v = jr_array_get(v, atoi(key));
        else
            v = jr_object_get(v, key);
        path = dot ? dot + 1 : NULL;
    }
    return v;
}

static jr_value *parse(const char *dir, const char *rel)
{
    char *txt = vcc_read_file(dir, rel, NULL);
    jr_value *v = txt ? jr_parse(txt) : NULL;
    free(txt);
    if (!v)
        fprintf(stderr, "voicechat_convert: cannot read %s/%s\n", dir, rel);
    return v;
}

static int by_name(const void *a, const void *b)
{
    return strcmp(*(char *const *)a, *(char *const *)b);
}

static int sha(const char *dir, const char *rel, char hex[65])
{
    char path[1400];
    snprintf(path, sizeof(path), "%s/%s", dir, rel);
    if (vcc_sha256_file(path, hex) != 0) {
        fprintf(stderr, "voicechat_convert: cannot read %s\n", path);
        return -1;
    }
    printf("%s  %s\n", hex, path);
    return 0;
}

int vcc_model_open(vcc_model *m, const char *dir, const char *llm_dir)
{
    memset(m, 0, sizeof(*m));
    if (!dir || !llm_dir || strlen(dir) >= sizeof(m->dir) || strlen(llm_dir) >= sizeof(m->llm_dir))
        return -1;
    snprintf(m->dir, sizeof(m->dir), "%s", dir);
    snprintf(m->llm_dir, sizeof(m->llm_dir), "%s", llm_dir);
    char path[1400];
    snprintf(path, sizeof(path), "%s/model.safetensors", dir);
    m->cfg = parse(dir, "config.json");
    m->llm_cfg = parse(llm_dir, "config.json");
    m->tok = parse(llm_dir, "tokenizer.json");
    m->st = fs_open(path);
    if (!m->cfg || !m->llm_cfg || !m->tok || !m->st) {
        if (!m->st)
            fprintf(stderr, "voicechat_convert: cannot open %s\n", path);
        vcc_model_close(m);
        return -1;
    }
    if (sha(dir, "model.safetensors", m->sha_model) || sha(dir, "config.json", m->sha_cfg) ||
        sha(dir, "rnnt_tokenizer/tokenizer.model", m->sha_rnnt) || sha(llm_dir, "config.json", m->sha_llm_cfg) ||
        sha(llm_dir, "tokenizer.json", m->sha_tok)) {
        vcc_model_close(m);
        return -1;
    }
    int count = 0;
    const char **names = fs_tensor_names(m->st, &count);
    m->names = calloc((size_t)(count > 0 ? count : 1), sizeof(char *));
    for (int i = 0; names && m->names && i < count; i++)
        m->names[i] = strdup(names[i]);
    free(names);
    m->n_names = count;
    for (int i = 0; m->names && i < count; i++)
        if (!m->names[i])
            count = -1;
    if (!m->names || count < 0) {
        vcc_model_close(m);
        return -1;
    }
    qsort(m->names, (size_t)m->n_names, sizeof(char *), by_name);
    return 0;
}

void vcc_model_close(vcc_model *m)
{
    if (!m)
        return;
    for (int i = 0; m->names && i < m->n_names; i++)
        free(m->names[i]);
    free(m->names);
    if (m->st)
        fs_close(m->st);
    jr_free(m->cfg);
    jr_free(m->llm_cfg);
    jr_free(m->tok);
    memset(m, 0, sizeof(*m));
}
