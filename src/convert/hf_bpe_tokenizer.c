/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   hf_bpe_tokenizer.c
 * @brief  Qwen2-style byte-BPE tokenizer folder -> GGUF tokenizer keys (see hf_bpe_tokenizer.h).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "hf_bpe_tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf_kv_write.h"
#include "../serve/json_reader.h"

enum { TOK_NORMAL = 1, TOK_CONTROL = 3, TOK_USER_DEFINED = 4, TOK_UNUSED = 5 };

struct pn_hf_bpe {
    jr_value *vocab, *config, *added, *tmpl_json;
    char *merges_txt, *tmpl;
    const char **tok, **merges;
    int32_t *type;
    char **pads;
    int n, n_merges;
};

static char *read_file(const char *dir, const char *rel)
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
        } else {
            free(buf);
            buf = NULL;
        }
    }
    fclose(f);
    return buf;
}

static jr_value *parse_file(const char *dir, const char *rel)
{
    char *txt = read_file(dir, rel);
    jr_value *v = txt ? jr_parse(txt) : NULL;
    free(txt);
    return v;
}

/* llama.cpp's converter: an added token is CONTROL when marked special or shaped like one. */
static int looks_special(const char *s)
{
    size_t n = strlen(s);
    return (n >= 4 && strncmp(s, "<|", 2) == 0 && strcmp(s + n - 2, "|>") == 0) ||
           (strncmp(s, "<unused", 7) == 0 && n > 7 && s[n - 1] == '>') || strcmp(s, "<pad>") == 0 ||
           strcmp(s, "<mask>") == 0 || strcmp(s, "<2mass>") == 0 || strcmp(s, "[@BOS@]") == 0 ||
           (n >= 8 && strncmp(s, "<\xef\xbd\x9c", 4) == 0 && strcmp(s + n - 4, "\xef\xbd\x9c>") == 0);
}

static int max_id(const jr_value *obj, int keys_are_ids)
{
    int m = -1;
    for (int i = 0; i < jr_object_member_count(obj); i++) {
        int id = keys_are_ids ? atoi(jr_object_key_at(obj, i)) : (int)jr_as_number(jr_object_value_at(obj, i), -1);
        m = id > m ? id : m;
    }
    return m;
}

static int set_token(pn_hf_bpe *t, int id, const char *text, int32_t type)
{
    if (id < 0 || id >= t->n || !text)
        return -1;
    t->tok[id] = text;
    t->type[id] = type;
    return 0;
}

static int fill(pn_hf_bpe *t)
{
    const jr_value *decoder = jr_object_get(t->config, "added_tokens_decoder");
    for (int i = 0; i < jr_object_member_count(t->vocab); i++)
        if (set_token(t, (int)jr_as_number(jr_object_value_at(t->vocab, i), -1), jr_object_key_at(t->vocab, i),
                      TOK_NORMAL) != 0)
            return -1;
    for (int i = 0; i < jr_object_member_count(t->added); i++) {
        const char *text = jr_object_key_at(t->added, i);
        int id = (int)jr_as_number(jr_object_value_at(t->added, i), -1);
        if (set_token(t, id, text, looks_special(text) ? TOK_CONTROL : TOK_USER_DEFINED) != 0)
            return -1;
    }
    for (int i = 0; i < jr_object_member_count(decoder); i++) {
        const jr_value *e = jr_object_value_at(decoder, i);
        const char *text = jr_as_string(jr_object_get(e, "content"));
        int special = jr_as_bool(jr_object_get(e, "special"), false) || (text && looks_special(text));
        if (set_token(t, atoi(jr_object_key_at(decoder, i)), text, special ? TOK_CONTROL : TOK_USER_DEFINED) != 0)
            return -1;
    }
    for (int id = 0; id < t->n; id++) {
        if (t->tok[id])
            continue;
        char buf[32];
        snprintf(buf, sizeof(buf), "[PAD%d]", id);
        if (!(t->pads[id] = strdup(buf)))
            return -1;
        t->tok[id] = t->pads[id];
        t->type[id] = TOK_UNUSED;
    }
    return 0;
}

/* merges.txt: one "a b" per line after the "#version" header; splits merges_txt in place. */
static int split_merges(pn_hf_bpe *t)
{
    int cap = 1024;
    t->merges = malloc((size_t)cap * sizeof(char *));
    for (char *line = t->merges_txt; t->merges && line && *line;) {
        char *next = strchr(line, '\n');
        if (next)
            *next++ = 0;
        size_t len = strlen(line);
        if (len && line[len - 1] == '\r')
            line[len - 1] = 0;
        if (line[0] && strncmp(line, "#version", 8) != 0) {
            if (t->n_merges == cap) {
                const char **grown = realloc(t->merges, (size_t)(cap *= 2) * sizeof(char *));
                if (!grown)
                    return -1;
                t->merges = grown;
            }
            t->merges[t->n_merges++] = line;
        }
        line = next;
    }
    return t->merges ? 0 : -1;
}

pn_hf_bpe *pn_hf_bpe_load(const char *dir, int vocab_size, char *err, size_t err_cap)
{
    pn_hf_bpe *t = calloc(1, sizeof(*t));
    if (!t)
        return NULL;
    t->vocab = parse_file(dir, "vocab.json");
    t->config = parse_file(dir, "tokenizer_config.json");
    t->added = parse_file(dir, "added_tokens.json");
    t->merges_txt = read_file(dir, "merges.txt");
    t->tmpl = read_file(dir, "chat_template.jinja");
    if (!t->tmpl && (t->tmpl_json = parse_file(dir, "chat_template.json")) != NULL) {
        const char *s = jr_as_string(jr_object_get(t->tmpl_json, "chat_template"));
        t->tmpl = s ? strdup(s) : NULL;
    }
    if (!t->vocab || !t->config || !t->merges_txt) {
        snprintf(err, err_cap, "%s: cannot read vocab.json / tokenizer_config.json / merges.txt", dir);
        goto fail;
    }
    int top = max_id(t->vocab, 0), a = max_id(t->added, 0),
        d = max_id(jr_object_get(t->config, "added_tokens_decoder"), 1);
    top = a > top ? a : top;
    top = d > top ? d : top;
    t->n = vocab_size > 0 ? vocab_size : top + 1;
    t->tok = calloc((size_t)t->n, sizeof(*t->tok));
    t->type = calloc((size_t)t->n, sizeof(*t->type));
    t->pads = calloc((size_t)t->n, sizeof(*t->pads));
    if (!t->tok || !t->type || !t->pads || fill(t) != 0 || split_merges(t) != 0) {
        snprintf(err, err_cap, "%s: token ids up to %d do not fit vocab_size %d", dir, top, t->n);
        goto fail;
    }
    return t;
fail:
    pn_hf_bpe_free(t);
    return NULL;
}

int pn_hf_bpe_n_tokens(const pn_hf_bpe *t)
{
    return t->n;
}

int pn_hf_bpe_token_id(const pn_hf_bpe *t, const char *text)
{
    for (int id = t->n - 1; text && id >= 0; id--)
        if (strcmp(t->tok[id], text) == 0)
            return id;
    return -1;
}

/* tokenizer_config's `key`: a string, or an object with "content". */
static const char *config_token(const pn_hf_bpe *t, const char *key)
{
    const jr_value *v = jr_object_get(t->config, key);
    return jr_kind(v) == JR_STRING ? jr_as_string(v) : jr_as_string(jr_object_get(v, "content"));
}

int pn_hf_bpe_write_kv(const pn_hf_bpe *t, ft_gguf_kv_buffer *kv, char *err, size_t err_cap)
{
    int eos = pn_hf_bpe_token_id(t, config_token(t, "eos_token"));
    int pad = pn_hf_bpe_token_id(t, config_token(t, "pad_token"));
    if (eos < 0 || pad < 0) {
        snprintf(err, err_cap, "tokenizer_config eos_token / pad_token not in the vocab");
        return -1;
    }
    ft_gguf_kv_add_string(kv, "tokenizer.ggml.model", "gpt2");
    ft_gguf_kv_add_string(kv, "tokenizer.ggml.pre", "qwen2");
    pn_gguf_kv_add_arr_str(kv, "tokenizer.ggml.tokens", t->tok, (uint64_t)t->n);
    pn_gguf_kv_add_arr(kv, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, t->type, (uint64_t)t->n);
    pn_gguf_kv_add_arr_str(kv, "tokenizer.ggml.merges", t->merges, (uint64_t)t->n_merges);
    ft_gguf_kv_add_u32(kv, "tokenizer.ggml.eos_token_id", (uint32_t)eos);
    ft_gguf_kv_add_u32(kv, "tokenizer.ggml.padding_token_id", (uint32_t)pad);
    pn_gguf_kv_add_bool(kv, "tokenizer.ggml.add_bos_token", false);
    pn_gguf_kv_add_bool(kv, "tokenizer.ggml.add_eos_token", false);
    if (t->tmpl)
        ft_gguf_kv_add_string(kv, "tokenizer.chat_template", t->tmpl);
    return kv->failed ? -1 : 0;
}

void pn_hf_bpe_free(pn_hf_bpe *t)
{
    if (!t)
        return;
    for (int id = 0; t->pads && id < t->n; id++)
        free(t->pads[id]);
    free(t->pads);
    free((void *)t->tok);
    free((void *)t->merges);
    free(t->type);
    free(t->merges_txt);
    free(t->tmpl);
    jr_free(t->vocab);
    jr_free(t->config);
    jr_free(t->added);
    jr_free(t->tmpl_json);
    free(t);
}

int pn_hf_bpe_tokenizer_kv(const char *model_dir, int vocab_size, ft_gguf_kv_buffer *kv, char *err, size_t err_cap)
{
    pn_hf_bpe *t = pn_hf_bpe_load(model_dir, vocab_size, err, err_cap);
    int rc = t ? pn_hf_bpe_write_kv(t, kv, err, err_cap) : -1;
    pn_hf_bpe_free(t);
    return rc;
}
