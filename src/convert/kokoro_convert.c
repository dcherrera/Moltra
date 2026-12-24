/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   kokoro_convert.c
 * @brief  Kokoro-82M (HF layout) -> one GGUF, arch "kokoro": every tensor of kokoro-v1_0.pth as
 *         stored (F32; the "module." wrapper segment dropped; weight-norm g / v pairs kept for
 *         the loader to fold), the voice packs as voice.<id> [510, 256], config.json verbatim
 *         plus the phoneme vocabulary, the misaki lexicons as sorted word / pronunciation
 *         arrays (grow_dictionary case variants added), and provenance: repo, revision and the
 *         sha256 of every source file.
 *
 * Lexicon values that are POS tables ({"DEFAULT": "...", "NOUN": null}) are stored as
 * "DEFAULT=...|NOUN=" (null -> empty).
 *
 * @status None
 * @issues - grow_dictionary capitalisation handles ASCII first letters only (misaki uses
 *           Python's Unicode capitalize); the census counts what that leaves out.
 * @todo   None
 */
#include "kokoro_convert.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf.h"
#include "../formats/gguf_kv_write.h"
#include "../serve/json_reader.h"
#include "torch_zip.h"
#include "tt/convert/ft_gguf_write.h"
#include "tt/convert/ft_sha256.h"

#define KOKORO_MAX_VOICES 128
#define KOKORO_MAX_TENSORS 1024

static const char *LEXICONS[] = { "us_gold", "us_silver", "gb_gold", "gb_silver" };

typedef struct {
    char *word, *pron;
} lex_entry;

static char *read_file(const char *path, size_t *len_out)
{
    FILE *fp = fopen(path, "rb");
    char *buf = NULL;
    long len;

    if (!fp)
        return NULL;
    if (fseek(fp, 0, SEEK_END) == 0 && (len = ftell(fp)) >= 0 && fseek(fp, 0, SEEK_SET) == 0 &&
        (buf = malloc((size_t)len + 1)) != NULL) {
        if (fread(buf, 1, (size_t)len, fp) != (size_t)len) {
            free(buf);
            buf = NULL;
        } else {
            buf[len] = 0;
            if (len_out)
                *len_out = (size_t)len;
        }
    }
    fclose(fp);
    return buf;
}

static int sha256_file_hex(const char *path, char hex[65])
{
    size_t len;
    char *data = read_file(path, &len);
    unsigned char digest[FT_SHA256_BYTES];

    if (!data)
        return -1;
    ft_sha256(data, len, digest);
    ft_sha256_hex(digest, hex);
    free(data);
    return 0;
}

static int cmp_str(const void *a, const void *b)
{
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static int cmp_lex(const void *a, const void *b)
{
    return strcmp(((const lex_entry *)a)->word, ((const lex_entry *)b)->word);
}

/* Value of a lexicon entry: the string, or "POS=pron|POS=pron" for a POS table. */
static char *lex_value(const jr_value *v)
{
    char *out;
    size_t cap = 16, len = 0;

    if (jr_kind(v) == JR_STRING)
        return strdup(jr_as_string(v));
    if (jr_kind(v) != JR_OBJECT)
        return strdup("");
    for (int i = 0; i < jr_object_member_count(v); i++) {
        const char *p = jr_as_string(jr_object_value_at(v, i));
        cap += strlen(jr_object_key_at(v, i)) + (p ? strlen(p) : 0) + 2;
    }
    out = malloc(cap);
    if (!out)
        return NULL;
    out[0] = 0;
    for (int i = 0; i < jr_object_member_count(v); i++) {
        const char *p = jr_as_string(jr_object_value_at(v, i));
        len += (size_t)snprintf(out + len, cap - len, "%s%s=%s", i ? "|" : "", jr_object_key_at(v, i),
                                p ? p : "");
    }
    return out;
}

static int is_lower_ascii_word(const char *w)
{
    for (const char *p = w; *p; p++)
        if (*p >= 'A' && *p <= 'Z')
            return 0;
    return 1;
}

/* Python str.capitalize for ASCII: first upper, rest lower. NULL when the first byte is not
 * an ASCII letter. */
static char *capitalized(const char *w)
{
    char *c;

    if (!(w[0] >= 'a' && w[0] <= 'z') && !(w[0] >= 'A' && w[0] <= 'Z'))
        return NULL;
    c = strdup(w);
    if (!c)
        return NULL;
    c[0] = (char)(c[0] >= 'a' ? c[0] - 32 : c[0]);
    for (char *p = c + 1; *p; p++)
        if (*p >= 'A' && *p <= 'Z')
            *p = (char)(*p + 32);
    return c;
}

/* misaki grow_dictionary: lower-case words gain a Capitalised copy, Capitalised words a
 * lower-case copy, unless the dictionary already has that spelling(original entries win). A lower-case source and a Capitalised one never produce the same new
 * spelling, so the added entries need no duplicate check among themselves. */
static size_t grow_dictionary(lex_entry **entries, size_t n)
{
    lex_entry *e = *entries;
    size_t total = n, cap = n * 2 + 1;
    lex_entry *grown = realloc(e, sizeof(lex_entry) * cap);

    if (!grown)
        return n;
    e = grown;
    qsort(e, n, sizeof(lex_entry), cmp_lex);
    for (size_t i = 0; i < n; i++) {
        const char *k = e[i].word;
        char *cap_k = NULL, *add = NULL;

        if (strlen(k) < 2)
            continue;
        cap_k = capitalized(k);
        if (!cap_k)
            continue;
        if (is_lower_ascii_word(k) && strcmp(k, cap_k) != 0) {
            add = cap_k;
            cap_k = NULL;
        } else if (strcmp(k, cap_k) == 0) {
            add = strdup(k);
            for (char *p = add; add && *p; p++)
                if (*p >= 'A' && *p <= 'Z')
                    *p = (char)(*p + 32);
        }
        free(cap_k);
        if (add) {
            lex_entry key = { add, NULL };
            if (!bsearch(&key, e, n, sizeof(lex_entry), cmp_lex)) {
                e[total].word = add;
                e[total].pron = strdup(e[i].pron);
                total++;
            } else {
                free(add);
            }
        }
    }
    qsort(e, total, sizeof(lex_entry), cmp_lex);
    *entries = e;
    return total;
}

static int add_lexicon(ft_gguf_kv_buffer *kv, const char *misaki_dir, const char *name,
                       kokoro_convert_report *rep, char *err, size_t cap)
{
    char path[1024], key[128];
    jr_value *root;
    char *text;
    lex_entry *e;
    const char **words, **prons;
    size_t n, total;

    snprintf(path, sizeof(path), "%s/%s.json", misaki_dir, name);
    text = read_file(path, NULL);
    if (!text)
        return snprintf(err, cap, "cannot read %s", path), -1;
    root = jr_parse(text);
    free(text);
    if (!root || jr_kind(root) != JR_OBJECT) {
        jr_free(root);
        return snprintf(err, cap, "%s is not a JSON object", path), -1;
    }
    n = (size_t)jr_object_member_count(root);
    e = calloc(n + 1, sizeof(lex_entry));
    for (size_t i = 0; e && i < n; i++) {
        const jr_value *v = jr_object_value_at(root, (int)i);
        e[i].word = strdup(jr_object_key_at(root, (int)i));
        e[i].pron = lex_value(v);
        if (jr_kind(v) == JR_OBJECT)
            rep->heteronyms++;
    }
    jr_free(root);
    if (!e)
        return snprintf(err, cap, "out of memory"), -1;
    total = grow_dictionary(&e, n);
    words = malloc(sizeof(char *) * total);
    prons = malloc(sizeof(char *) * total);
    for (size_t i = 0; words && prons && i < total; i++) {
        words[i] = e[i].word;
        prons[i] = e[i].pron ? e[i].pron : "";
    }
    snprintf(key, sizeof(key), "g2p.%s.words", name);
    pn_gguf_kv_add_arr_str(kv, key, words, total);
    snprintf(key, sizeof(key), "g2p.%s.prons", name);
    pn_gguf_kv_add_arr_str(kv, key, prons, total);
    rep->lexicon_entries += total;
    rep->lexicon_grown += total - n;
    for (size_t i = 0; i < total; i++) {
        free(e[i].word);
        free(e[i].pron);
    }
    free(e);
    free(words);
    free(prons);
    return 0;
}

static int add_vocab(ft_gguf_kv_buffer *kv, const jr_value *config, char *err, size_t cap)
{
    const jr_value *vocab = jr_object_get(config, "vocab");
    int n = vocab ? jr_object_member_count(vocab) : 0;
    const char **symbols = malloc(sizeof(char *) * (size_t)(n + 1));
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)(n + 1));

    if (!vocab || n <= 0 || !symbols || !ids) {
        free(symbols);
        free(ids);
        return snprintf(err, cap, "config.json has no vocab"), -1;
    }
    for (int i = 0; i < n; i++) {
        symbols[i] = jr_object_key_at(vocab, i);
        ids[i] = (int32_t)jr_as_number(jr_object_value_at(vocab, i), -1);
    }
    pn_gguf_kv_add_arr_str(kv, "kokoro.vocab.symbols", symbols, (uint64_t)n);
    pn_gguf_kv_add_arr(kv, "kokoro.vocab.ids", GGUF_TYPE_INT32, ids, (uint64_t)n);
    free(symbols);
    free(ids);
    return 0;
}

/* "decoder.module.generator.x" -> "decoder.generator.x" */
static void gguf_name(const char *src, char *dst, size_t cap)
{
    const char *m = strstr(src, ".module.");

    if (m)
        snprintf(dst, cap, "%.*s.%s", (int)(m - src), src, m + 8);
    else
        snprintf(dst, cap, "%s", src);
}

static int add_tensor(ft_gguf_write_tensor *t, uint32_t *count, char **names, const char *name,
                      const pn_tz_tensor *src, int squeeze_middle, char *err, size_t cap)
{
    ft_gguf_write_tensor *o;
    int nd = 0;
    int64_t dims[PN_TZ_MAX_DIMS];

    if (*count >= KOKORO_MAX_TENSORS)
        return snprintf(err, cap, "too many tensors"), -1;
    if (src->dtype != PN_TZ_F32 || !src->contiguous)
        return snprintf(err, cap, "tensor %s is not contiguous f32", src->name), -1;
    for (int d = 0; d < src->ndim; d++)
        if (!(squeeze_middle && src->ndim == 3 && d == 1 && src->shape[d] == 1))
            dims[nd++] = src->shape[d];
    if (nd > 4)
        return snprintf(err, cap, "tensor %s has more than 4 dims", src->name), -1;
    names[*count] = strdup(name);
    o = &t[*count];
    memset(o, 0, sizeof(*o));
    o->name = names[*count];
    o->n_dims = (uint32_t)(nd ? nd : 1);
    o->dims[0] = 1;
    for (int d = 0; d < nd; d++)
        o->dims[d] = (uint64_t)dims[nd - 1 - d]; /* GGUF order: fastest dim first */
    o->ggml_type = GGUF_QUANT_F32;
    o->data = src->data;
    o->byte_count = src->nbytes;
    (*count)++;
    return 0;
}

static int list_voices(const char *dir, char **ids, int *n)
{
    DIR *d = opendir(dir);
    struct dirent *ent;

    *n = 0;
    if (!d)
        return -1;
    while ((ent = readdir(d)) != NULL && *n < KOKORO_MAX_VOICES) {
        size_t len = strlen(ent->d_name);
        if (len > 3 && strcmp(ent->d_name + len - 3, ".pt") == 0)
            ids[(*n)++] = strndup(ent->d_name, len - 3);
    }
    closedir(d);
    qsort(ids, (size_t)*n, sizeof(char *), cmp_str);
    return 0;
}

static int add_provenance(ft_gguf_kv_buffer *kv, const char *hf_dir, const char *misaki_dir,
                          char **voice_ids, int n_voices, char *err, size_t cap)
{
    const char *names[4 + KOKORO_MAX_VOICES + 4];
    char *owned[4 + KOKORO_MAX_VOICES + 4];
    int n = 0, rc = 0;
    char path[1024], hex[65], line[1200];

    snprintf(path, sizeof(path), "%s/config.json", hf_dir);
    owned[n] = strdup(path), n++;
    snprintf(path, sizeof(path), "%s/kokoro-v1_0.pth", hf_dir);
    owned[n] = strdup(path), n++;
    for (int i = 0; i < n_voices; i++) {
        snprintf(path, sizeof(path), "%s/voices/%s.pt", hf_dir, voice_ids[i]);
        owned[n] = strdup(path), n++;
    }
    for (size_t i = 0; i < sizeof(LEXICONS) / sizeof(LEXICONS[0]); i++) {
        snprintf(path, sizeof(path), "%s/%s.json", misaki_dir, LEXICONS[i]);
        owned[n] = strdup(path), n++;
    }
    for (int i = 0; i < n; i++) {
        const char *base = strrchr(owned[i], '/');
        const char *rel = strstr(owned[i], "/voices/") ? strstr(owned[i], "voices/") : (base ? base + 1 : owned[i]);

        if (sha256_file_hex(owned[i], hex) != 0) {
            snprintf(err, cap, "cannot read %s", owned[i]);
            rc = -1;
            break;
        }
        snprintf(line, sizeof(line), "%s %s", hex, rel);
        free(owned[i]);
        owned[i] = strdup(line);
        names[i] = owned[i];
    }
    if (rc == 0)
        pn_gguf_kv_add_arr_str(kv, "general.source.sha256", names, (uint64_t)n);
    for (int i = 0; i < n; i++)
        free(owned[i]);
    return rc;
}

int pn_kokoro_convert(const char *hf_dir, const char *misaki_dir, const char *out_path,
                      const char *revision, kokoro_convert_report *rep, char *err, size_t cap)
{
    ft_gguf_kv_buffer kv = { 0 };
    ft_gguf_write_tensor *tensors = calloc(KOKORO_MAX_TENSORS, sizeof(ft_gguf_write_tensor));
    char **names = calloc(KOKORO_MAX_TENSORS, sizeof(char *)), *voice_ids[KOKORO_MAX_VOICES];
    pn_tz_file *model = NULL, *voices[KOKORO_MAX_VOICES] = { 0 };
    char path[1024], name[300], *config_text = NULL;
    jr_value *config = NULL;
    uint32_t count = 0;
    int n_voices = 0, rc = -1;
    kokoro_convert_report local = { 0 };

    if (!rep)
        rep = &local;
    memset(rep, 0, sizeof(*rep));
    if (!tensors || !names) {
        snprintf(err, cap, "out of memory");
        goto done;
    }
    snprintf(path, sizeof(path), "%s/config.json", hf_dir);
    config_text = read_file(path, NULL);
    config = config_text ? jr_parse(config_text) : NULL;
    if (!config) {
        snprintf(err, cap, "cannot read %s", path);
        goto done;
    }
    ft_gguf_kv_add_string(&kv, "general.architecture", "kokoro");
    ft_gguf_kv_add_string(&kv, "general.name", "Kokoro-82M");
    ft_gguf_kv_add_string(&kv, "general.license", "apache-2.0");
    ft_gguf_kv_add_string(&kv, "general.source.repo", "hexgrad/Kokoro-82M");
    ft_gguf_kv_add_string(&kv, "general.source.revision", revision ? revision : "");
    ft_gguf_kv_add_string(&kv, "kokoro.config_json", config_text);
    ft_gguf_kv_add_u32(&kv, "kokoro.sample_rate", 24000);
    if (add_vocab(&kv, config, err, cap) != 0)
        goto done;

    snprintf(path, sizeof(path), "%s/kokoro-v1_0.pth", hf_dir);
    model = pn_tz_open(path, err, cap);
    if (!model)
        goto done;
    for (size_t i = 0; i < pn_tz_tensor_count(model); i++) {
        const pn_tz_tensor *t = pn_tz_tensor_at(model, i);
        gguf_name(t->name, name, sizeof(name));
        if (add_tensor(tensors, &count, names, name, t, 0, err, cap) != 0)
            goto done;
        rep->params += (uint64_t)t->numel;
    }
    snprintf(path, sizeof(path), "%s/voices", hf_dir);
    if (list_voices(path, voice_ids, &n_voices) != 0 || n_voices == 0) {
        snprintf(err, cap, "no voices in %s", path);
        goto done;
    }
    for (int i = 0; i < n_voices; i++) {
        const pn_tz_tensor *t;

        snprintf(path, sizeof(path), "%s/voices/%s.pt", hf_dir, voice_ids[i]);
        voices[i] = pn_tz_open(path, err, cap);
        if (!voices[i])
            goto done;
        t = pn_tz_find(voices[i], "tensor");
        if (!t || t->ndim != 3 || t->shape[1] != 1) {
            snprintf(err, cap, "voice %s is not a [N, 1, 256] tensor", voice_ids[i]);
            goto done;
        }
        snprintf(name, sizeof(name), "voice.%s", voice_ids[i]);
        if (add_tensor(tensors, &count, names, name, t, 1, err, cap) != 0)
            goto done;
    }
    rep->voices = n_voices;
    pn_gguf_kv_add_arr_str(&kv, "kokoro.voices", (const char *const *)voice_ids, (uint64_t)n_voices);
    for (size_t i = 0; i < sizeof(LEXICONS) / sizeof(LEXICONS[0]); i++)
        if (add_lexicon(&kv, misaki_dir, LEXICONS[i], rep, err, cap) != 0)
            goto done;
    if (add_provenance(&kv, hf_dir, misaki_dir, voice_ids, n_voices, err, cap) != 0)
        goto done;
    if (kv.failed) {
        snprintf(err, cap, "out of memory building metadata");
        goto done;
    }
    if (ft_gguf_write_file(out_path, kv.bytes, kv.used, kv.count, tensors, count, 32) != 0) {
        snprintf(err, cap, "cannot write %s", out_path);
        goto done;
    }
    rep->tensors = (int)count;
    rc = 0;
done:
    for (int i = 0; i < n_voices; i++) {
        pn_tz_close(voices[i]);
        free(voice_ids[i]);
    }
    pn_tz_close(model);
    for (uint32_t i = 0; names && i < count; i++)
        free(names[i]);
    free(names);
    free(tensors);
    jr_free(config);
    free(config_text);
    ft_gguf_kv_free(&kv);
    return rc;
}
