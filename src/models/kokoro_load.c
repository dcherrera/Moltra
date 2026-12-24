/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   kokoro_load.c
 * @brief  Kokoro GGUF loader (plain GGUF or a kept .ingot): every tensor uploaded to the op
 *         table's backend in PyTorch shape order, weight-norm pairs folded once (w = g * v /
 *         |v|, norm over all dims but the first, in double), voice packs kept on the host, the
 *         phoneme vocabulary as a sorted code point -> id table; shape checks on the layers
 *         the forward reads.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "kokoro_internal.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf.h"
#include "../formats/gguf_ingot.h"
#include "gguf_strings.h"

static int utf8_decode(const char *s, uint32_t *cp)
{
    const unsigned char *u = (const unsigned char *)s;

    if (u[0] < 0x80) {
        *cp = u[0];
        return 1;
    }
    if ((u[0] & 0xE0) == 0xC0) {
        *cp = (uint32_t)(u[0] & 0x1F) << 6 | (u[1] & 0x3F);
        return 2;
    }
    if ((u[0] & 0xF0) == 0xE0) {
        *cp = (uint32_t)(u[0] & 0x0F) << 12 | (uint32_t)(u[1] & 0x3F) << 6 | (u[2] & 0x3F);
        return 3;
    }
    *cp = (uint32_t)(u[0] & 0x07) << 18 | (uint32_t)(u[1] & 0x3F) << 12 | (uint32_t)(u[2] & 0x3F) << 6 |
          (u[3] & 0x3F);
    return 4;
}

static int cmp_vocab(const void *a, const void *b)
{
    uint32_t x = ((const kk_vocab *)a)->cp, y = ((const kk_vocab *)b)->cp;
    return x < y ? -1 : x > y;
}

int pn_kokoro_vocab_id(const pn_kokoro *m, uint32_t cp)
{
    kk_vocab key = { cp, 0 };
    const kk_vocab *hit = bsearch(&key, m->vocab, (size_t)m->n_vocab, sizeof(kk_vocab), cmp_vocab);

    return hit ? hit->id : -1;
}

int pn_kokoro_phoneme_ids(const pn_kokoro *m, const char *ps, int *ids, int max)
{
    const unsigned char *p = (const unsigned char *)ps;
    int n = 0;

    while (*p && n < max) {
        uint32_t cp = *p;
        int len = cp < 0x80 ? 1 : cp < 0xE0 ? 2 : cp < 0xF0 ? 3 : 4, id;

        if (len > 1)
            cp &= 0x3Fu >> (len - 1);
        for (int i = 1; i < len; i++) {
            if (!p[i])
                return n;
            cp = (cp << 6) | (p[i] & 0x3Fu);
        }
        if ((id = pn_kokoro_vocab_id(m, cp)) > 0)
            ids[n++] = id;
        p += len;
    }
    return n;
}

const kk_tensor *kk_find(const pn_kokoro *m, const char *name)
{
    for (int i = 0; i < m->n_tensors; i++)
        if (strcmp(m->tensors[i].name, name) == 0)
            return &m->tensors[i];
    return NULL;
}

const pn_vbuf *kk_w(const pn_kokoro *m, const char *fmt, ...)
{
    char name[200];
    va_list ap;
    const kk_tensor *t;

    va_start(ap, fmt);
    vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);
    t = kk_find(m, name);
    if (!t) {
        fprintf(stderr, "kokoro: missing tensor %s\n", name);
        return NULL;
    }
    return &t->buf;
}

static int add_tensor(pn_kokoro *m, const char *name, const float *data, int ndim, const int64_t *shape)
{
    kk_tensor *t = &m->tensors[m->n_tensors];
    size_t count = 1;

    for (int d = 0; d < ndim; d++)
        count *= (size_t)shape[d];
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndim = ndim;
    memcpy(t->shape, shape, sizeof(int64_t) * (size_t)ndim);
    if (m->ops->alloc(&t->buf, count) != 0 || m->ops->upload(&t->buf, data, count) != 0)
        return -1;
    m->n_tensors++;
    return 0;
}

/* PyTorch shape of GGUF tensor i (dims reversed). */
static int torch_shape(const pn_gguf_tensor_info *ti, int64_t *shape)
{
    for (uint32_t d = 0; d < ti->n_dims; d++)
        shape[d] = (int64_t)ti->dims[ti->n_dims - 1 - d];
    return (int)ti->n_dims;
}

static int load_tensors(pn_kokoro *m, pn_gguf_file *f, char *err, size_t cap)
{
    m->tensors = calloc((size_t)f->n_tensors, sizeof(kk_tensor));
    if (!m->tensors)
        return snprintf(err, cap, "out of memory"), -1;
    for (uint64_t i = 0; i < f->n_tensors; i++) {
        const pn_gguf_tensor_info *ti = &f->tensors[i];
        char name[200];
        int64_t shape[4];
        int ndim = torch_shape(ti, shape);
        size_t n = (size_t)ti->name.len;
        const float *data;

        snprintf(name, sizeof(name), "%.*s", (int)n, ti->name.data);
        if (ti->type != GGUF_QUANT_F32)
            return snprintf(err, cap, "tensor %s is not f32", name), -1;
        data = pn_gguf_tensor_data(f, name);
        if (!data)
            return snprintf(err, cap, "tensor %s has no data", name), -1;
        if (strncmp(name, "voice.", 6) == 0 || (n > 9 && strcmp(name + n - 9, ".weight_v") == 0))
            continue;
        if (n > 9 && strcmp(name + n - 9, ".weight_g") == 0) {
            char vname[200], wname[200];
            const pn_gguf_tensor_info *vi;
            int64_t vshape[4];
            int vdim;
            size_t per = 1;
            float *w;

            snprintf(vname, sizeof(vname), "%.*s.weight_v", (int)(n - 9), name);
            vi = pn_gguf_find_tensor(f, vname);
            if (!vi)
                return snprintf(err, cap, "%s has no weight_v", name), -1;
            vdim = torch_shape(vi, vshape);
            for (int d = 1; d < vdim; d++)
                per *= (size_t)vshape[d];
            w = malloc(sizeof(float) * per * (size_t)vshape[0]);
            if (!w)
                return snprintf(err, cap, "out of memory"), -1;
            pn_voc_fold_weight_norm(w, data, pn_gguf_tensor_data(f, vname), (int)vshape[0], per);
            snprintf(wname, sizeof(wname), "%.*s.weight", (int)(n - 9), name);
            if (add_tensor(m, wname, w, vdim, vshape) != 0) {
                free(w);
                return snprintf(err, cap, "cannot upload %s", wname), -1;
            }
            free(w);
            continue;
        }
        if (add_tensor(m, name, data, ndim, shape) != 0)
            return snprintf(err, cap, "cannot upload %s", name), -1;
    }
    return 0;
}

static int load_voices(pn_kokoro *m, pn_gguf_file *f, char *err, size_t cap)
{
    pn_gguf_arr *ids = pn_gguf_get_arr(f, "kokoro.voices");

    if (!ids || ids->n == 0)
        return snprintf(err, cap, "no voices in the model file"), -1;
    m->n_voices = (int)ids->n;
    m->voice_names = calloc(ids->n, sizeof(char *));
    m->voices = malloc(sizeof(float) * ids->n * PN_KOKORO_VOICE_ROWS * PN_KOKORO_STYLE);
    if (!m->voice_names || !m->voices)
        return snprintf(err, cap, "out of memory"), -1;
    pn_gguf_str_cursor cur = pn_gguf_str_begin(ids);
    for (uint64_t i = 0; i < ids->n; i++) {
        char tname[160];
        const pn_gguf_tensor_info *ti;
        const float *data;
        const char *s;
        size_t len;

        if (!pn_gguf_str_next(&cur, &s, &len))
            return snprintf(err, cap, "voice list truncated"), -1;
        m->voice_names[i] = strndup(s, len);
        snprintf(tname, sizeof(tname), "voice.%s", m->voice_names[i]);
        ti = pn_gguf_find_tensor(f, tname);
        data = pn_gguf_tensor_data(f, tname);
        if (!ti || !data || ti->n_dims != 2 || ti->dims[0] != PN_KOKORO_STYLE || ti->dims[1] != PN_KOKORO_VOICE_ROWS)
            return snprintf(err, cap, "voice %s is not [510, 256] (%u dims: %llu x %llu)", m->voice_names[i],
                            ti ? ti->n_dims : 0, ti ? (unsigned long long)ti->dims[0] : 0ull,
                            ti ? (unsigned long long)ti->dims[1] : 0ull), -1;
        memcpy(m->voices + i * PN_KOKORO_VOICE_ROWS * PN_KOKORO_STYLE, data,
               sizeof(float) * PN_KOKORO_VOICE_ROWS * PN_KOKORO_STYLE);
    }
    return 0;
}

static int load_vocab(pn_kokoro *m, pn_gguf_file *f, char *err, size_t cap)
{
    pn_gguf_arr *sym = pn_gguf_get_arr(f, "kokoro.vocab.symbols"), *ids = pn_gguf_get_arr(f, "kokoro.vocab.ids");

    if (!sym || !ids || sym->n != ids->n || sym->n == 0)
        return snprintf(err, cap, "no phoneme vocabulary in the model file"), -1;
    m->vocab = calloc(sym->n, sizeof(kk_vocab));
    if (!m->vocab)
        return snprintf(err, cap, "out of memory"), -1;
    pn_gguf_str_cursor cur = pn_gguf_str_begin(sym);
    for (uint64_t i = 0; i < sym->n; i++) {
        uint32_t cp;
        const char *s;
        size_t len;

        if (!pn_gguf_str_next(&cur, &s, &len))
            break;
        if (len == 0 || utf8_decode(s, &cp) != (int)len)
            continue; /* one code point per symbol */
        m->vocab[m->n_vocab].cp = cp;
        m->vocab[m->n_vocab].id = ((const int32_t *)ids->data)[i];
        m->n_vocab++;
    }
    qsort(m->vocab, (size_t)m->n_vocab, sizeof(kk_vocab), cmp_vocab);
    return 0;
}

/* The layers the forward indexes by fixed shapes. */
static int check_shapes(pn_kokoro *m, char *err, size_t cap)
{
    static const struct { const char *name; int64_t d0, d1; } want[] = {
        { "bert.embeddings.word_embeddings.weight", 178, 128 },
        { "bert.encoder.embedding_hidden_mapping_in.weight", 768, 128 },
        { "bert_encoder.weight", 512, 768 },
        { "predictor.lstm.weight_ih_l0", 1024, 640 },
        { "predictor.duration_proj.linear_layer.weight", 50, 512 },
        { "text_encoder.embedding.weight", 178, 512 },
        { "decoder.generator.ups.0.weight", 512, 256 },
        { "decoder.generator.conv_post.weight", 22, 128 },
    };

    for (size_t i = 0; i < sizeof(want) / sizeof(want[0]); i++) {
        const kk_tensor *t = kk_find(m, want[i].name);
        if (!t || t->shape[0] != want[i].d0 || t->shape[1] != want[i].d1)
            return snprintf(err, cap, "tensor %s missing or not [%lld, %lld]", want[i].name,
                            (long long)want[i].d0, (long long)want[i].d1), -1;
    }
    return 0;
}

pn_kokoro *pn_kokoro_load(const char *path, const pn_voc_ops *ops, char *err, size_t cap)
{
    pn_kokoro *m = calloc(1, sizeof(*m));
    pn_gguf_file *f = NULL;
    const char *arch;

    if (!m) {
        snprintf(err, cap, "out of memory");
        return NULL;
    }
    m->ops = ops;
    f = pn_gguf_open_any(path);
    if (!f) {
        snprintf(err, cap, "cannot open %s", path);
        goto fail;
    }
    if (pn_gguf_is_coded(f) && pn_gguf_acquire(f, NULL, NULL, 1) != 0) {
        snprintf(err, cap, "cannot decode %s", path);
        goto fail;
    }
    arch = pn_gguf_get_str(f, "general.architecture");
    if (!arch || strcmp(arch, "kokoro") != 0) {
        snprintf(err, cap, "%s is not a kokoro model (architecture %s)", path, arch ? arch : "none");
        goto fail;
    }
    if (load_vocab(m, f, err, cap) != 0 || load_voices(m, f, err, cap) != 0 ||
        load_tensors(m, f, err, cap) != 0 || check_shapes(m, err, cap) != 0)
        goto fail;
    pn_gguf_close(f);
    return m;
fail:
    if (f)
        pn_gguf_close(f);
    pn_kokoro_free(m);
    return NULL;
}

void pn_kokoro_free(pn_kokoro *m)
{
    if (!m)
        return;
    for (int i = 0; i < m->n_tensors; i++)
        m->ops->release(&m->tensors[i].buf);
    for (int i = 0; i < m->n_voices; i++)
        free(m->voice_names[i]);
    free(m->voice_names);
    free(m->voices);
    free(m->vocab);
    free(m->tensors);
    free(m);
}

int pn_kokoro_voice_count(const pn_kokoro *m)
{
    return m->n_voices;
}

const char *pn_kokoro_voice_name(const pn_kokoro *m, int i)
{
    return i >= 0 && i < m->n_voices ? m->voice_names[i] : NULL;
}

int pn_kokoro_voice_pack(const pn_kokoro *m, const char *spec, float *out, char *err, size_t cap)
{
    size_t per = (size_t)PN_KOKORO_VOICE_ROWS * PN_KOKORO_STYLE;
    char name[64];
    const char *p = spec;
    int count = 0;

    memset(out, 0, sizeof(float) * per);
    while (p && *p) {
        const char *comma = strchr(p, ',');
        size_t len = comma ? (size_t)(comma - p) : strlen(p);
        int found = -1;

        snprintf(name, sizeof(name), "%.*s", (int)len, p);
        for (int i = 0; i < m->n_voices; i++)
            if (strcmp(m->voice_names[i], name) == 0)
                found = i;
        if (found < 0)
            return snprintf(err, cap, "unknown voice %s", name), -1;
        for (size_t i = 0; i < per; i++)
            out[i] += m->voices[(size_t)found * per + i];
        count++;
        p = comma ? comma + 1 : NULL;
    }
    if (count == 0)
        return snprintf(err, cap, "no voice given"), -1;
    for (size_t i = 0; i < per; i++)
        out[i] /= (float)count;
    return 0;
}
