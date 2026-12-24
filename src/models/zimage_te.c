/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_te.c
 * @brief  Z-Image text encoder: the prompt template and tokenizer, and the Qwen3 encoder run
 *         through llama.c's batched prefill (early exit, every row) on an in-memory view of the
 *         file's text-encoder tensors converted to F32 or Q8_0.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#endif

#include "zimage.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "../../foundry/tokenizer/tokenizer.h"
#include "../core/bpe_pretokenize.h"
#include "../core/engine.h"
#include "../formats/gguf_encode.h"
#include "llama.h"
#ifdef USE_THREADS
#include "threadpool/threadpool.h"
#endif

#define TE_ALIGN 64
#define TE_CTX_SLACK 64   /* KV positions beyond the prompt cap */

/* ---- tokenizer ---- */

typedef struct {
    uint32_t *ids;
    int n, cap;
} id_list;

static int push(id_list *l, uint32_t id) {
    if (l->n == l->cap) {
        int cap = l->cap ? l->cap * 2 : 64;
        uint32_t *g = realloc(l->ids, (size_t)cap * sizeof(*g));
        if (!g)
            return -1;
        l->ids = g, l->cap = cap;
    }
    l->ids[l->n++] = id;
    return 0;
}

/* Plain text (no specials) of [s, s + len) through the model's BPE (byte-level + pre-split, as chat prompts). */
static int encode_plain(ft_tokenizer *tok, const char *s, size_t len, id_list *out) {
    if (len == 0)
        return 0;
    char *seg = malloc(len + 1);
    if (!seg)
        return -1;
    memcpy(seg, s, len);
    seg[len] = 0;
    int n = 0, rc = 0;
    int *ids = ft_get_model_type(tok) == 0 ? pn_bpe_encode(tok, seg, &n) : ft_encode(tok, seg, &n);
    free(seg);
    if (!ids && n != 0)
        return -1;
    for (int i = 0; rc == 0 && i < n; i++)
        rc = ids[i] < 0 ? -1 : push(out, (uint32_t)ids[i]);
    free(ids);
    return rc;
}

/* Text with `<|...|>` special tokens: each special that is in the vocab is one id; the segments
 * between are encoded on their own (as the reference splits on added tokens before BPE). */
static int encode_with_specials(ft_tokenizer *tok, const char *s, id_list *out) {
    const char *seg = s;
    while (*s) {
        const char *end = s[0] == '<' && s[1] == '|' ? strstr(s + 2, "|>") : NULL;
        if (end) {
            const size_t n = (size_t)(end + 2 - s);
            char name[64];
            int id = -1;
            if (n < sizeof(name)) {
                memcpy(name, s, n);
                name[n] = 0;
                id = ft_token_to_id(tok, name);
            }
            if (id >= 0) {
                if (encode_plain(tok, seg, (size_t)(s - seg), out) || push(out, (uint32_t)id))
                    return -1;
                s += n;
                seg = s;
                continue;
            }
        }
        s++;
    }
    return encode_plain(tok, seg, (size_t)(s - seg), out);
}

int zim_te_tokenize(zim_model *m, const char *prompt, uint32_t **ids, int *n) {
    if (!m || !prompt || !ids || !n)
        return -1;
    const size_t len = strlen(m->prompt_prefix) + strlen(prompt) + strlen(m->prompt_suffix);
    char *text = malloc(len + 1);
    if (!text)
        return -1;
    snprintf(text, len + 1, "%s%s%s", m->prompt_prefix, prompt, m->prompt_suffix);
    id_list l = { 0 };
    int rc = encode_with_specials(m->tok, text, &l);
    free(text);
    if (rc == 0 && (l.n < 1 || l.n > m->max_prompt_tokens)) {
        fprintf(stderr, "zimage: prompt is %d tokens (1..%d)\n", l.n, m->max_prompt_tokens);
        rc = -1;
    }
    if (rc != 0) {
        free(l.ids);
        return -1;
    }
    *ids = l.ids;
    *n = l.n;
    return 0;
}

/* ---- the encoder view ---- */

static int is_te_tensor(const char *name) {
    return strncmp(name, "dit.", 4) != 0 && strncmp(name, "vae.", 4) != 0;
}

/* Bytes of a converted tensor: vectors and the embedding table F32, matrices F32 or Q8_0. */
static size_t conv_bytes(const pn_gguf_tensor_info *t, zim_te_format fmt, pn_gguf_quant *type) {
    uint64_t n = 1;
    for (uint32_t d = 0; d < t->n_dims; d++)
        n *= t->dims[d];
    const int q8 = fmt == ZIM_TE_Q8_0 && t->n_dims == 2 && t->dims[0] % 32 == 0 &&
                   strcmp(t->name.data, "token_embd.weight") != 0;
    *type = q8 ? GGUF_QUANT_Q8_0 : GGUF_QUANT_F32;
    return q8 ? (size_t)(n / 32) * PN_Q8_0_BLOCK_BYTES : (size_t)n * sizeof(float);
}

static void bf16_rows(const void *src, pn_gguf_quant st, size_t at, size_t n, float *dst) {
    if (st == GGUF_QUANT_F32) {
        memcpy(dst, (const float *)src + at, n * sizeof(float));
        return;
    }
    const uint16_t *s = (const uint16_t *)src + at;
    for (size_t i = 0; i < n; i++) {
        const uint32_t x = (uint32_t)s[i] << 16;
        memcpy(&dst[i], &x, sizeof(float));
    }
}

/* Convert one tensor into dst (row by row for Q8_0). */
static int convert(zim_model *m, const pn_gguf_tensor_info *t, pn_gguf_quant type, void *dst) {
    const void *data = zim_tensor_acquire(m, t->name.data);
    if (!data || (t->type != GGUF_QUANT_BF16 && t->type != GGUF_QUANT_F32))
        return -1;
    uint64_t n = 1;
    for (uint32_t d = 0; d < t->n_dims; d++)
        n *= t->dims[d];
    if (type == GGUF_QUANT_F32) {
        bf16_rows(data, t->type, 0, (size_t)n, dst);
        zim_tensor_release(m, t->name.data);
        return 0;
    }
    const size_t cols = (size_t)t->dims[0], rows = (size_t)(n / cols);
    float *row = malloc(cols * sizeof(float));
    if (!row)
        return -1;
    for (size_t r = 0; r < rows; r++) {
        bf16_rows(data, t->type, r * cols, cols, row);
        pn_encode_q8_0(row, (uint8_t *)dst + r * (cols / 32) * PN_Q8_0_BLOCK_BYTES, cols);
    }
    free(row);
    zim_tensor_release(m, t->name.data);
    return 0;
}

static char *dupn(const char *s, uint64_t *len) {
    *len = strlen(s);
    return strdup(s);
}

/* The view's metadata: every `zimage.te.*` scalar as `qwen3.*`, the context length set to the
 * prompt cap, and the architecture. */
static int view_kv(pn_gguf_file *src, pn_gguf_file *v, int ctx) {
    v->kv = calloc(src->n_kv + 2, sizeof(pn_gguf_kv));
    if (!v->kv)
        return -1;
    static const char pre[] = "zimage.te.";
    for (uint64_t i = 0; i < src->n_kv; i++) {
        const pn_gguf_kv *s = &src->kv[i];
        if (!s->key.data || strncmp(s->key.data, pre, sizeof(pre) - 1) != 0 || s->type == GGUF_TYPE_ARRAY)
            continue;
        pn_gguf_kv *d = &v->kv[v->n_kv];
        *d = *s;
        char key[128];
        snprintf(key, sizeof(key), "qwen3.%s", s->key.data + sizeof(pre) - 1);
        if (!(d->key.data = dupn(key, &d->key.len)))
            return -1;
        v->n_kv++;
        if (s->type == GGUF_TYPE_STRING && !(d->value.str.data = dupn(s->value.str.data, &d->value.str.len)))
            return -1;
        if (strcmp(key, "qwen3.context_length") == 0)
            d->type = GGUF_TYPE_UINT32, d->value.u32 = (uint32_t)ctx;
    }
    pn_gguf_kv *a = &v->kv[v->n_kv];
    a->type = GGUF_TYPE_STRING;
    if (!(a->key.data = dupn("general.architecture", &a->key.len)) || !(a->value.str.data = dupn("qwen3", &a->value.str.len)))
        return -1;
    v->n_kv++;
    return 0;
}

/* A GGUF in anonymous memory holding the converted encoder tensors under their llama.cpp names. */
static pn_gguf_file *te_view(zim_model *m) {
    pn_gguf_file *src = m->gguf, *v = calloc(1, sizeof(*v));
    if (!v)
        return NULL;
    v->fd = -1;
    v->version = 3;
    size_t total = 0;
    uint64_t n = 0;
    for (uint64_t i = 0; i < src->n_tensors; i++)
        n += is_te_tensor(src->tensors[i].name.data) ? 1 : 0;
    v->tensors = calloc(n ? n : 1, sizeof(pn_gguf_tensor_info));
    int ok = v->tensors && view_kv(src, v, m->max_prompt_tokens + TE_CTX_SLACK) == 0;
    for (uint64_t i = 0; ok && i < src->n_tensors; i++) {
        const pn_gguf_tensor_info *t = &src->tensors[i];
        if (!is_te_tensor(t->name.data))
            continue;
        pn_gguf_tensor_info *d = &v->tensors[v->n_tensors++];
        *d = *t;
        ok = (d->name.data = dupn(t->name.data, &d->name.len)) != NULL;
        total = (total + TE_ALIGN - 1) / TE_ALIGN * TE_ALIGN;
        d->offset = total;
        total += conv_bytes(t, m->te_format, &d->type);
    }
    if (ok) {
        v->mmap_size = total ? total : 1;
        v->mmap_base = mmap(NULL, v->mmap_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        ok = v->mmap_base != MAP_FAILED;
        if (!ok)
            v->mmap_base = NULL;
        v->data = v->mmap_base;
        v->data_size = total;
    }
    for (uint64_t i = 0; ok && i < v->n_tensors; i++) {
        const pn_gguf_tensor_info *t = pn_gguf_find_tensor(src, v->tensors[i].name.data);
        ok = t && convert(m, t, v->tensors[i].type, (char *)v->data + v->tensors[i].offset) == 0;
    }
    if (!ok) {
        fprintf(stderr, "zimage: cannot build the text-encoder view\n");
        pn_gguf_close(v);
        return NULL;
    }
    return v;
}

int zim_te_load(zim_model *m) {
    if (!m)
        return -1;
    if (m->te)
        return 0;
    pn_gguf_file *view = te_view(m);
    pn_model *te = view ? calloc(1, sizeof(*te)) : NULL;
    if (!te) {
        pn_gguf_close(view);
        return -1;
    }
    te->config.arch = PN_ARCH_QWEN3;
    pn_llama_qweights *qw = pn_llama_load_gguf_quantized(view, &te->config);
    if (!qw || te->config.n_layer != m->te_layers || te->config.n_embd != m->te_hidden) {
        fprintf(stderr, "zimage: the text encoder does not load as Qwen3\n");
        if (qw)
            pn_llama_qweights_free(qw);
        pn_gguf_close(view);
        free(te);
        return -1;
    }
    te->weights = qw;
    te->forward = pn_llama_forward;
#ifdef USE_THREADS
    te->pool = fw_pool_new(0);
#endif
    m->te = te;
    return 0;
}

void zim_te_unload(zim_model *m) {
    if (m && m->te) {
        pn_model_free(m->te);   /* closes the view (qw->gguf), unmapping its memory */
        m->te = NULL;
    }
}

int zim_te_encode(zim_model *m, const char *prompt, float **feats, int *n) {
    uint32_t *ids = NULL;
    int nt = 0;
    if (!feats || !n || zim_te_tokenize(m, prompt, &ids, &nt) != 0)
        return -1;
    float *rows = zim_te_load(m) == 0 ? malloc((size_t)nt * (size_t)m->te_hidden * sizeof(float)) : NULL;
    pn_state *st = rows ? pn_state_new(m->te) : NULL;
    int rc = st ? pn_llama_hidden_rows(m->te, ids, nt, m->te_layers, st, rows) : -1;
    if (st)
        pn_state_free(st);
    free(ids);
    if (rc != 0) {
        free(rows);
        return -1;
    }
    *feats = rows;
    *n = nt;
    return 0;
}
