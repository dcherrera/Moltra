/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   llama_view.c
 * @brief  In-memory GGUF views of embedded / BF16 decoders (see llama_view.h).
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

#include "llama_view.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "../core/engine_pool.h"
#include "../formats/gguf_encode.h"
#include "llama.h"

#define VIEW_ALIGN 64
#ifndef MAP_NORESERVE
#define MAP_NORESERVE 0
#endif

static int is_embd(const char *name) { return strcmp(name, "token_embd.weight") == 0; }

/* Bytes of a converted tensor: vectors and the embedding table F32 (a lazy view's table as stored), matrices F32,
 * Q8_0 or BF16 (a BF16 source). */
static size_t conv_bytes(const pn_gguf_tensor_info *t, const pn_llama_view_opts *o, pn_gguf_quant *type) {
    uint64_t n = 1;
    for (uint32_t d = 0; d < t->n_dims; d++)
        n *= t->dims[d];
    if (o->lazy && is_embd(t->name.data) && t->type == GGUF_QUANT_BF16) {
        *type = GGUF_QUANT_BF16;
        return (size_t)n * 2;
    }
    const int matrix = t->n_dims == 2 && !is_embd(t->name.data);
    const int q8 = o->format == PN_LLAMA_VIEW_Q8_0 && matrix && t->dims[0] % 32 == 0;
    const int bf16 = o->format == PN_LLAMA_VIEW_BF16 && matrix && t->type == GGUF_QUANT_BF16;
    *type = q8 ? GGUF_QUANT_Q8_0 : bf16 ? GGUF_QUANT_BF16 : GGUF_QUANT_F32;
    return q8 ? (size_t)(n / 32) * PN_Q8_0_BLOCK_BYTES : (size_t)n * (bf16 ? sizeof(uint16_t) : sizeof(float));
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

/* Convert one tensor's data into dst (row by row for Q8_0). */
static int convert_data(const void *data, const pn_gguf_tensor_info *t, pn_gguf_quant type, void *dst) {
    if (!data || (t->type != GGUF_QUANT_BF16 && t->type != GGUF_QUANT_F32))
        return -1;
    uint64_t n = 1;
    for (uint32_t d = 0; d < t->n_dims; d++)
        n *= t->dims[d];
    if (type == GGUF_QUANT_BF16) {   /* kept as stored */
        memcpy(dst, data, (size_t)n * 2);
        return 0;
    }
    if (type == GGUF_QUANT_F32) {
        bf16_rows(data, t->type, 0, (size_t)n, dst);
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
    return 0;
}

/* One tensor, its bytes through the acquire / release hooks. */
static int convert(pn_gguf_file *src, const pn_llama_view_opts *o, const pn_gguf_tensor_info *t, pn_gguf_quant type,
                   void *dst) {
    const void *data = o->acquire ? o->acquire(t->name.data, o->io_ctx) : pn_gguf_tensor_data(src, t->name.data);
    const int rc = convert_data(data, t, type, dst);
    if (data && o->release)
        o->release(t->name.data, o->io_ctx);
    return rc;
}

/* A lazy view's state: which tensors are written now, and where their bytes come from. */
typedef struct {
    pn_gguf_file *src, *view;
    pn_llama_view_opts o;
    uint8_t *written;   /* [view->n_tensors] */
} view_lazy;

static bool lz_picked(bool (*pick)(const char *, void *), void *ctx, const char *name) {
    return !pick || pick(name, ctx);
}

/* Write the view's tensor i from the source. */
static int lz_write(view_lazy *z, uint64_t i) {
    const pn_gguf_tensor_info *d = &z->view->tensors[i];
    const pn_gguf_tensor_info *t = pn_gguf_find_tensor(z->src, d->name.data);
    if (!t || convert(z->src, &z->o, t, d->type, (char *)z->view->data + d->offset) != 0)
        return -1;
    z->written[i] = 1;
    return 0;
}

static int lz_acquire(void *lazy, bool (*pick)(const char *, void *), void *ctx) {
    view_lazy *z = lazy;
    for (uint64_t i = 0; i < z->view->n_tensors; i++)
        if (!z->written[i] && lz_picked(pick, ctx, z->view->tensors[i].name.data) && lz_write(z, i) != 0) {
            fprintf(stderr, "llama view: cannot write '%s'\n", z->view->tensors[i].name.data);
            return -1;
        }
    return 0;
}

/* pn_gguf_release dropped the pages wholly inside each picked tensor: the next acquire writes it again. */
static void lz_release(void *lazy, bool (*pick)(const char *, void *), void *ctx) {
    view_lazy *z = lazy;
    for (uint64_t i = 0; i < z->view->n_tensors; i++)
        if (lz_picked(pick, ctx, z->view->tensors[i].name.data))
            z->written[i] = 0;
}

static void lz_close(void *lazy) {
    view_lazy *z = lazy;
    if (z)
        free(z->written);
    free(z);
}

long pn_llama_view_written(const pn_gguf_file *view) {
    if (!view || view->lazy_close != lz_close)
        return -1;
    const view_lazy *z = view->lazy;
    long n = 0;
    for (uint64_t i = 0; i < view->n_tensors; i++)
        n += z->written[i];
    return n;
}

static char *dupn(const char *s, uint64_t *len) {
    *len = strlen(s);
    return strdup(s);
}

/* The view's metadata: every scalar key under the prefix as `<arch>.*` (the context length set when asked), and the
 * architecture. */
static int view_kv(pn_gguf_file *src, pn_gguf_file *v, const pn_llama_view_opts *o) {
    v->kv = calloc(src->n_kv + 2, sizeof(pn_gguf_kv));
    if (!v->kv)
        return -1;
    const size_t np = strlen(o->key_prefix);
    char ctx_key[96];
    snprintf(ctx_key, sizeof(ctx_key), "%s.context_length", o->arch);
    for (uint64_t i = 0; i < src->n_kv; i++) {
        const pn_gguf_kv *s = &src->kv[i];
        if (!s->key.data || strncmp(s->key.data, o->key_prefix, np) != 0 || s->type == GGUF_TYPE_ARRAY)
            continue;
        pn_gguf_kv *d = &v->kv[v->n_kv];
        *d = *s;
        char key[128];
        snprintf(key, sizeof(key), "%s.%s", o->arch, s->key.data + np);
        if (!(d->key.data = dupn(key, &d->key.len)))
            return -1;
        v->n_kv++;
        if (s->type == GGUF_TYPE_STRING && !(d->value.str.data = dupn(s->value.str.data, &d->value.str.len)))
            return -1;
        if (o->context_length > 0 && strcmp(key, ctx_key) == 0)
            d->type = GGUF_TYPE_UINT32, d->value.u32 = (uint32_t)o->context_length;
    }
    pn_gguf_kv *a = &v->kv[v->n_kv];
    a->type = GGUF_TYPE_STRING;
    if (!(a->key.data = dupn("general.architecture", &a->key.len)) || !(a->value.str.data = dupn(o->arch, &a->value.str.len)))
        return -1;
    v->n_kv++;
    return 0;
}

pn_gguf_file *pn_llama_view(pn_gguf_file *src, const pn_llama_view_opts *o) {
    if (!src || !o || !o->key_prefix || !o->arch)
        return NULL;
    pn_gguf_file *v = calloc(1, sizeof(*v));
    if (!v)
        return NULL;
    v->fd = -1;
    v->version = 3;
    size_t total = 0;
    uint64_t n = 0;
    for (uint64_t i = 0; i < src->n_tensors; i++)
        n += !o->keep || o->keep(src->tensors[i].name.data, o->keep_ctx) ? 1 : 0;
    v->tensors = calloc(n ? n : 1, sizeof(pn_gguf_tensor_info));
    int ok = v->tensors && view_kv(src, v, o) == 0;
    for (uint64_t i = 0; ok && i < src->n_tensors; i++) {
        const pn_gguf_tensor_info *t = &src->tensors[i];
        if (o->keep && !o->keep(t->name.data, o->keep_ctx))
            continue;
        pn_gguf_tensor_info *d = &v->tensors[v->n_tensors++];
        *d = *t;
        ok = (d->name.data = dupn(t->name.data, &d->name.len)) != NULL;
        total = (total + VIEW_ALIGN - 1) / VIEW_ALIGN * VIEW_ALIGN;
        d->offset = total;
        total += conv_bytes(t, o, &d->type);
    }
    if (ok) {
        v->mmap_size = total ? total : 1;
        v->mmap_base = mmap(NULL, v->mmap_size, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANON | (o->lazy ? MAP_NORESERVE : 0), -1, 0);
        ok = v->mmap_base != MAP_FAILED;
        if (!ok)
            v->mmap_base = NULL;
        v->data = v->mmap_base;
        v->data_size = total;
    }
    view_lazy *z = ok && o->lazy ? calloc(1, sizeof(*z)) : NULL;
    if (z) {   /* the close frees it from here on */
        *z = (view_lazy){ src, v, *o, calloc(v->n_tensors ? v->n_tensors : 1, 1) };
        v->lazy = z, v->lazy_acquire = lz_acquire, v->lazy_release = lz_release, v->lazy_close = lz_close;
    }
    ok = ok && (!o->lazy || (z && z->written));
    for (uint64_t i = 0; ok && i < v->n_tensors; i++) {
        const pn_gguf_tensor_info *t = pn_gguf_find_tensor(src, v->tensors[i].name.data);
        if (z && t && t->n_dims == 2 && !is_embd(t->name.data))
            continue;   /* a lazy view's matrix: written when acquired */
        ok = z ? lz_write(z, i) == 0
               : t && convert(src, o, t, v->tensors[i].type, (char *)v->data + v->tensors[i].offset) == 0;
    }
    if (!ok) {
        fprintf(stderr, "llama view: cannot build the %s view\n", o->arch);
        pn_gguf_close(v);
        return NULL;
    }
    return v;
}

pn_model *pn_llama_view_model(pn_gguf_file *view, pn_arch arch) {
    pn_model *m = view ? calloc(1, sizeof(*m)) : NULL;
    if (!m) {
        pn_gguf_close(view);
        return NULL;
    }
    m->config.arch = arch;
    pn_llama_qweights *qw = pn_llama_load_gguf_quantized(view, &m->config);
    if (!qw) {
        pn_gguf_close(view);
        free(m);
        return NULL;
    }
    m->weights = qw;   /* qw->gguf is the view: pn_model_free closes it */
    m->forward = pn_llama_forward;
#ifdef USE_THREADS
    m->pool = pn_engine_pool_acquire();  /* the shared pool: pn_model_free gives it back */
#endif
    return m;
}
