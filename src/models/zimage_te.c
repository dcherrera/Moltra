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

#include "../../foundry/tokenizer/tokenizer.h"
#include "../core/bpe_pretokenize.h"
#include "../core/engine.h"
#include "llama.h"
#include "llama_view.h"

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

static int is_te_tensor(const char *name, void *ctx) {
    (void)ctx;
    return strncmp(name, "dit.", 4) != 0 && strncmp(name, "vae.", 4) != 0;
}

/* The view reads each tensor through the model (an .ingot decodes it) and gives it back after converting it. */
static const void *te_acquire(const char *name, void *ctx) {
    return zim_tensor_acquire(ctx, name);
}

static void te_release(const char *name, void *ctx) {
    zim_tensor_release(ctx, name);
}

int zim_te_load(zim_model *m) {
    if (!m)
        return -1;
    if (m->te)
        return 0;
    /* the file's `te` tensors converted, `zimage.te.*` keys as `qwen3.*`, the KV ring sized to the prompt cap */
    const pn_llama_view_opts o = { "zimage.te.", "qwen3", is_te_tensor, NULL,
                                   m->te_format == ZIM_TE_Q8_0 ? PN_LLAMA_VIEW_Q8_0 : PN_LLAMA_VIEW_F32,
                                   m->max_prompt_tokens + TE_CTX_SLACK, te_acquire, te_release, m };
    pn_model *te = pn_llama_view_model(pn_llama_view(m->gguf, &o), PN_ARCH_QWEN3);
    if (!te || te->config.n_layer != m->te_layers || te->config.n_embd != m->te_hidden) {
        fprintf(stderr, "zimage: the text encoder does not load as Qwen3\n");
        if (te)
            pn_model_free(te);
        return -1;
    }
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
