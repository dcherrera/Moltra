/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   bpe_specials.c
 * @brief  Tokenizing text with inline special tokens (see bpe_specials.h).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "bpe_specials.h"

#include <stdlib.h>
#include <string.h>

#include "bpe_pretokenize.h"

typedef struct {
    int *ids;
    int n, cap;
} id_list;

static int push(id_list *l, int id) {
    if (l->n == l->cap) {
        int cap = l->cap ? l->cap * 2 : 64;
        int *g = realloc(l->ids, (size_t)cap * sizeof(*g));
        if (!g)
            return -1;
        l->ids = g, l->cap = cap;
    }
    l->ids[l->n++] = id;
    return 0;
}

/* Plain text (no specials) of [s, s + len) through the model's encoder. */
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
        rc = ids[i] < 0 ? -1 : push(out, ids[i]);
    free(ids);
    return rc;
}

int *pn_bpe_encode_specials(ft_tokenizer *tok, const char *s, int *n_out) {
    if (!tok || !s || !n_out)
        return NULL;
    id_list l = { 0 };
    const char *seg = s;
    int rc = 0;
    while (*s && rc == 0) {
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
                rc = encode_plain(tok, seg, (size_t)(s - seg), &l) || push(&l, id);
                s += n;
                seg = s;
                continue;
            }
        }
        s++;
    }
    if (rc == 0)
        rc = encode_plain(tok, seg, (size_t)(s - seg), &l);
    if (rc != 0) {
        free(l.ids);
        return NULL;
    }
    if (!l.ids && !(l.ids = malloc(sizeof(int))))  /* empty text: zero ids */
        return NULL;
    *n_out = l.n;
    return l.ids;
}
