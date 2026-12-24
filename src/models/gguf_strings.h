/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   gguf_strings.h
 * @brief  One-pass reader for GGUF string arrays: GGUF strings are length-prefixed and not
 *         NUL-terminated, and indexed access walks from the start, so long arrays (lexicons)
 *         are read with this cursor instead.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_MODELS_GGUF_STRINGS_H
#define PN_MODELS_GGUF_STRINGS_H

#include <stdint.h>
#include <string.h>

#include "../formats/gguf.h"

typedef struct {
    const uint8_t *p;
    uint64_t left;
} pn_gguf_str_cursor;

static inline pn_gguf_str_cursor pn_gguf_str_begin(const pn_gguf_arr *arr)
{
    pn_gguf_str_cursor c = { arr && arr->elem_type == GGUF_TYPE_STRING ? (const uint8_t *)arr->data : NULL,
                             arr && arr->elem_type == GGUF_TYPE_STRING ? arr->n : 0 };
    return c;
}

/** Next string: *s points into the file, *len is its byte length. 0 at the end. */
static inline int pn_gguf_str_next(pn_gguf_str_cursor *c, const char **s, size_t *len)
{
    uint64_t n;

    if (!c->p || c->left == 0)
        return 0;
    memcpy(&n, c->p, 8);
    *s = (const char *)c->p + 8;
    *len = (size_t)n;
    c->p += 8 + n;
    c->left--;
    return 1;
}

#endif /* PN_MODELS_GGUF_STRINGS_H */
