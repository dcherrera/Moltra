/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   gguf_kv_write.c
 * @brief  Typed GGUF metadata appends onto foundry's ft_gguf_kv_buffer.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "gguf_kv_write.h"

#include <stdlib.h>
#include <string.h>

static void put(ft_gguf_kv_buffer *kv, const void *src, size_t n) {
    if (kv->failed)
        return;
    if (kv->used + n > kv->capacity) {
        size_t want = kv->capacity ? kv->capacity : 256u;
        while (want < kv->used + n)
            want *= 2u;
        unsigned char *grown = realloc(kv->bytes, want);
        if (!grown) {
            kv->failed = 1;
            return;
        }
        kv->bytes = grown;
        kv->capacity = want;
    }
    memcpy(kv->bytes + kv->used, src, n);
    kv->used += n;
}

static void put_u32(ft_gguf_kv_buffer *kv, uint32_t v) { put(kv, &v, sizeof(v)); }
static void put_u64(ft_gguf_kv_buffer *kv, uint64_t v) { put(kv, &v, sizeof(v)); }

static void put_str(ft_gguf_kv_buffer *kv, const char *s) {
    uint64_t n = strlen(s);
    put_u64(kv, n);
    put(kv, s, (size_t)n);
}

/* Bytes of one scalar of a GGUF value type; 0 for strings, arrays and unknown types. */
static size_t scalar_size(pn_gguf_type t) {
    switch (t) {
    case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: return 1;
    case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: return 2;
    case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: return 4;
    case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: return 8;
    default: return 0;
    }
}

static void begin(ft_gguf_kv_buffer *kv, const char *key, pn_gguf_type type) {
    put_str(kv, key);
    put_u32(kv, (uint32_t)type);
    if (!kv->failed)
        kv->count++;
}

int pn_gguf_kv_add_scalar(ft_gguf_kv_buffer *kv, const char *key, pn_gguf_type type,
                          const void *value) {
    size_t n = scalar_size(type);
    if (!kv || !key || !value || n == 0)
        return -1;
    begin(kv, key, type);
    put(kv, value, n);
    return kv->failed ? -1 : 0;
}

int pn_gguf_kv_add_bool(ft_gguf_kv_buffer *kv, const char *key, bool value) {
    uint8_t b = value ? 1 : 0;
    return pn_gguf_kv_add_scalar(kv, key, GGUF_TYPE_BOOL, &b);
}

int pn_gguf_kv_add_arr(ft_gguf_kv_buffer *kv, const char *key, pn_gguf_type elem_type,
                       const void *data, uint64_t n) {
    size_t es = scalar_size(elem_type);
    if (!kv || !key || (!data && n > 0) || es == 0)
        return -1;
    begin(kv, key, GGUF_TYPE_ARRAY);
    put_u32(kv, (uint32_t)elem_type);
    put_u64(kv, n);
    if (n)
        put(kv, data, (size_t)(n * es));
    return kv->failed ? -1 : 0;
}

int pn_gguf_kv_add_arr_str(ft_gguf_kv_buffer *kv, const char *key, const char *const *strs,
                           uint64_t n) {
    if (!kv || !key || (!strs && n > 0))
        return -1;
    for (uint64_t i = 0; i < n; i++)
        if (!strs[i])
            return -1;
    begin(kv, key, GGUF_TYPE_ARRAY);
    put_u32(kv, (uint32_t)GGUF_TYPE_STRING);
    put_u64(kv, n);
    for (uint64_t i = 0; i < n; i++)
        put_str(kv, strs[i]);
    return kv->failed ? -1 : 0;
}
