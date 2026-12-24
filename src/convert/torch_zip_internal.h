/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   torch_zip_internal.h
 * @brief  The pickle machine's value type shared by torch_pickle.c (the VM) and torch_zip.c
 *         (zip directory, storage binding, flattening).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_CONVERT_TORCH_ZIP_INTERNAL_H
#define PN_CONVERT_TORCH_ZIP_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "torch_zip.h"

typedef enum {
    TZV_NONE, TZV_BOOL, TZV_INT, TZV_FLOAT, TZV_STR, TZV_TUPLE, TZV_LIST, TZV_DICT,
    TZV_GLOBAL, TZV_STORAGE, TZV_TENSOR, TZV_MARK
} tz_kind;

typedef enum {
    TZG_REBUILD_TENSOR_V2, TZG_REBUILD_PARAMETER, TZG_ORDERED_DICT, TZG_STORAGE
} tz_global;

typedef struct tz_val {
    tz_kind kind;
    int64_t i;
    double f;
    char *s;                    /* TZV_STR (owned) */
    struct tz_val **items;      /* tuple / list items; dict: key, value, key, value ... */
    size_t n, cap;
    tz_global global;           /* TZV_GLOBAL */
    pn_tz_dtype dtype;          /* TZV_GLOBAL storage type, TZV_STORAGE, TZV_TENSOR */
    char key[64];               /* TZV_STORAGE: the data/<key> entry */
    struct tz_val *storage;     /* TZV_TENSOR */
    int64_t offset;             /* TZV_TENSOR storage offset (elements) */
    int ndim;
    int64_t shape[PN_TZ_MAX_DIMS], stride[PN_TZ_MAX_DIMS];
    struct tz_val *next_alloc;  /* every value, for freeing */
} tz_val;

typedef struct {
    tz_val *allocs;
} tz_heap;

/** Run the pickle in buf; returns the top object or NULL with a reason in err. Every value
 *  lives in heap (free with tz_heap_free). */
tz_val *tz_unpickle(const uint8_t *buf, size_t len, tz_heap *heap, char *err, size_t err_cap);
void tz_heap_free(tz_heap *heap);

#endif /* PN_CONVERT_TORCH_ZIP_INTERNAL_H */
