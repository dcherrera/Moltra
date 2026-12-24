/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   torch_zip.c
 * @brief  Implementation of the PyTorch zip reader: the zip central directory (stored entries,
 *         as torch.save writes them), "<archive>/data.pkl" through the safe pickle machine,
 *         storages bound to "<archive>/data/<key>" with bounds checks, nested dicts flattened.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "torch_zip.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "torch_zip_internal.h"

#define ZIP_EOCD 0x06054b50u
#define ZIP_CDIR 0x02014b50u
#define ZIP_LOCAL 0x04034b50u

typedef struct {
    char name[512];
    const uint8_t *data;
    size_t size;
} tz_entry;

struct pn_tz_file {
    const uint8_t *base;
    size_t len;
    int mapped;
    tz_entry *entries;
    size_t n_entries;
    char prefix[512];           /* "<archive>/" */
    pn_tz_tensor *tensors;
    size_t n_tensors, cap_tensors;
    pn_tz_scalar *scalars;
    size_t n_scalars, cap_scalars;
    tz_heap heap;
};

static uint16_t u16(const uint8_t *p)
{
    return (uint16_t)(p[0] | p[1] << 8);
}

static uint32_t u32(const uint8_t *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

size_t pn_tz_dtype_size(pn_tz_dtype t)
{
    static const size_t sizes[] = { 4, 2, 2, 8, 8, 4, 2, 1, 1, 1 };
    return sizes[t];
}

const char *pn_tz_dtype_name(pn_tz_dtype t)
{
    static const char *names[] = { "f32", "f16", "bf16", "f64", "i64", "i32", "i16", "i8", "u8", "bool" };
    return names[t];
}

static int read_directory(pn_tz_file *f, char *err, size_t cap)
{
    const uint8_t *b = f->base;
    size_t eocd = (size_t)-1, pos;
    uint32_t n, cd_off;

    if (f->len < 22)
        return snprintf(err, cap, "not a zip file (too short)"), -1;
    /* The end record sits in the last 22 + 65535 (comment) bytes. */
    for (size_t i = f->len - 22;; i--) {
        if (u32(b + i) == ZIP_EOCD) {
            eocd = i;
            break;
        }
        if (i == 0 || f->len - i > 22 + 65535)
            break;
    }
    if (eocd == (size_t)-1) {
        if (b[0] == 0x80)
            return snprintf(err, cap, "legacy (pre-zip) torch file: re-save it with a current torch"), -1;
        return snprintf(err, cap, "not a zip file (no end of central directory)"), -1;
    }
    n = u16(b + eocd + 10);
    cd_off = u32(b + eocd + 16);
    if (n == 0xFFFF || cd_off == 0xFFFFFFFFu)
        return snprintf(err, cap, "ZIP64 archives are not supported"), -1;
    f->entries = calloc(n ? n : 1, sizeof(tz_entry));
    if (!f->entries)
        return snprintf(err, cap, "out of memory"), -1;
    pos = cd_off;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t csize, usize, local;
        uint16_t method, name_len, extra_len, comment_len, l_name, l_extra;
        tz_entry *e = &f->entries[f->n_entries];

        if (pos + 46 > f->len || u32(b + pos) != ZIP_CDIR)
            return snprintf(err, cap, "corrupt zip central directory"), -1;
        method = u16(b + pos + 10);
        csize = u32(b + pos + 20);
        usize = u32(b + pos + 24);
        name_len = u16(b + pos + 28);
        extra_len = u16(b + pos + 30);
        comment_len = u16(b + pos + 32);
        local = u32(b + pos + 42);
        if (pos + 46 + name_len > f->len || local + 30 > f->len || u32(b + local) != ZIP_LOCAL)
            return snprintf(err, cap, "corrupt zip entry"), -1;
        if (method != 0 || csize != usize)
            return snprintf(err, cap, "compressed zip entries are not supported"), -1;
        snprintf(e->name, sizeof(e->name), "%.*s", name_len, (const char *)b + pos + 46);
        l_name = u16(b + local + 26);
        l_extra = u16(b + local + 28);
        if ((size_t)local + 30 + l_name + l_extra + usize > f->len)
            return snprintf(err, cap, "zip entry %s runs past the end of the file", e->name), -1;
        e->data = b + local + 30 + l_name + l_extra;
        e->size = usize;
        f->n_entries++;
        pos += 46 + (size_t)name_len + extra_len + comment_len;
    }
    return 0;
}

static const tz_entry *find_entry(const pn_tz_file *f, const char *name)
{
    for (size_t i = 0; i < f->n_entries; i++)
        if (strcmp(f->entries[i].name, name) == 0)
            return &f->entries[i];
    return NULL;
}

static int bind_tensor(pn_tz_file *f, const char *name, const tz_val *v, char *err, size_t cap)
{
    char path[640];
    const tz_entry *e;
    pn_tz_tensor *t;
    size_t esize = pn_tz_dtype_size(v->dtype);
    int64_t numel = 1, last = v->offset, expect = 1;

    snprintf(path, sizeof(path), "%sdata/%s", f->prefix, v->storage->key);
    e = find_entry(f, path);
    if (!e)
        return snprintf(err, cap, "tensor %s: storage %s missing", name, path), -1;
    if (f->n_tensors == f->cap_tensors) {
        size_t c = f->cap_tensors ? f->cap_tensors * 2 : 64;
        pn_tz_tensor *grown = realloc(f->tensors, sizeof(*grown) * c);
        if (!grown)
            return snprintf(err, cap, "out of memory"), -1;
        f->tensors = grown;
        f->cap_tensors = c;
    }
    t = &f->tensors[f->n_tensors];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->dtype = v->dtype;
    t->ndim = v->ndim;
    t->contiguous = 1;
    for (int d = v->ndim - 1; d >= 0; d--) {
        if (v->shape[d] < 0 || v->stride[d] < 0 || v->offset < 0)
            return snprintf(err, cap, "tensor %s: negative shape or stride", name), -1;
        t->shape[d] = v->shape[d];
        t->stride[d] = v->stride[d];
        numel *= v->shape[d];
        if (v->shape[d] > 1 && v->stride[d] != expect)
            t->contiguous = 0;
        expect *= v->shape[d];
        if (v->shape[d] > 0)
            last += (v->shape[d] - 1) * v->stride[d];
    }
    if (numel > 0 && (size_t)(last + 1) * esize > e->size)
        return snprintf(err, cap, "tensor %s reads past its storage", name), -1;
    t->numel = numel;
    t->nbytes = (size_t)numel * esize;
    t->data = e->data + (size_t)v->offset * esize;
    f->n_tensors++;
    return 0;
}

static int add_scalar(pn_tz_file *f, const char *name, const tz_val *v)
{
    pn_tz_scalar *s;

    if (f->n_scalars == f->cap_scalars) {
        size_t c = f->cap_scalars ? f->cap_scalars * 2 : 16;
        pn_tz_scalar *grown = realloc(f->scalars, sizeof(*grown) * c);
        if (!grown)
            return -1;
        f->scalars = grown;
        f->cap_scalars = c;
    }
    s = &f->scalars[f->n_scalars++];
    memset(s, 0, sizeof(*s));
    snprintf(s->name, sizeof(s->name), "%s", name);
    switch (v->kind) {
    case TZV_INT: s->kind = PN_TZ_SCALAR_INT; s->i = v->i; break;
    case TZV_BOOL: s->kind = PN_TZ_SCALAR_BOOL; s->i = v->i; break;
    case TZV_FLOAT: s->kind = PN_TZ_SCALAR_FLOAT; s->f = v->f; break;
    case TZV_STR: s->kind = PN_TZ_SCALAR_STR; snprintf(s->s, sizeof(s->s), "%s", v->s); break;
    default: s->kind = PN_TZ_SCALAR_NONE; break;
    }
    return 0;
}

static int flatten(pn_tz_file *f, const char *prefix, const tz_val *v, int depth, char *err, size_t cap)
{
    char name[256];

    if (depth > 32)
        return snprintf(err, cap, "nesting too deep"), -1;
    switch (v->kind) {
    case TZV_TENSOR:
        return bind_tensor(f, prefix[0] ? prefix : "tensor", v, err, cap);
    case TZV_DICT:
        for (size_t i = 0; i + 1 < v->n; i += 2) {
            const tz_val *k = v->items[i];
            char key[128];

            if (k->kind == TZV_STR)
                snprintf(key, sizeof(key), "%s", k->s);
            else if (k->kind == TZV_INT)
                snprintf(key, sizeof(key), "%lld", (long long)k->i);
            else
                continue;
            snprintf(name, sizeof(name), "%s%s%s", prefix, prefix[0] ? "." : "", key);
            if (flatten(f, name, v->items[i + 1], depth + 1, err, cap) != 0)
                return -1;
        }
        return 0;
    case TZV_TUPLE:
    case TZV_LIST:
        for (size_t i = 0; i < v->n; i++) {
            snprintf(name, sizeof(name), "%s%s%zu", prefix, prefix[0] ? "." : "", i);
            if (flatten(f, name, v->items[i], depth + 1, err, cap) != 0)
                return -1;
        }
        return 0;
    case TZV_INT: case TZV_BOOL: case TZV_FLOAT: case TZV_STR: case TZV_NONE:
        return add_scalar(f, prefix, v) == 0 ? 0 : (snprintf(err, cap, "out of memory"), -1);
    default:
        return 0;
    }
}

static pn_tz_file *open_common(pn_tz_file *f, char *err, size_t cap)
{
    const tz_entry *pkl = NULL;
    tz_val *root;

    if (read_directory(f, err, cap) != 0)
        goto fail;
    for (size_t i = 0; i < f->n_entries; i++) {
        size_t n = strlen(f->entries[i].name);
        if (n >= 8 && strcmp(f->entries[i].name + n - 8, "data.pkl") == 0 &&
            (n == 8 || f->entries[i].name[n - 9] == '/')) {
            pkl = &f->entries[i];
            snprintf(f->prefix, sizeof(f->prefix), "%.*s", (int)(n - 8), pkl->name);
            break;
        }
    }
    if (!pkl) {
        snprintf(err, cap, "no data.pkl in the archive: not a torch.save file");
        goto fail;
    }
    root = tz_unpickle(pkl->data, pkl->size, &f->heap, err, cap);
    if (!root || flatten(f, "", root, 0, err, cap) != 0)
        goto fail;
    return f;
fail:
    pn_tz_close(f);
    return NULL;
}

pn_tz_file *pn_tz_open_mem(const void *data, size_t len, char *err, size_t err_cap)
{
    pn_tz_file *f = calloc(1, sizeof(*f));

    if (!f) {
        snprintf(err, err_cap, "out of memory");
        return NULL;
    }
    f->base = data;
    f->len = len;
    return open_common(f, err, err_cap);
}

pn_tz_file *pn_tz_open(const char *path, char *err, size_t err_cap)
{
    struct stat st;
    pn_tz_file *f;
    void *map;
    int fd = open(path, O_RDONLY);

    if (fd < 0 || fstat(fd, &st) != 0 || st.st_size == 0) {
        snprintf(err, err_cap, "cannot open %s", path);
        if (fd >= 0)
            close(fd);
        return NULL;
    }
    map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) {
        snprintf(err, err_cap, "cannot map %s", path);
        return NULL;
    }
    f = calloc(1, sizeof(*f));
    if (!f) {
        munmap(map, (size_t)st.st_size);
        snprintf(err, err_cap, "out of memory");
        return NULL;
    }
    f->base = map;
    f->len = (size_t)st.st_size;
    f->mapped = 1;
    return open_common(f, err, err_cap);
}

void pn_tz_close(pn_tz_file *f)
{
    if (!f)
        return;
    tz_heap_free(&f->heap);
    if (f->mapped)
        munmap((void *)f->base, f->len);
    free(f->entries);
    free(f->tensors);
    free(f->scalars);
    free(f);
}

size_t pn_tz_tensor_count(const pn_tz_file *f)
{
    return f->n_tensors;
}

const pn_tz_tensor *pn_tz_tensor_at(const pn_tz_file *f, size_t i)
{
    return i < f->n_tensors ? &f->tensors[i] : NULL;
}

const pn_tz_tensor *pn_tz_find(const pn_tz_file *f, const char *name)
{
    for (size_t i = 0; i < f->n_tensors; i++)
        if (strcmp(f->tensors[i].name, name) == 0)
            return &f->tensors[i];
    return NULL;
}

size_t pn_tz_scalar_count(const pn_tz_file *f)
{
    return f->n_scalars;
}

const pn_tz_scalar *pn_tz_scalar_at(const pn_tz_file *f, size_t i)
{
    return i < f->n_scalars ? &f->scalars[i] : NULL;
}
