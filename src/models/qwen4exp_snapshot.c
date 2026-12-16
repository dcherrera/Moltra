/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_snapshot.c
 * @brief  Qwen4 snapshot container and blob. See qwen4exp_snapshot.h.
 *
 * Storage: one growing byte run of segments, each a u64 size then the bytes, from malloc or from the
 * caller's mem (page-locked for the K80's checkpoints). The blob is the header followed by that run
 * unchanged, so a parse walks the same sizes the reader checks.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "qwen4exp_snapshot.h"

#include <stdlib.h>
#include <string.h>

#include "../core/mem/pn_host_admission.h"

#define Q4SNAP_MAGIC   0x34514e50u   /* "PNQ4" as little-endian bytes */
#define Q4SNAP_VERSION 1u
#define Q4SNAP_HEADER  (4 + 4 + 4 + 4 + 8 + 8 + 8)
#define Q4SNAP_HINT    "shorten the session or free host memory"

struct pn_qwen4exp_snap {
    pn_qwen4exp_snap_kind kind;
    int pos;
    uint64_t layout;
    uint64_t tag;
    unsigned char *data;    /* segments: u64 size, bytes */
    size_t len, cap;
    uint64_t admitted;      /* host bytes charged to admission (= cap) */
    const pn_qwen4exp_snap_mem *mem;   /* NULL: malloc */
    int data_mem;           /* data came from mem->alloc */
};

pn_qwen4exp_snap *pn_qwen4exp_snap_new(pn_qwen4exp_snap_kind kind, int pos, uint64_t layout) {
    pn_qwen4exp_snap *s = calloc(1, sizeof(*s));
    if (!s)
        return NULL;
    s->kind = kind;
    s->pos = pos;
    s->layout = layout;
    return s;
}

static void data_free(pn_qwen4exp_snap *s) {
    if (s->data_mem)
        s->mem->release(s->mem->ud, s->data);
    else
        free(s->data);
}

void pn_qwen4exp_snap_free(pn_qwen4exp_snap *s) {
    if (!s)
        return;
    data_free(s);
    pn_host_release(s->admitted);
    free(s);
}

void pn_qwen4exp_snap_set_mem(pn_qwen4exp_snap *s, const pn_qwen4exp_snap_mem *mem) {
    if (s)
        s->mem = mem;
}

void pn_qwen4exp_snap_rewind(pn_qwen4exp_snap *s, pn_qwen4exp_snap_kind kind, int pos,
                             uint64_t layout) {
    if (!s)
        return;
    s->kind = kind;
    s->pos = pos;
    s->layout = layout;
    s->tag = 0;
    s->len = 0;
}

/* Storage of cap (> s->cap) bytes, charged to host admission: from mem when it has some, else
 * malloc (realloc in place while both are malloc). 0 or -1. */
static int resize(pn_qwen4exp_snap *s, size_t cap) {
    if (pn_host_admit_hint(cap - s->cap, "Qwen4 session snapshot", Q4SNAP_HINT, NULL, 0) != 0)
        return -1;
    unsigned char *d = s->mem ? s->mem->alloc(s->mem->ud, cap) : NULL;
    const int from_mem = d != NULL;
    if (from_mem || s->data_mem) {
        if (!d)
            d = malloc(cap);
        if (d && s->len)
            memcpy(d, s->data, s->len);
        if (d)
            data_free(s);
    } else {
        d = realloc(s->data, cap);
    }
    if (!d) {
        pn_host_release(cap - s->cap);
        return -1;
    }
    s->admitted += cap - s->cap;
    s->data = d;
    s->data_mem = from_mem;
    s->cap = cap;
    return 0;
}

/* Room for `more` bytes past len, doubling. 0 or -1. */
static int grow(pn_qwen4exp_snap *s, size_t more) {
    if (s->len + more <= s->cap)
        return 0;
    size_t cap = s->cap ? s->cap : (size_t)1 << 16;
    while (cap < s->len + more)
        cap *= 2;
    return resize(s, cap);
}

int pn_qwen4exp_snap_expect(pn_qwen4exp_snap *s, size_t bytes) {
    if (!s)
        return -1;
    return s->len + bytes <= s->cap ? 0 : resize(s, s->len + bytes);
}

void *pn_qwen4exp_snap_reserve(pn_qwen4exp_snap *s, size_t n) {
    const uint64_t size = n;
    if (!s || grow(s, sizeof(size) + n) != 0)
        return NULL;
    memcpy(s->data + s->len, &size, sizeof(size));
    void *at = s->data + s->len + sizeof(size);
    s->len += sizeof(size) + n;
    return at;
}

int pn_qwen4exp_snap_append(pn_qwen4exp_snap *s, const void *src, size_t n) {
    void *at = pn_qwen4exp_snap_reserve(s, n);
    if (!at)
        return -1;
    if (n)
        memcpy(at, src, n);
    return 0;
}

void pn_qwen4exp_snap_read_begin(pn_qwen4exp_snap_reader *r, const pn_qwen4exp_snap *s) {
    r->snap = s;
    r->at = 0;
}

const void *pn_qwen4exp_snap_next(pn_qwen4exp_snap_reader *r, size_t n) {
    const pn_qwen4exp_snap *s = r->snap;
    uint64_t size;
    if (!s || s->len - r->at < sizeof(size))
        return NULL;
    memcpy(&size, s->data + r->at, sizeof(size));
    if (size != n || s->len - r->at - sizeof(size) < n)
        return NULL;
    const void *at = s->data + r->at + sizeof(size);
    r->at += sizeof(size) + n;
    return at;
}

int pn_qwen4exp_snap_read_done(const pn_qwen4exp_snap_reader *r) {
    return r->snap && r->at == r->snap->len;
}

pn_qwen4exp_snap_kind pn_qwen4exp_snap_kind_of(const pn_qwen4exp_snap *s) {
    return s ? s->kind : (pn_qwen4exp_snap_kind)0;
}

int pn_qwen4exp_snap_pos(const pn_qwen4exp_snap *s) { return s ? s->pos : -1; }

uint64_t pn_qwen4exp_snap_layout(const pn_qwen4exp_snap *s) { return s ? s->layout : 0; }

size_t pn_qwen4exp_snap_bytes(const pn_qwen4exp_snap *s) { return s ? s->len : 0; }

void pn_qwen4exp_snap_set_tag(pn_qwen4exp_snap *s, uint64_t tag) {
    if (s)
        s->tag = tag;
}

uint64_t pn_qwen4exp_snap_tag(const pn_qwen4exp_snap *s) { return s ? s->tag : 0; }

uint64_t pn_qwen4exp_snap_layout_key(const int *fields, int n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int i = 0; i < n; i++)
        for (int b = 0; b < 4; b++) {
            h ^= (uint64_t)(((uint32_t)fields[i] >> (8 * b)) & 0xffu);
            h *= 0x100000001b3ull;
        }
    return h;
}

int pn_qwen4exp_snap_serialize(const pn_qwen4exp_snap *s, uint64_t weights_version,
                               unsigned char **bytes_out, size_t *len_out) {
    if (!s || s->kind != PN_QWEN4EXP_SNAP_FULL || !bytes_out || !len_out)
        return -1;
    const size_t len = Q4SNAP_HEADER + s->len;
    if (pn_host_admit_check(len, "Qwen4 session snapshot blob", Q4SNAP_HINT, NULL, 0) != 0)
        return -1;
    unsigned char *b = malloc(len);
    if (!b)
        return -1;
    const uint32_t head[4] = { Q4SNAP_MAGIC, Q4SNAP_VERSION, (uint32_t)s->kind, (uint32_t)s->pos };
    const uint64_t tail[3] = { s->layout, weights_version, (uint64_t)s->len };
    memcpy(b, head, sizeof(head));
    memcpy(b + sizeof(head), tail, sizeof(tail));
    if (s->len)
        memcpy(b + Q4SNAP_HEADER, s->data, s->len);
    *bytes_out = b;
    *len_out = len;
    return 0;
}

/* Every segment size of data[0, len) stays inside it. */
static int segments_ok(const unsigned char *data, size_t len) {
    size_t at = 0;
    while (at < len) {
        uint64_t size;
        if (len - at < sizeof(size))
            return 0;
        memcpy(&size, data + at, sizeof(size));
        if (size > len - at - sizeof(size))
            return 0;
        at += sizeof(size) + (size_t)size;
    }
    return 1;
}

pn_qwen4exp_snap *pn_qwen4exp_snap_deserialize(const unsigned char *bytes, size_t len,
                                               uint64_t *weights_version_out) {
    uint32_t head[4];
    uint64_t tail[3];
    if (!bytes || len < Q4SNAP_HEADER)
        return NULL;
    memcpy(head, bytes, sizeof(head));
    memcpy(tail, bytes + sizeof(head), sizeof(tail));
    if (head[0] != Q4SNAP_MAGIC || head[1] != Q4SNAP_VERSION ||
        head[2] != (uint32_t)PN_QWEN4EXP_SNAP_FULL || (int32_t)head[3] <= 0 ||
        tail[2] != (uint64_t)(len - Q4SNAP_HEADER) ||
        !segments_ok(bytes + Q4SNAP_HEADER, len - Q4SNAP_HEADER))
        return NULL;
    pn_qwen4exp_snap *s = pn_qwen4exp_snap_new(PN_QWEN4EXP_SNAP_FULL, (int)head[3], tail[0]);
    if (!s || pn_qwen4exp_snap_expect(s, len - Q4SNAP_HEADER) != 0) {
        pn_qwen4exp_snap_free(s);
        return NULL;
    }
    s->len = len - Q4SNAP_HEADER;
    if (s->len)
        memcpy(s->data, bytes + Q4SNAP_HEADER, s->len);
    if (weights_version_out)
        *weights_version_out = tail[1];
    return s;
}
