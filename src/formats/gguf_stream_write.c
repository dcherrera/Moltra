/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   gguf_stream_write.c
 * @brief  Streaming GGUF v3 writer.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "gguf_stream_write.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gguf_dequant.h"

#define ALIGN 32u

struct pn_gguf_stream {
    FILE *fp;
    uint64_t *sizes;
    uint64_t n, cur, done;   /* tensor index, bytes written into it */
    char *path;
};

static uint64_t align_up(uint64_t x) { return (x + ALIGN - 1) / ALIGN * ALIGN; }

static int put(FILE *fp, const void *p, size_t n) { return fwrite(p, 1, n, fp) == n ? 0 : -1; }

static int put_u32(FILE *fp, uint32_t v) { return put(fp, &v, 4); }

static int put_u64(FILE *fp, uint64_t v) { return put(fp, &v, 8); }

static int pad(FILE *fp, uint64_t n) {
    static const uint8_t zeros[ALIGN] = {0};
    return n ? put(fp, zeros, (size_t)n) : 0;
}

static int write_table(pn_gguf_stream *w, const pn_gguf_stream_tensor *t) {
    uint64_t off = 0;
    for (uint64_t i = 0; i < w->n; i++) {
        uint64_t numel = 1;
        for (uint32_t d = 0; d < t[i].n_dims; d++)
            numel *= t[i].dims[d];
        const int blk = pn_gguf_block_size(t[i].type);
        if (blk <= 0 || t[i].n_dims < 1 || t[i].n_dims > 4 || t[i].dims[0] % (uint64_t)blk) {
            fprintf(stderr, "gguf_stream: tensor %s: bad type or row length\n", t[i].name);
            return -1;
        }
        w->sizes[i] = pn_gguf_type_size(t[i].type, (size_t)numel);
        const uint64_t len = strlen(t[i].name);
        if (put_u64(w->fp, len) || put(w->fp, t[i].name, (size_t)len) || put_u32(w->fp, t[i].n_dims) ||
            put(w->fp, t[i].dims, t[i].n_dims * sizeof(uint64_t)) || put_u32(w->fp, (uint32_t)t[i].type) ||
            put_u64(w->fp, off))
            return -1;
        off = align_up(off + w->sizes[i]);
    }
    return 0;
}

pn_gguf_stream *pn_gguf_stream_open(const char *path, const ft_gguf_kv_buffer *kv,
                                    const pn_gguf_stream_tensor *tensors, uint64_t n) {
    pn_gguf_stream *w = calloc(1, sizeof(*w));
    if (!w)
        return NULL;
    w->n = n;
    w->sizes = calloc(n ? n : 1, sizeof(uint64_t));
    w->path = strdup(path);
    w->fp = fopen(path, "wb");
    if (!w->sizes || !w->path || !w->fp || kv->failed)
        goto fail;
    if (put(w->fp, "GGUF", 4) || put_u32(w->fp, 3) || put_u64(w->fp, n) || put_u64(w->fp, kv->count) ||
        (kv->used && put(w->fp, kv->bytes, kv->used)) || write_table(w, tensors))
        goto fail;
    const long pos = ftell(w->fp);
    if (pos < 0 || pad(w->fp, align_up((uint64_t)pos) - (uint64_t)pos))
        goto fail;
    return w;

fail:
    fprintf(stderr, "gguf_stream: cannot write the header of %s\n", path);
    if (w->fp)
        fclose(w->fp);
    free(w->sizes);
    free(w->path);
    free(w);
    return NULL;
}

int pn_gguf_stream_write(pn_gguf_stream *w, const void *data, size_t bytes) {
    if (w->cur >= w->n || w->done + bytes > w->sizes[w->cur]) {
        fprintf(stderr, "gguf_stream: %s: write past tensor %llu\n", w->path,
                (unsigned long long)w->cur);
        return -1;
    }
    if (bytes && put(w->fp, data, bytes))
        return -1;
    w->done += bytes;
    while (w->cur < w->n && w->done == w->sizes[w->cur]) {
        if (pad(w->fp, align_up(w->sizes[w->cur]) - w->sizes[w->cur]))
            return -1;
        w->cur++;
        w->done = 0;
    }
    return 0;
}

uint64_t pn_gguf_stream_remaining(const pn_gguf_stream *w) {
    return w->cur < w->n ? w->sizes[w->cur] - w->done : 0;
}

int pn_gguf_stream_close(pn_gguf_stream *w) {
    int rc = 0;
    if (w->cur != w->n) {
        fprintf(stderr, "gguf_stream: %s: %llu of %llu tensors complete\n", w->path,
                (unsigned long long)w->cur, (unsigned long long)w->n);
        rc = -1;
    }
    if (fclose(w->fp) != 0)
        rc = -1;
    free(w->sizes);
    free(w->path);
    free(w);
    return rc;
}
