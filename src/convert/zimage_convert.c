/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_convert.c
 * @brief  Z-Image converter driver: plan, metadata, stream every tensor as BF16 (BF16 sources
 *         copied, F32 sources narrowed only when exact), then the output's sha256.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "zimage_convert.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tt/convert/ft_sha256.h"

#include "../formats/gguf_stream_write.h"
#include "zimage_convert_internal.h"

#define CHUNK_VALUES ((size_t)16 << 20)   /* 32 MB of BF16 per write */

/* Narrow F32 values to BF16; -1 (with the first bad index) when any has non-zero low bits. */
static int narrow_exact(const uint32_t *src, uint16_t *dst, size_t n, size_t *bad_at) {
    for (size_t i = 0; i < n; i++) {
        if (src[i] & 0xffffu) {
            *bad_at = i;
            return -1;
        }
        dst[i] = (uint16_t)(src[i] >> 16);
    }
    return 0;
}

static int write_tensor(const zic_model *m, const zic_out *t, pn_gguf_stream *w, uint16_t *buf) {
    fs_file *f = m->part[t->part].shards[t->shard];
    fs_tensor_info *info = fs_get_info(f, t->src);
    const void *data = info ? fs_get_data(f, t->src) : NULL;
    int rc = data ? 0 : -1;
    const size_t elem = t->src_dtype == FS_DTYPE_F32 ? 4 : 2;
    const size_t n = info ? info->data_size / elem : 0;
    for (size_t at = 0; rc == 0 && at < n; at += CHUNK_VALUES) {
        const size_t k = n - at < CHUNK_VALUES ? n - at : CHUNK_VALUES;
        if (t->src_dtype == FS_DTYPE_BF16) {
            rc = pn_gguf_stream_write(w, (const uint16_t *)data + at, k * 2);
            continue;
        }
        size_t bad = 0;
        if (narrow_exact((const uint32_t *)data + at, buf, k, &bad) != 0) {
            fprintf(stderr, "zimage_convert: %s value %zu is not exactly bf16; refusing to round\n", t->src,
                    at + bad);
            rc = -1;
        } else {
            rc = pn_gguf_stream_write(w, buf, k * 2);
        }
    }
    if (!data)
        fprintf(stderr, "zimage_convert: cannot read %s\n", t->src);
    fs_free_info(info);
    return rc;
}

static int print_sha256(const char *path) {
    FILE *f = fopen(path, "rb");
    unsigned char *buf = f ? malloc((size_t)8 << 20) : NULL;
    if (!buf) {
        if (f)
            fclose(f);
        return -1;
    }
    ft_sha256_ctx ctx;
    unsigned char dig[FT_SHA256_BYTES];
    char hex[2 * FT_SHA256_BYTES + 1];
    size_t n;
    ft_sha256_init(&ctx);
    while ((n = fread(buf, 1, (size_t)8 << 20, f)) > 0)
        ft_sha256_update(&ctx, buf, n);
    ft_sha256_final(&ctx, dig);
    ft_sha256_hex(dig, hex);
    printf("%s  %s\n", hex, path);
    free(buf);
    fclose(f);
    return 0;
}

/* Two output tensors with one name would make a file no reader can use. */
static int names_unique(const zic_plan *p) {
    for (int i = 0; i < p->n; i++) {
        for (int j = i + 1; j < p->n; j++) {
            if (strcmp(p->t[i].name, p->t[j].name) == 0) {
                fprintf(stderr, "zimage_convert: two sources map to %s\n", p->t[i].name);
                return -1;
            }
        }
    }
    return 0;
}

int pn_zimage_convert(const pn_zimconv_opts *o) {
    zic_model m;
    zic_plan p = { 0 };
    ft_gguf_kv_buffer kv = { 0 };
    pn_gguf_stream_tensor *tab = NULL;
    pn_gguf_stream *w = NULL;
    uint16_t *buf = NULL;
    int rc = -1;
    if (!o || !o->hf_dir || !o->out_path || zic_model_open(&m, o->hf_dir) != 0)
        return -1;
    if (zic_plan_build(&m, &p) != 0 || names_unique(&p) != 0 || zic_metadata(&m, o, &kv) != 0)
        goto out;
    const int n = o->metadata_only ? 0 : p.n;
    tab = calloc((size_t)(p.n ? p.n : 1), sizeof(*tab));
    buf = malloc(CHUNK_VALUES * sizeof(*buf));
    if (!tab || !buf)
        goto out;
    for (int i = 0; i < n; i++) {
        tab[i].name = p.t[i].name;
        tab[i].n_dims = p.t[i].n_dims;
        memcpy(tab[i].dims, p.t[i].dims, sizeof(tab[i].dims));
        tab[i].type = GGUF_QUANT_BF16;
    }
    w = pn_gguf_stream_open(o->out_path, &kv, tab, (uint64_t)n);
    if (!w)
        goto out;
    for (int i = 0; i < n; i++)
        if (write_tensor(&m, &p.t[i], w, buf) != 0)
            goto out;
    rc = pn_gguf_stream_close(w);
    w = NULL;
    if (rc == 0) {
        fprintf(stderr, "zimage_convert: %d tensors written, %d dropped\n", n, p.dropped);
        rc = print_sha256(o->out_path);
    }
out:
    if (w)
        pn_gguf_stream_close(w);
    if (rc != 0)
        fprintf(stderr, "zimage_convert: writing %s failed\n", o->out_path);
    free(tab);
    free(buf);
    ft_gguf_kv_free(&kv);
    zic_plan_free(&p);
    zic_model_close(&m);
    return rc;
}
