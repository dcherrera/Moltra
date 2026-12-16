/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_convert.c
 * @brief  Qwen4 converter driver: plan, metadata, stream every tensor in row chunks through
 *         the encoder, then the sha256 of each output.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "qwen4exp_convert.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tt/convert/ft_sha256.h"

#include "../formats/gguf_encode.h"
#include "../formats/gguf_kv_write.h"
#include "../formats/gguf_stream_write.h"
#include "qwen4exp_convert_internal.h"

#define CHUNK_FLOATS ((uint64_t)16 << 20)   /* 64 MB of F32 per produce call */

static int write_tensor(const q4c_model *m, const q4c_out *t, pn_gguf_stream *w, float *buf,
                        void *enc) {
    uint64_t rows = 1;
    for (uint32_t d = 1; d < t->n_dims; d++)
        rows *= t->dims[d];
    const uint64_t L = t->dims[0];
    const uint64_t per = CHUNK_FLOATS / L ? CHUNK_FLOATS / L : 1;
    for (uint64_t r = 0; r < rows; r += per) {
        const uint64_t n = r + per < rows ? per : rows - r;
        const size_t cnt = (size_t)(n * L);
        if (q4c_produce_rows(m, t, r, n, buf) != 0)
            return -1;
        const void *out = buf;
        size_t bytes = cnt * sizeof(float);
        if (t->type == GGUF_QUANT_BF16) {
            pn_encode_bf16(buf, enc, cnt);
            out = enc;
            bytes = cnt * 2;
        } else if (t->type == GGUF_QUANT_Q8_0) {
            if (pn_encode_q8_0(buf, enc, cnt) != 0)
                return -1;
            out = enc;
            bytes = cnt / 32 * PN_Q8_0_BLOCK_BYTES;
        }
        if (pn_gguf_stream_write(w, out, bytes) != 0)
            return -1;
    }
    return 0;
}

static void split_keys(ft_gguf_kv_buffer *kv, uint16_t no, int32_t total) {
    const uint16_t count = 2;
    pn_gguf_kv_add_scalar(kv, "split.no", GGUF_TYPE_UINT16, &no);
    pn_gguf_kv_add_scalar(kv, "split.count", GGUF_TYPE_UINT16, &count);
    pn_gguf_kv_add_scalar(kv, "split.tensors.count", GGUF_TYPE_INT32, &total);
}

static int sha256_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return -1;
    ft_sha256_ctx ctx;
    unsigned char dig[FT_SHA256_BYTES];
    char hex[2 * FT_SHA256_BYTES + 1];
    size_t n;
    unsigned char *buf = malloc((size_t)8 << 20);
    if (!buf) {
        fclose(f);
        return -1;
    }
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

/* One output file: kind 0 trunk, 1 engram shard, 2 MTP. split_no < 0: not a split. */
static int write_file(const q4c_model *m, const pn_q4conv_opts *o, const char *path, int kind,
                      int split_no, int32_t *split_total) {
    q4c_plan p = {0};
    ft_gguf_kv_buffer kv = {0};
    pn_gguf_stream_tensor *tab = NULL;
    pn_gguf_stream *w = NULL;
    float *buf = NULL;
    void *enc = NULL;
    int rc = -1;
    const int plan_rc = kind == 1 ? q4c_plan_engram(m, o->mode, &p)
                      : kind == 2 ? q4c_plan_mtp(m, o->mode, &p)
                                  : q4c_plan_trunk(m, o->mode, split_no < 0 && !o->metadata_only, &p);
    if (plan_rc != 0 || q4c_metadata(m, o->mode, kind, &kv) != 0)
        goto out;
    if (split_no == 0)
        *split_total = p.n + 1;
    if (split_no >= 0)
        split_keys(&kv, (uint16_t)split_no, *split_total);
    const int n = o->metadata_only ? 0 : p.n;
    tab = calloc((size_t)(p.n ? p.n : 1), sizeof(*tab));
    buf = malloc(CHUNK_FLOATS * sizeof(float) + 64);
    enc = malloc(CHUNK_FLOATS * sizeof(float) + 64);
    if (!tab || !buf || !enc)
        goto out;
    for (int i = 0; i < n; i++) {
        tab[i].name = p.t[i].name;
        tab[i].n_dims = p.t[i].n_dims;
        memcpy(tab[i].dims, p.t[i].dims, sizeof(tab[i].dims));
        tab[i].type = p.t[i].type;
    }
    w = pn_gguf_stream_open(path, &kv, tab, (uint64_t)n);
    if (!w)
        goto out;
    for (int i = 0; i < n; i++)
        if (write_tensor(m, &p.t[i], w, buf, enc) != 0)
            goto out;
    rc = pn_gguf_stream_close(w);
    w = NULL;
    if (rc == 0)
        rc = sha256_file(path);
out:
    if (w)
        pn_gguf_stream_close(w);
    if (rc != 0)
        fprintf(stderr, "qwen4exp_convert: writing %s failed\n", path);
    free(tab);
    free(buf);
    free(enc);
    ft_gguf_kv_free(&kv);
    q4c_plan_free(&p);
    return rc;
}

int pn_qwen4exp_convert(const pn_q4conv_opts *o) {
    q4c_model m;
    int32_t total = 0;
    if (!o || !o->model_dir || (!o->out_trunk && (!o->out_mtp || o->out_engram)) ||
        q4c_model_open(&m, o->model_dir) != 0)
        return -1;
    /* no trunk: the MTP file alone */
    int rc = o->out_trunk ? write_file(&m, o, o->out_trunk, 0, o->out_engram ? 0 : -1, &total) : 0;
    if (rc == 0 && o->out_engram && !o->metadata_only)
        rc = write_file(&m, o, o->out_engram, 1, 1, &total);
    if (rc == 0 && o->out_mtp && !o->metadata_only && m.cfg.mtp_layers > 0)
        rc = write_file(&m, o, o->out_mtp, 2, -1, &total);
    q4c_model_close(&m);
    return rc;
}
