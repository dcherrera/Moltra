/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_convert.c
 * @brief  RIFE 4.25 torch checkpoint -> f32 GGUF (rife_convert.h).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */

#include "rife_convert.h"

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf.h"
#include "../formats/gguf_kv_write.h"
#include "../formats/gguf_stream_write.h"
#include "../models/rife_arch.h"
#include "pth/pth.h"
#include "tt/convert/ft_sha256.h"

#define RIFE_VERSION "4.25"

static int fail(char *err, size_t cap, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    if (err && cap)
        vsnprintf(err, cap, fmt, ap);
    va_end(ap);
    return -1;
}

static int sha256_file(const char *path, char hex[65])
{
    FILE *f = fopen(path, "rb");
    unsigned char *buf = malloc((size_t)1 << 20);
    if (!f || !buf) {
        if (f)
            fclose(f);
        free(buf);
        return -1;
    }
    ft_sha256_ctx ctx;
    unsigned char dig[FT_SHA256_BYTES];
    size_t n;
    ft_sha256_init(&ctx);
    while ((n = fread(buf, 1, (size_t)1 << 20, f)) > 0)
        ft_sha256_update(&ctx, buf, n);
    int rc = ferror(f) ? -1 : 0;
    ft_sha256_final(&ctx, dig);
    ft_sha256_hex(dig, hex);
    free(buf);
    fclose(f);
    return rc;
}

static const char *bare_name(const char *name)
{
    return strncmp(name, "module.", 7) == 0 ? name + 7 : name;
}

/* IFNet_HDv3.py builds two modules its forward never calls (training-time distillation: teacher, caltime); the
 * official checkpoint carries their 40 tensors, the GGUF leaves them out. */
static int training_only(const char *name)
{
    return strncmp(name, "teacher.", 8) == 0 || strncmp(name, "caltime.", 8) == 0;
}

/* src[i] = the checkpoint tensor for spec i; every spec matched exactly once, nothing extra but the
 * training-only modules. */
static int match_tensors(const pt_file *f, const pn_rife_tensor_spec *spec, const pt_tensor **src, char *err,
                         size_t cap)
{
    int n = pt_tensor_count(f), skipped = 0;
    for (int k = 0; k < n; k++)
        skipped += training_only(bare_name(pt_tensor_at(f, k)->name));
    if (n - skipped != PN_RIFE_TENSORS)
        return fail(err, cap, "checkpoint has %d tensors besides %d training-only, RIFE %s has %d", n - skipped,
                    skipped, RIFE_VERSION, PN_RIFE_TENSORS);
    if (skipped)
        fprintf(stderr, "rife_convert: leaving out %d training-only tensors (teacher, caltime)\n", skipped);
    for (int i = 0; i < PN_RIFE_TENSORS; i++)
        src[i] = NULL;
    for (int k = 0; k < n; k++) {
        const pt_tensor *t = pt_tensor_at(f, k);
        const char *name = bare_name(t->name);
        if (training_only(name))
            continue;
        int i = 0;
        while (i < PN_RIFE_TENSORS && strcmp(spec[i].name, name) != 0)
            i++;
        if (i == PN_RIFE_TENSORS)
            return fail(err, cap, "unexpected tensor %s", t->name);
        if (src[i])
            return fail(err, cap, "tensor %s appears twice", name);
        if (t->dtype != FS_DTYPE_F32)
            return fail(err, cap, "%s is not f32", name);
        int ok = t->ndim == spec[i].ndim;
        for (int d = 0; ok && d < t->ndim; d++)
            ok = t->shape[d] == spec[i].shape[d];
        if (!ok)
            return fail(err, cap, "%s has the wrong shape", name);
        src[i] = t;
    }
    return 0;
}

static void metadata(ft_gguf_kv_buffer *kv, const char *src_sha)
{
    int32_t scales[PN_RIFE_BLOCKS], chans[PN_RIFE_BLOCKS];
    for (int b = 0; b < PN_RIFE_BLOCKS; b++) {
        scales[b] = pn_rife_scale_list[b];
        chans[b] = pn_rife_block_channels[b];
    }
    uint32_t pad = PN_RIFE_PAD_TO;
    ft_gguf_kv_add_string(kv, "general.architecture", "rife");
    ft_gguf_kv_add_string(kv, "general.name", "RIFE " RIFE_VERSION);
    ft_gguf_kv_add_string(kv, "general.license", "mit");
    ft_gguf_kv_add_string(kv, "rife.version", RIFE_VERSION);
    pn_gguf_kv_add_arr(kv, "rife.scale_list", GGUF_TYPE_INT32, scales, PN_RIFE_BLOCKS);
    pn_gguf_kv_add_arr(kv, "rife.block_channels", GGUF_TYPE_INT32, chans, PN_RIFE_BLOCKS);
    pn_gguf_kv_add_scalar(kv, "rife.pad_to", GGUF_TYPE_UINT32, &pad);
    ft_gguf_kv_add_string(kv, "rife.source.sha256", src_sha);
}

int pn_rife_convert(const char *pkl, const char *out, char *err, size_t cap)
{
    if (!pkl || !out)
        return fail(err, cap, "no input or output path");
    char src_sha[65], out_sha[65];
    if (sha256_file(pkl, src_sha) != 0)
        return fail(err, cap, "cannot read %s", pkl);

    char perr[256] = "";
    pt_file *f = pt_open_ex(pkl, PT_OPEN_STRICT, perr, sizeof(perr));
    if (!f)
        return fail(err, cap, "%s", perr);

    pn_rife_tensor_spec spec[PN_RIFE_TENSORS];
    const pt_tensor *src[PN_RIFE_TENSORS];
    pn_gguf_stream_tensor tab[PN_RIFE_TENSORS];
    ft_gguf_kv_buffer kv = { 0 };
    pn_gguf_stream *w = NULL;
    int rc = -1;
    pn_rife_expected(spec);
    if (match_tensors(f, spec, src, err, cap) != 0)
        goto out;
    for (int i = 0; i < PN_RIFE_TENSORS; i++) {
        tab[i].name = spec[i].name;
        tab[i].n_dims = (uint32_t)spec[i].ndim;
        for (int d = 0; d < 4; d++)
            tab[i].dims[d] = d < spec[i].ndim ? (uint64_t)spec[i].shape[spec[i].ndim - 1 - d] : 1;
        tab[i].type = GGUF_QUANT_F32;
    }
    metadata(&kv, src_sha);
    if (kv.failed) {
        fail(err, cap, "out of memory");
        goto out;
    }
    if (!(w = pn_gguf_stream_open(out, &kv, tab, PN_RIFE_TENSORS))) {
        fail(err, cap, "cannot write %s", out);
        goto out;
    }
    for (int i = 0; i < PN_RIFE_TENSORS; i++)
        if (pn_gguf_stream_write(w, src[i]->data, src[i]->data_size) != 0) {
            fail(err, cap, "writing %s failed", out);
            goto out;
        }
    rc = pn_gguf_stream_close(w);
    w = NULL;
    if (rc != 0 || sha256_file(out, out_sha) != 0) {
        rc = fail(err, cap, "writing %s failed", out);
        goto out;
    }
    printf("%s  %s\n%s  %s\n", src_sha, pkl, out_sha, out);
out:
    if (w)
        pn_gguf_stream_close(w);
    ft_gguf_kv_free(&kv);
    pt_close(f);
    return rc;
}

int pn_rife_convert_main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: moltra-convert rife <flownet.pkl> <out.gguf>\n");
        return 2;
    }
    char err[512] = "";
    if (pn_rife_convert(argv[1], argv[2], err, sizeof(err)) != 0) {
        fprintf(stderr, "rife_convert: %s\n", err);
        return 1;
    }
    return 0;
}
