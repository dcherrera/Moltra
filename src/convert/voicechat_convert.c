/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   voicechat_convert.c
 * @brief  VoiceChat converter driver: the tensor table (GGUF names, dims in GGUF order, BF16 or F32), metadata,
 *         every tensor streamed from the mmapped checkpoint (BF16 cast chunk by chunk, source pages released
 *         behind), output sha256. Also `moltra-convert voicechat`.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "voicechat_convert.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "../formats/gguf_stream_write.h"
#include "voicechat_convert_internal.h"

#define CHUNK_ELEMS ((size_t)8 << 20)

/* torch's float -> bfloat16: round to nearest even, NaN kept quiet. */
static uint16_t bf16_rne(uint32_t bits)
{
    if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu))
        return (uint16_t)((bits >> 16) | 0x0040u);
    return (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

/* Drop the pages of the (file-backed, read-only) checkpoint mapping behind the writer. */
static void release(const void *p, size_t n)
{
    long pg = sysconf(_SC_PAGESIZE);
    if (!p || !n || pg <= 0)
        return;
    uintptr_t a = (uintptr_t)p & ~(uintptr_t)(pg - 1);
    madvise((void *)a, (uintptr_t)p + n - a, MADV_DONTNEED);
}

/* The table: every tensor-stored source (I64 buffers go to metadata). Returns the count, or -1 (stderr). */
static int build_table(const vcc_model *m, pn_gguf_stream_tensor *tab, char (*names)[VC_GGUF_NAME_MAX],
                       const char **src)
{
    int n = 0;
    for (int i = 0; i < m->n_names; i++) {
        fs_tensor_info *info = fs_get_info(m->st, m->names[i]);
        int ok = info && (info->dtype == FS_DTYPE_F32 || info->dtype == FS_DTYPE_I64) && info->ndim <= 4 &&
                 vcc_gguf_name(m->names[i], names[n], sizeof(names[n])) == 0;
        if (ok && vcc_storage_of(m->names[i], info->dtype) != VCC_META_I32) {
            vcc_storage st = vcc_storage_of(m->names[i], info->dtype);
            tab[n].name = names[n];
            src[n] = m->names[i];
            tab[n].n_dims = info->ndim ? (uint32_t)info->ndim : 1; /* a scalar is one element */
            for (int d = 0; d < 4; d++)
                tab[n].dims[d] = d < info->ndim ? (uint64_t)info->shape[info->ndim - 1 - d] : 1;
            tab[n].type = st == VCC_BF16 ? GGUF_QUANT_BF16 : GGUF_QUANT_F32;
            n++;
        }
        fs_free_info(info);
        if (!ok) {
            fprintf(stderr, "voicechat_convert: %s: not an F32 / I64 tensor of a known part (<= 4 dims)\n",
                    m->names[i]);
            return -1;
        }
    }
    return n;
}

static int stream_tensors(const vcc_model *m, const pn_gguf_stream_tensor *tab, const char *const *src, int n,
                          pn_gguf_stream *w)
{
    uint16_t *buf = malloc(CHUNK_ELEMS * sizeof(uint16_t));
    int rc = buf ? 0 : -1;
    for (int i = 0; i < n && rc == 0; i++) {
        fs_tensor_info *info = fs_get_info(m->st, src[i]);
        const unsigned char *data = fs_get_data(m->st, src[i]);
        size_t bytes = info ? info->data_size : 0;
        fs_free_info(info);
        if (!data)
            rc = -1;
        if (tab[i].type == GGUF_QUANT_F32) {
            for (size_t off = 0; rc == 0 && off < bytes; off += 4 * CHUNK_ELEMS) {
                size_t len = bytes - off < 4 * CHUNK_ELEMS ? bytes - off : 4 * CHUNK_ELEMS;
                rc = pn_gguf_stream_write(w, data + off, len);
            }
        } else {
            size_t elems = bytes / 4;
            for (size_t e = 0; rc == 0 && e < elems; e += CHUNK_ELEMS) {
                size_t k = elems - e < CHUNK_ELEMS ? elems - e : CHUNK_ELEMS;
                for (size_t j = 0; j < k; j++) {
                    uint32_t bits;
                    memcpy(&bits, data + 4 * (e + j), 4);
                    buf[j] = bf16_rne(bits);
                }
                rc = pn_gguf_stream_write(w, buf, k * sizeof(uint16_t));
            }
        }
        release(data, bytes);
    }
    free(buf);
    return rc;
}

int pn_voicechat_convert(const pn_vc_conv_opts *o)
{
    if (!o || !o->model_dir || !o->llm_dir || !o->out)
        return -1;
    vcc_model m;
    if (vcc_model_open(&m, o->model_dir, o->llm_dir) != 0)
        return -1;
    ft_gguf_kv_buffer kv = {0};
    pn_gguf_stream *w = NULL;
    int rc = -1;
    size_t cap = (size_t)(m.n_names > 0 ? m.n_names : 1);
    pn_gguf_stream_tensor *tab = calloc(cap, sizeof(*tab));
    char (*names)[VC_GGUF_NAME_MAX] = calloc(cap, sizeof(*names));
    const char **src = calloc(cap, sizeof(*src));
    int n = tab && names && src ? build_table(&m, tab, names, src) : -1;
    if (n < 0 || vcc_metadata(&m, o, &kv) != 0)
        goto out;
    printf("%d tensors (%d source, the rest as metadata)\n", n, m.n_names);
    if (o->metadata_only)
        n = 0;
    if (!(w = pn_gguf_stream_open(o->out, &kv, tab, (uint64_t)n)) || stream_tensors(&m, tab, src, n, w) != 0)
        goto out;
    rc = pn_gguf_stream_close(w);
    w = NULL;
    char hex[65];
    if (rc == 0 && (rc = vcc_sha256_file(o->out, hex)) == 0)
        printf("%s  %s\n", hex, o->out);
out:
    if (w)
        pn_gguf_stream_close(w);
    if (rc != 0)
        fprintf(stderr, "voicechat_convert: writing %s failed\n", o->out);
    free(tab);
    free(names);
    free((void *)src);
    ft_gguf_kv_free(&kv);
    vcc_model_close(&m);
    return rc;
}

int pn_voicechat_convert_main(int argc, char **argv)
{
    pn_vc_conv_opts o = {0};
    int bad = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--metadata-only") == 0)
            o.metadata_only = 1;
        else if (strcmp(argv[i], "--source") == 0 && i + 1 < argc)
            o.source = argv[++i];
        else if (strcmp(argv[i], "--llm-source") == 0 && i + 1 < argc)
            o.llm_source = argv[++i];
        else if (!o.model_dir)
            o.model_dir = argv[i];
        else if (!o.llm_dir)
            o.llm_dir = argv[i];
        else if (!o.out)
            o.out = argv[i];
        else
            bad = 1;
    }
    if (bad || !o.model_dir || !o.llm_dir || !o.out) {
        fprintf(stderr, "usage: moltra-convert voicechat <model_dir> <llm_dir> <out.gguf> [--source REPO@REV]\n"
                        "                  [--llm-source REPO@REV] [--metadata-only]\n"
                        "  model_dir holds config.json, model.safetensors, rnnt_tokenizer/; llm_dir the LLM's\n"
                        "  config.json + tokenizer.json. Prints the sha256 of every source and of the output.\n");
        return 2;
    }
    return pn_voicechat_convert(&o) == 0 ? 0 : 1;
}
