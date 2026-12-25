/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3asr_convert.c
 * @brief  Qwen3-ASR converter driver: tied-head check, tensor table (HF names minus `thinker.`, GGUF dim
 *         order), metadata, every tensor's BF16 bytes streamed from the mmapped shards, output sha256.
 *         Also the `moltra-convert qwen3-asr` command.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "qwen3asr_convert.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf_stream_write.h"
#include "qwen3asr_convert_internal.h"

#define CHUNK_BYTES ((size_t)64 << 20)
#define EMBED_NAME Q3A_PREFIX "model.embed_tokens.weight"
#define HEAD_NAME Q3A_PREFIX "lm_head.weight"

/* 1 when the head is byte-equal to the embedding, 0 when it differs or one is missing. */
static int head_is_tied(const q3a_model *m)
{
    fs_tensor_info *ie = NULL, *ih = NULL;
    const void *e = q3a_tensor(m, EMBED_NAME, &ie), *h = q3a_tensor(m, HEAD_NAME, &ih);
    int tied = e && h && ie->data_size == ih->data_size && ie->dtype == ih->dtype &&
               memcmp(e, h, ie->data_size) == 0;
    fs_free_info(ie);
    fs_free_info(ih);
    return tied;
}

/* The output table; skips the head when deduplicated. Returns the count, or -1 (stderr). */
static int build_table(const q3a_model *m, int skip_head, pn_gguf_stream_tensor *tab, char (*out_names)[96],
                       const char **src)
{
    const size_t plen = strlen(Q3A_PREFIX);
    int n = 0;
    for (int i = 0; i < m->n_names; i++) {
        const char *name = m->names[i];
        if (skip_head && strcmp(name, HEAD_NAME) == 0)
            continue;
        fs_tensor_info *info = NULL;
        const void *data = q3a_tensor(m, name, &info);
        int ok = data && strncmp(name, Q3A_PREFIX, plen) == 0 && info->dtype == FS_DTYPE_BF16 && info->ndim >= 1 &&
                 info->ndim <= 4;
        ok = ok && q3a_gguf_name(name + plen, out_names[n], sizeof(out_names[n])) == 0;
        if (ok) {
            tab[n].name = out_names[n];
            src[n] = name;
            tab[n].n_dims = (uint32_t)info->ndim;
            for (int d = 0; d < 4; d++)
                tab[n].dims[d] = d < info->ndim ? (uint64_t)info->shape[info->ndim - 1 - d] : 1;
            tab[n].type = GGUF_QUANT_BF16;
            n++;
        }
        fs_free_info(info);
        if (!ok) {
            fprintf(stderr, "qwen3asr_convert: %s is not a BF16 tensor under %s (1-4 dims)\n", name, Q3A_PREFIX);
            return -1;
        }
    }
    return n;
}

static int stream_tensors(const q3a_model *m, const char *const *src, int n, pn_gguf_stream *w)
{
    for (int i = 0; i < n; i++) {
        fs_tensor_info *info = NULL;
        const unsigned char *data = q3a_tensor(m, src[i], &info);
        size_t total = info ? info->data_size : 0;
        fs_free_info(info);
        if (!data)
            return -1;
        for (size_t off = 0; off < total; off += CHUNK_BYTES) {
            size_t len = total - off < CHUNK_BYTES ? total - off : CHUNK_BYTES;
            if (pn_gguf_stream_write(w, data + off, len) != 0)
                return -1;
        }
    }
    return 0;
}

int pn_qwen3asr_convert(const pn_q3asr_conv_opts *o)
{
    if (!o || !o->model_dir || !o->out)
        return -1;
    q3a_model m;
    if (q3a_model_open(&m, o->model_dir) != 0)
        return -1;
    ft_gguf_kv_buffer kv = { 0 };
    pn_gguf_stream *w = NULL;
    int rc = -1, tied = head_is_tied(&m);
    pn_gguf_stream_tensor *tab = calloc((size_t)m.n_names, sizeof(*tab));
    char (*names)[96] = calloc((size_t)m.n_names, sizeof(*names));
    const char **src = calloc((size_t)m.n_names, sizeof(*src));
    int n = tab && names && src ? build_table(&m, tied && !o->keep_head, tab, names, src) : -1;
    if (n < 0 || q3a_metadata(&m, o, tied, &kv) != 0)
        goto out;
    printf("tied_head %s, %d tensors%s\n", tied ? "yes" : "no", n, tied && !o->keep_head ? " (head left out)" : "");
    if (o->metadata_only)
        n = 0;
    if (!(w = pn_gguf_stream_open(o->out, &kv, tab, (uint64_t)n)) || stream_tensors(&m, src, n, w) != 0)
        goto out;
    rc = pn_gguf_stream_close(w);
    w = NULL;
    char hex[65];
    if (rc == 0 && (rc = q3a_sha256_file(o->out, hex)) == 0)
        printf("%s  %s\n", hex, o->out);
out:
    if (w)
        pn_gguf_stream_close(w);
    if (rc != 0)
        fprintf(stderr, "qwen3asr_convert: writing %s failed\n", o->out);
    free(tab);
    free(names);
    free((void *)src);
    ft_gguf_kv_free(&kv);
    q3a_model_close(&m);
    return rc;
}

int pn_qwen3asr_convert_main(int argc, char **argv)
{
    pn_q3asr_conv_opts o = { 0 };
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--keep-head") == 0)
            o.keep_head = 1;
        else if (strcmp(argv[i], "--metadata-only") == 0)
            o.metadata_only = 1;
        else if (strcmp(argv[i], "--source") == 0 && i + 1 < argc)
            o.source = argv[++i];
        else if (!o.model_dir)
            o.model_dir = argv[i];
        else if (!o.out)
            o.out = argv[i];
        else
            o.model_dir = NULL;
    }
    if (!o.model_dir || !o.out) {
        fprintf(stderr, "usage: moltra-convert qwen3-asr <hf_dir> <out.gguf> [--source REPO@REV] [--keep-head]\n"
                        "                  [--metadata-only]\n"
                        "  hf_dir holds config.json, preprocessor_config.json, model.safetensors.index.json, the\n"
                        "  shards, vocab.json, merges.txt, tokenizer_config.json, chat_template.json. Prints the\n"
                        "  sha256 of every shard and of the output.\n");
        return 2;
    }
    return pn_qwen3asr_convert(&o) == 0 ? 0 : 1;
}
