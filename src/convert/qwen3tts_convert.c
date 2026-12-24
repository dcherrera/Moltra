/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_convert.c
 * @brief  Qwen3-TTS-12Hz checkpoint -> one GGUF (`moltra-convert qwen3tts`): open both sources, map names, stream
 *         every tensor as stored.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "qwen3tts_convert.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf_stream_write.h"
#include "qwen3asr_convert_internal.h"
#include "qwen3tts_convert_internal.h"

#define CHUNK_BYTES ((size_t)64 << 20)
#define NAME_CAP 128
#define TALKER "talker."

/* One output tensor: its source file and name, and the output name. */
typedef struct {
    int src;
    const char *name;
    char out[NAME_CAP];
} q3t_entry;

static int open_sources(q3t_model *m, const char *dir)
{
    static const char *const rel[2] = { Q3T_MAIN, Q3T_CODEC };

    memset(m, 0, sizeof(*m));
    snprintf(m->dir, sizeof(m->dir), "%s", dir);
    for (int s = 0; s < 2; s++) {
        char path[1200];
        snprintf(path, sizeof(path), "%s/%s", dir, rel[s]);
        if (!(m->src[s] = fs_open(path)) || q3a_sha256_file(path, m->sha[s]) != 0) {
            fprintf(stderr, "qwen3tts_convert: cannot open %s\n", path);
            return -1;
        }
        printf("%s  %s\n", m->sha[s], path);
    }
    return 0;
}

static void close_sources(q3t_model *m)
{
    for (int s = 0; s < 2; s++)
        if (m->src[s])
            fs_close(m->src[s]);
}

/* Talker decoder layers and final norm -> llama.cpp names; the rest of the model as stored; the codec prefixed. */
static int out_name(int src, const char *name, char *out, size_t cap)
{
    const size_t tl = strlen(TALKER);

    if (src == 1)
        return snprintf(out, cap, "%s%s", Q3T_CODEC_PREFIX, name) < (int)cap ? 0 : -1;
    if (strncmp(name, TALKER "model.layers.", tl + 13) == 0 || strcmp(name, TALKER "model.norm.weight") == 0)
        return q3a_gguf_name(name + tl, out, cap);
    /* the talker is a Qwen3 LM over the codec vocabulary: its codec embedding and head are the token table and
     * the output; text rows come in as embedding overrides */
    if (strcmp(name, TALKER "model.codec_embedding.weight") == 0)
        return snprintf(out, cap, "token_embd.weight") < (int)cap ? 0 : -1;
    if (strcmp(name, TALKER "codec_head.weight") == 0)
        return snprintf(out, cap, "output.weight") < (int)cap ? 0 : -1;
    return snprintf(out, cap, "%s", name) < (int)cap ? 0 : -1;
}

static int by_name(const void *a, const void *b)
{
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

/* Every tensor of both sources, sorted per source. Returns the count, or -1 (stderr). */
static int list_entries(const q3t_model *m, q3t_entry **out)
{
    int total = 0, n = 0;
    for (int s = 0; s < 2; s++)
        total += fs_num_tensors(m->src[s]);
    q3t_entry *e = calloc((size_t)total + 1, sizeof(*e));
    if (!e)
        return -1;
    for (int s = 0; s < 2; s++) {
        int c = 0;
        const char **names = fs_tensor_names(m->src[s], &c);   /* our array; the strings stay the file's */
        if (!names || c < 1) {
            free(names);
            free(e);
            return -1;
        }
        qsort(names, (size_t)c, sizeof(char *), by_name);
        for (int i = 0; i < c; i++) {
            e[n].src = s;
            e[n].name = names[i];
            if (out_name(s, names[i], e[n].out, sizeof(e[n].out)) != 0) {
                fprintf(stderr, "qwen3tts_convert: no output name for %s\n", names[i]);
                free(names);
                free(e);
                return -1;
            }
            n++;
        }
        free(names);
    }
    *out = e;
    return n;
}

/* The GGUF table: BF16 from the model, F32 from the codec, 1-4 dims. 0, or -1 (stderr). */
static int build_table(const q3t_model *m, const q3t_entry *e, int n, pn_gguf_stream_tensor *tab)
{
    for (int i = 0; i < n; i++) {
        fs_tensor_info *info = fs_get_info(m->src[e[i].src], e[i].name);
        fs_dtype want = e[i].src == 0 ? FS_DTYPE_BF16 : FS_DTYPE_F32;
        int ok = info && info->dtype == want && info->ndim >= 1 && info->ndim <= 4;
        if (ok) {
            tab[i].name = e[i].out;
            tab[i].n_dims = (uint32_t)info->ndim;
            for (int d = 0; d < 4; d++)
                tab[i].dims[d] = d < info->ndim ? (uint64_t)info->shape[info->ndim - 1 - d] : 1;
            tab[i].type = want == FS_DTYPE_BF16 ? GGUF_QUANT_BF16 : GGUF_QUANT_F32;
        }
        fs_free_info(info);
        if (!ok) {
            fprintf(stderr, "qwen3tts_convert: %s is not a %s tensor of 1-4 dims\n", e[i].name,
                    want == FS_DTYPE_BF16 ? "BF16" : "F32");
            return -1;
        }
    }
    return 0;
}

static int stream_tensors(const q3t_model *m, const q3t_entry *e, int n, pn_gguf_stream *w)
{
    for (int i = 0; i < n; i++) {
        fs_tensor_info *info = fs_get_info(m->src[e[i].src], e[i].name);
        const unsigned char *data = fs_get_data(m->src[e[i].src], e[i].name);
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

int pn_qwen3tts_convert(const pn_q3tts_conv_opts *o)
{
    if (!o || !o->model_dir || !o->out)
        return -1;
    q3t_model m;
    ft_gguf_kv_buffer kv = { 0 };
    pn_gguf_stream *w = NULL;
    q3t_entry *e = NULL;
    pn_gguf_stream_tensor *tab = NULL;
    int rc = -1, n = open_sources(&m, o->model_dir) == 0 ? list_entries(&m, &e) : -1;

    if (n > 0 && (tab = calloc((size_t)n, sizeof(*tab))) != NULL && build_table(&m, e, n, tab) == 0 &&
        q3t_metadata(&m, o, &kv) == 0) {
        printf("%d tensors\n", n);
        int written = o->metadata_only ? 0 : n;
        if ((w = pn_gguf_stream_open(o->out, &kv, tab, (uint64_t)written)) != NULL &&
            stream_tensors(&m, e, written, w) == 0) {
            rc = pn_gguf_stream_close(w);
            w = NULL;
            char hex[65];
            if (rc == 0 && (rc = q3a_sha256_file(o->out, hex)) == 0)
                printf("%s  %s\n", hex, o->out);
        }
    }
    if (w)
        pn_gguf_stream_close(w);
    if (rc != 0)
        fprintf(stderr, "qwen3tts_convert: writing %s failed\n", o->out);
    free(tab);
    free(e);
    ft_gguf_kv_free(&kv);
    close_sources(&m);
    return rc;
}

int pn_qwen3tts_convert_main(int argc, char **argv)
{
    pn_q3tts_conv_opts o = { 0 };
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--metadata-only") == 0)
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
        fprintf(stderr, "usage: moltra-convert qwen3tts <hf_dir> <out.gguf> [--source REPO@REV] [--metadata-only]\n"
                        "  hf_dir holds config.json, generation_config.json, model.safetensors, vocab.json,\n"
                        "  merges.txt, tokenizer_config.json and speech_tokenizer/{config.json,model.safetensors}.\n"
                        "  Prints the sha256 of both sources and of the output.\n");
        return 2;
    }
    return pn_qwen3tts_convert(&o) == 0 ? 0 : 1;
}
