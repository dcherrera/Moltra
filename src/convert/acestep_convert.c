/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_convert.c
 * @brief  ACE-Step converter driver and shared helpers: part open / config reads, file sha256, provenance
 *         keys, the producer-driven GGUF writer, and the `moltra-convert acestep` command.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "acestep_convert_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tt/convert/ft_sha256.h"

#include "../formats/gguf_kv_write.h"

#define CHUNK_BYTES ((size_t)64 << 20)

char *ace_read_file(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    char *buf = NULL;
    long n;
    if (!f)
        return NULL;
    if (fseek(f, 0, SEEK_END) == 0 && (n = ftell(f)) >= 0 && fseek(f, 0, SEEK_SET) == 0) {
        buf = malloc((size_t)n + 1);
        if (buf && fread(buf, 1, (size_t)n, f) == (size_t)n) {
            buf[n] = '\0';
            if (len)
                *len = (size_t)n;
        } else {
            free(buf);
            buf = NULL;
        }
    }
    fclose(f);
    return buf;
}

int ace_sha256_file(const char *path, char hex[65])
{
    FILE *f = fopen(path, "rb");
    unsigned char *buf = malloc(CHUNK_BYTES), digest[FT_SHA256_BYTES];
    ft_sha256_ctx ctx;
    size_t got;
    int rc = -1;
    if (f && buf) {
        ft_sha256_init(&ctx);
        while ((got = fread(buf, 1, CHUNK_BYTES, f)) > 0)
            ft_sha256_update(&ctx, buf, got);
        if (!ferror(f)) {
            ft_sha256_final(&ctx, digest);
            for (int i = 0; i < (int)FT_SHA256_BYTES; i++)
                snprintf(hex + 2 * i, 3, "%02x", digest[i]);
            rc = 0;
        }
    }
    if (f)
        fclose(f);
    free(buf);
    return rc;
}

int ace_part_open(ace_part_src *p, const char *root, const char *sub, const char *st_name)
{
    char cfg_path[1200];
    memset(p, 0, sizeof(*p));
    snprintf(p->dir, sizeof(p->dir), "%s/%s", root, sub);
    snprintf(p->st_path, sizeof(p->st_path), "%s/%s", p->dir, st_name);
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", p->dir);
    char *text = ace_read_file(cfg_path, NULL);
    p->cfg = text ? jr_parse(text) : NULL;
    free(text);
    p->st = fs_open(p->st_path);
    if (p->st)
        p->names = fs_tensor_names(p->st, &p->n_names);
    if (!p->cfg || !p->st || !p->names) {
        fprintf(stderr, "acestep_convert: cannot open %s / %s\n", p->st_path, cfg_path);
        ace_part_close(p);
        return -1;
    }
    return 0;
}

void ace_part_close(ace_part_src *p)
{
    if (p->st)
        fs_close(p->st);
    jr_free(p->cfg);
    free(p->names);
    memset(p, 0, sizeof(*p));
}

int ace_cfg_int(const ace_part_src *p, const char *key, int fallback)
{
    return (int)jr_as_number(jr_object_get(p->cfg, key), fallback);
}

double ace_cfg_num(const ace_part_src *p, const char *key, double fallback)
{
    return jr_as_number(jr_object_get(p->cfg, key), fallback);
}

int ace_provenance_kv(const ace_sources *s, const char *repo, ft_gguf_kv_buffer *kv)
{
    static char hex[ACE_MAX_SOURCES][65];
    const char *sums[ACE_MAX_SOURCES];
    for (int i = 0; i < s->n; i++) {
        if (ace_sha256_file(s->paths[i], hex[i]) != 0) {
            fprintf(stderr, "acestep_convert: cannot hash %s\n", s->paths[i]);
            return -1;
        }
        sums[i] = hex[i];
        printf("%s  %s\n", hex[i], s->paths[i]);
    }
    if (repo)
        ft_gguf_kv_add_string(kv, "general.source.huggingface.repository", repo);
    pn_gguf_kv_add_arr_str(kv, "moltra.source.files", s->names, (uint64_t)s->n);
    pn_gguf_kv_add_arr_str(kv, "moltra.source.sha256", sums, (uint64_t)s->n);
    return kv->failed ? -1 : 0;
}

void ace_gguf_dims(const fs_tensor_info *info, pn_gguf_stream_tensor *t)
{
    t->n_dims = (uint32_t)info->ndim;
    for (int d = 0; d < 4; d++)
        t->dims[d] = d < info->ndim ? (uint64_t)info->shape[info->ndim - 1 - d] : 1;
}

int ace_stream_bytes(pn_gguf_stream *w, const void *data, size_t bytes)
{
    const unsigned char *p = data;
    for (size_t off = 0; off < bytes; off += CHUNK_BYTES) {
        size_t len = bytes - off < CHUNK_BYTES ? bytes - off : CHUNK_BYTES;
        if (pn_gguf_stream_write(w, p + off, len) != 0)
            return -1;
    }
    return 0;
}

int ace_write_gguf(const char *path, const ft_gguf_kv_buffer *kv, const pn_gguf_stream_tensor *tab, int n,
                   ace_produce_fn produce, void *ctx)
{
    char hex[65];
    pn_gguf_stream *w = kv->failed ? NULL : pn_gguf_stream_open(path, kv, tab, (uint64_t)n);
    int rc = w ? 0 : -1;
    for (int i = 0; i < n && rc == 0; i++)
        rc = produce(ctx, i, w);
    if (w && pn_gguf_stream_close(w) != 0)
        rc = -1;
    if (rc == 0 && ace_sha256_file(path, hex) == 0)
        printf("%s  %s\n", hex, path);
    if (rc != 0)
        fprintf(stderr, "acestep_convert: writing %s failed\n", path);
    return rc;
}

int pn_acestep_convert(const pn_acestep_conv_opts *o)
{
    char path[1200];
    unsigned parts = o && o->parts ? o->parts : (PN_ACESTEP_DIT | PN_ACESTEP_LM | PN_ACESTEP_TE | PN_ACESTEP_VAE);
    if (!o || !o->hf_dir || !o->out_dir)
        return -1;
    if (parts & PN_ACESTEP_DIT) {
        snprintf(path, sizeof(path), "%s/acestep-v15-turbo.gguf", o->out_dir);
        if (ace_convert_dit(o, path) != 0)
            return -1;
    }
    if (parts & PN_ACESTEP_LM) {
        snprintf(path, sizeof(path), "%s/acestep-5Hz-lm-1.7B.gguf", o->out_dir);
        if (ace_convert_qwen3(o, "acestep-5Hz-lm-1.7B", path, "ACE-Step 1.5 5Hz LM 1.7B") != 0)
            return -1;
    }
    if (parts & PN_ACESTEP_TE) {
        snprintf(path, sizeof(path), "%s/qwen3-embedding-0.6B.gguf", o->out_dir);
        if (ace_convert_qwen3(o, "Qwen3-Embedding-0.6B", path, "Qwen3-Embedding-0.6B") != 0)
            return -1;
    }
    if (parts & PN_ACESTEP_VAE) {
        snprintf(path, sizeof(path), "%s/oobleck-vae.gguf", o->out_dir);
        if (ace_convert_vae(o, path) != 0)
            return -1;
    }
    return 0;
}

/* "dit,vae" -> bits; 0 on an unknown name. */
static unsigned parse_parts(const char *s)
{
    static const char *const names[4] = {"dit", "lm", "te", "vae"};
    unsigned bits = 0;
    char buf[64];
    snprintf(buf, sizeof(buf), "%s", s);
    for (char *tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) {
        unsigned found = 0;
        for (int i = 0; i < 4; i++)
            if (strcmp(tok, names[i]) == 0)
                found = 1u << i;
        if (!found)
            return 0;
        bits |= found;
    }
    return bits;
}

int pn_acestep_convert_main(int argc, char **argv)
{
    pn_acestep_conv_opts o = {0};
    int bad = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--only") == 0 && i + 1 < argc)
            bad |= (o.parts = parse_parts(argv[++i])) == 0;
        else if (strcmp(argv[i], "--source") == 0 && i + 1 < argc)
            o.source = argv[++i];
        else if (!o.hf_dir)
            o.hf_dir = argv[i];
        else if (!o.out_dir)
            o.out_dir = argv[i];
        else
            bad = 1;
    }
    if (bad || !o.hf_dir || !o.out_dir) {
        fprintf(stderr, "usage: moltra-convert acestep <hf_dir> <out_dir> [--only dit,lm,te,vae] [--source REPO@REV]\n"
                        "  hf_dir is the ACE-Step 1.5 repo: acestep-v15-turbo/, acestep-5Hz-lm-1.7B/,\n"
                        "  Qwen3-Embedding-0.6B/, vae/. Writes acestep-v15-turbo.gguf, acestep-5Hz-lm-1.7B.gguf,\n"
                        "  qwen3-embedding-0.6B.gguf and oobleck-vae.gguf into out_dir; prints every sha256.\n");
        return 2;
    }
    return pn_acestep_convert(&o) == 0 ? 0 : 1;
}
