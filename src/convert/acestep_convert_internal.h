/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_convert_internal.h
 * @brief  Shared pieces of the ACE-Step converter: one source part (safetensors + config.json), file
 *         reading and sha256, the provenance keys, and a GGUF writer driven by a per-tensor producer.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ACESTEP_CONVERT_INTERNAL_H
#define PN_ACESTEP_CONVERT_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "safetensors/safetensors.h"
#include "tt/convert/ft_gguf_write.h"

#include "../formats/gguf_stream_write.h"
#include "../serve/json_reader.h"
#include "acestep_convert.h"

#define ACE_MAX_SOURCES 16

/** One part of the checkpoint: its folder, mmapped safetensors and parsed config.json. */
typedef struct {
    char dir[1024];           /* <hf_dir>/<part> */
    char st_path[1200];
    fs_file *st;
    jr_value *cfg;
    const char **names;       /* safetensors tensor names (owned array, borrowed strings) */
    int n_names;
} ace_part_src;

/** Open `<root>/<sub>/<st_name>` and `<root>/<sub>/config.json`. 0, or -1 (stderr). */
int ace_part_open(ace_part_src *p, const char *root, const char *sub, const char *st_name);
void ace_part_close(ace_part_src *p);

/** Integer / number field of a part's config.json, or `fallback`. */
int ace_cfg_int(const ace_part_src *p, const char *key, int fallback);
double ace_cfg_num(const ace_part_src *p, const char *key, double fallback);

/** Read a whole file (NUL-terminated, caller frees), or NULL. */
char *ace_read_file(const char *path, size_t *len);

/** sha256 of a file as 64 hex chars + NUL. 0 or -1. */
int ace_sha256_file(const char *path, char hex[65]);

/** Provenance: the files' sha256 (printed on stdout) as `moltra.source.files` / `.sha256`, and the repo. */
typedef struct {
    const char *paths[ACE_MAX_SOURCES];   /* absolute or relative to the cwd, as read */
    const char *names[ACE_MAX_SOURCES];   /* the names recorded (relative to hf_dir) */
    int n;
} ace_sources;

int ace_provenance_kv(const ace_sources *s, const char *repo, ft_gguf_kv_buffer *kv);

/** Writes tensor `i` of the table into `w` (its bytes, in order). 0 or -1. */
typedef int (*ace_produce_fn)(void *ctx, int i, pn_gguf_stream *w);

/** Write `path` with `kv` and the table, each tensor's bytes from `produce`; print its sha256. 0 or -1. */
int ace_write_gguf(const char *path, const ft_gguf_kv_buffer *kv, const pn_gguf_stream_tensor *tab, int n,
                   ace_produce_fn produce, void *ctx);

/** Stream `bytes` from `data` in chunks. 0 or -1. */
int ace_stream_bytes(pn_gguf_stream *w, const void *data, size_t bytes);

/** The GGUF dims of an HF shape (reversed, padded with 1). */
void ace_gguf_dims(const fs_tensor_info *info, pn_gguf_stream_tensor *t);

/** The per-file writers. Each returns 0 or -1 (stderr). */
int ace_convert_dit(const pn_acestep_conv_opts *o, const char *out_path);
int ace_convert_vae(const pn_acestep_conv_opts *o, const char *out_path);
int ace_convert_qwen3(const pn_acestep_conv_opts *o, const char *sub, const char *out_path, const char *name);

#endif /* PN_ACESTEP_CONVERT_INTERNAL_H */
