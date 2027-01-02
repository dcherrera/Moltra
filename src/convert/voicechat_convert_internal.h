/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   voicechat_convert_internal.h
 * @brief  Shared state of the VoiceChat converter: the two folders (configs parsed, the checkpoint mmapped,
 *         sorted tensor names, source sha256s), the name / storage map, the metadata and tokenizer writers.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_VOICECHAT_CONVERT_INTERNAL_H
#define PN_VOICECHAT_CONVERT_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "safetensors/safetensors.h"
#include "tt/convert/ft_gguf_write.h"

#include "../serve/json_reader.h"
#include "voicechat_convert.h"

#define VC_GGUF_NAME_MAX 64

/** How the `ref` GGUF stores a source tensor. */
typedef enum { VCC_BF16, VCC_F32, VCC_META_I32 } vcc_storage;

/** The source folders. */
typedef struct {
    char dir[1024], llm_dir[1024];
    jr_value *cfg;       /* VoiceChat config.json */
    jr_value *llm_cfg;   /* the LLM config.json */
    jr_value *tok;       /* tokenizer.json */
    fs_file *st;         /* model.safetensors, mmapped */
    char **names;        /* every tensor, sorted */
    int n_names;
    char sha_model[65], sha_cfg[65], sha_llm_cfg[65], sha_tok[65], sha_rnnt[65];
} vcc_model;

/** Open both folders: configs, tokenizer.json, the checkpoint; sha256 of each source file. 0 or -1 (stderr). */
int vcc_model_open(vcc_model *m, const char *dir, const char *llm_dir);
void vcc_model_close(vcc_model *m);

/** Read a file (NUL-terminated, caller frees; `len` may be NULL), or NULL. */
char *vcc_read_file(const char *dir, const char *rel, size_t *len);

/** sha256 hex of a file, or -1. */
int vcc_sha256_file(const char *path, char hex[65]);

/** A config value by dotted path ("model.stt.model.perception.encoder.d_model"), or NULL. */
const jr_value *vcc_cfg(const jr_value *root, const char *path);

/** The GGUF name of an HF tensor name (see voicechat_convert.h). 0, or -1 when unmapped or too long. */
int vcc_gguf_name(const char *hf, char *dst, size_t cap);

/** Storage of an HF tensor of dtype `dt` (F32 or I64). */
vcc_storage vcc_storage_of(const char *hf, fs_dtype dt);

/** Every metadata key (hyper-parameters, token ids, tokenizers, buffers, provenance). 0 or -1 (stderr). */
int vcc_metadata(const vcc_model *m, const pn_vc_conv_opts *o, ft_gguf_kv_buffer *kv);

/** The three tokenizers' keys. 0 or -1 (stderr). */
int vcc_tokenizers(const vcc_model *m, ft_gguf_kv_buffer *kv);

/** The id of a token string in tokenizer.json (vocab, then added tokens), or -1. */
int vcc_token_id(const vcc_model *m, const char *text);

#endif /* PN_VOICECHAT_CONVERT_INTERNAL_H */
