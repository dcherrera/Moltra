/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3asr_convert_internal.h
 * @brief  Shared state of the Qwen3-ASR converter: the checkpoint (config, shards, tensor map) and the
 *         metadata writer.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN3ASR_CONVERT_INTERNAL_H
#define PN_QWEN3ASR_CONVERT_INTERNAL_H

#include <stdint.h>

#include "safetensors/safetensors.h"
#include "tt/convert/ft_gguf_write.h"

#include "qwen3asr_convert.h"

#define Q3A_PREFIX "thinker."
#define Q3A_MAX_SHARDS 16

/** Hyper-parameters read from config.json (thinker_config). */
typedef struct {
    int a_mels, a_d, a_layers, a_heads, a_ffn, a_out, a_conv, a_window, a_window_infer, a_max_pos;
    int t_layers, t_d, t_heads, t_kv_heads, t_head_dim, t_ffn, t_vocab, t_ctx;
    int mrope[3];
    float t_eps, t_rope_theta;
    int tok_audio_start, tok_audio_end, tok_audio_pad;
    int fe_n_fft, fe_hop, fe_rate;
} q3a_config;

/** The checkpoint: config, mmapped shards and their sha256, sorted tensor names. */
typedef struct {
    q3a_config cfg;
    char dir[1024];
    fs_file *shards[Q3A_MAX_SHARDS];
    char *shard_names[Q3A_MAX_SHARDS];
    char shard_sha[Q3A_MAX_SHARDS][65];
    int n_shards;
    char **names;   /* every tensor, sorted */
    int *shard_of;
    int n_names;
} q3a_model;

/** Open `dir`: config, index, every shard (mmapped) and its sha256. 0 or -1 (stderr). */
int q3a_model_open(q3a_model *m, const char *dir);
void q3a_model_close(q3a_model *m);

/** A source tensor's bytes and info (caller frees info), or NULL. */
const void *q3a_tensor(const q3a_model *m, const char *name, fs_tensor_info **info);

/** Read a file under the model dir (NUL-terminated, caller frees), or NULL. */
char *q3a_read_file(const q3a_model *m, const char *rel);

/** sha256 hex of a file, or -1. */
int q3a_sha256_file(const char *path, char hex[65]);

/** The output name of a tensor (HF name minus `thinker.`): llama.cpp names for the decoder. 0, or -1. */
int q3a_gguf_name(const char *bare, char *out, size_t cap);

/** All metadata of the output. 0 or -1 (stderr). */
int q3a_metadata(const q3a_model *m, const pn_q3asr_conv_opts *o, int tied_head, ft_gguf_kv_buffer *kv);

#endif /* PN_QWEN3ASR_CONVERT_INTERNAL_H */
