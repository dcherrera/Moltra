/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_convert_internal.h
 * @brief  Shared state of the Qwen3-TTS converter: the two mmapped sources and the metadata writer.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN3TTS_CONVERT_INTERNAL_H
#define PN_QWEN3TTS_CONVERT_INTERNAL_H

#include "safetensors/safetensors.h"
#include "tt/convert/ft_gguf_write.h"

#include "qwen3tts_convert.h"

#define Q3T_MAIN "model.safetensors"
#define Q3T_CODEC "speech_tokenizer/model.safetensors"
#define Q3T_CODEC_PREFIX "codec."

/** The checkpoint: both sources (mmapped) and their sha256. */
typedef struct {
    char dir[1024];
    fs_file *src[2];      /* 0 = model, 1 = codec */
    char sha[2][65];
} q3t_model;

/** All metadata of the output. 0 or -1 (stderr). */
int q3t_metadata(const q3t_model *m, const pn_q3tts_conv_opts *o, ft_gguf_kv_buffer *kv);

#endif /* PN_QWEN3TTS_CONVERT_INTERNAL_H */
