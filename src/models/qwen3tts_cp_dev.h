/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_cp_dev.h
 * @brief  A device backend for the Qwen3-TTS code predictor (pn_q3tts_model.cp_dev): when set, generation runs the
 *         code predictor's steps there instead of on the op table. The CUDA one is qwen3tts_cuda.c.
 * @status complete
 * @issues None
 * @todo   None
 */
#ifndef PN_MODELS_QWEN3TTS_CP_DEV_H
#define PN_MODELS_QWEN3TTS_CP_DEV_H

#include <stddef.h>

struct pn_model;

typedef struct q3t_cp_backend {
    void *ctx;
    /* One step. k = 0 starts a frame: rows = [talker hidden, codec_embedding(c0)] (n = 2, talker width each);
     * k = 1..14 appends one row, codec_embedding_cp[k-1](c_k) (n = 1). logits (cp vocab floats) <- lm_head[k] of
     * the last row's final-normed hidden. 0, or -1. */
    int (*step)(void *ctx, int k, const float *rows, int n, float *logits);
    void (*free)(void *ctx);
} q3t_cp_backend;

/**
 * Put the code predictor on the CUDA die the talker was uploaded to (model->gpu), in the talker's weight format
 * (f16 stays f16, f32 / native become f32, q8_0 stays q8_0). Sets ((pn_q3tts_model *)model->tts)->cp_dev.
 * 0 (also when the talker is not on a die: nothing to do), or -1 with a reason in err.
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_q3tts_cuda_attach(struct pn_model *model, char *err, size_t err_cap);

struct pn_voc_ops;
/**
 * The op table for the attachment (text projection, codec, speaker encoder): the CUDA table on the die the talker
 * was uploaded to, else (talker on the CPU, or PN_Q3T_CODEC_CPU=1) the CPU table. NULL with a reason in err when
 * the die's table does not start, or when this process's table is already on another die (one per process).
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
const struct pn_voc_ops *pn_q3tts_attach_ops(struct pn_model *model, char *err, size_t err_cap);

#endif /* PN_MODELS_QWEN3TTS_CP_DEV_H */
