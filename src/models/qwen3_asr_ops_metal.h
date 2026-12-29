/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_ops_metal.h
 * @brief  The Qwen3-ASR encoder op table on the Apple GPU (qwen3_asr_ops_metal.c), USE_METAL builds.
 *
 * pn_asr_buf.p is an fm_buffer * in shared memory (upload / download are copies after a sync). Matrix weights
 * are BF16 and bound in place: one no-copy region over the model file's page-aligned mapping, each weight a
 * byte offset into it (no f32 copies). GEMMs are fm_gemm_bf16 (exact BF16 -> f32 widening, then MPS SGEMM); the
 * stem is im2col + GEMM per conv (bias + GELU in the GEMM), a few chunks at a time, with conv_out's columns
 * permuted once to the stem's (freq, channel) row layout. Positional rows come from a host table computed with
 * the C reference's own formula, so that add is bit-exact.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN3_ASR_OPS_METAL_H
#define PN_QWEN3_ASR_OPS_METAL_H

#include <stddef.h>

#include "qwen3_asr.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * A Metal op table whose weights live in the page-aligned mapping [map, map + map_size) (a GGUF's mmap, or a
 * kept .ingot's decoded mapping). NULL with a reason in err: no Metal device, the shaders did not build, the
 * mapping cannot be wrapped, or PN_METAL_DISABLE=1. Free with pn_asr_ops_metal_free.
 *
 * Thread-safe: no (the Metal backend is one global queue)  Reentrant: no  Signal-safe: no
 */
pn_asr_ops *pn_asr_ops_metal_new(const void *map, size_t map_size, char *err, size_t err_cap);
void pn_asr_ops_metal_free(pn_asr_ops *ops);

/**
 * Bind the encoder's weights to `ops`: every matrix (BF16, inside the mapping) gets its device handle (w->dev),
 * every vector gets a copy in a Metal buffer (found by its host pointer; the model's vectors are not changed, and
 * the CPU tables, which ignore w->dev, can run the same weights side by side). 0, or -1 with a reason in err (a
 * matrix that is not BF16 or lies outside the mapping, an allocation; nothing stays bound).
 * pn_asr_ops_metal_free drops the copies and the handles.
 */
int pn_asr_ops_metal_bind(pn_asr_ops *ops, pn_asr_encoder_weights *w, const pn_asr_hparams *hp, char *err,
                          size_t err_cap);

struct pn_qwen3_asr_model;

/** The status backend of a Qwen3-ASR model on Metal: "metal" (encoder and decoder), "metal-encoder" (the encoder
 * only), else NULL (the engine's default). `model` is the engine's pn_model. Thread-safe: yes. */
const char *pn_qwen3_asr_backend(const void *model);

/**
 * The engine's hook for profile mac-metal-*: a table over the model file's mapping, the encoder's weights bound
 * to it, m->ops set. 0 (the encoder runs on Metal), or -1 with the reason in err and m untouched (it runs on the
 * CPU). `model` is the engine's pn_model.
 */
int pn_qwen3_asr_metal_attach(void *model, struct pn_qwen3_asr_model *m, char *err, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* PN_QWEN3_ASR_OPS_METAL_H */
