/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_dit_ops_cuda_internal.h
 * @brief  What the CUDA DiT table shares with the model op extensions on the same die (Z-Image's VAE
 *         ops): the context, device buffers behind pn_dit_buf, cached temporaries, f32 weights.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_DIT_OPS_CUDA_INTERNAL_H
#define PN_DIT_OPS_CUDA_INTERNAL_H

#ifdef USE_CUDA

#include <stddef.h>

#include "cuda/fc_cuda.h"
#include "pn_dit_ops.h"

/** The die's context (NULL before pn_dit_ops_cuda). */
fc_cuda_ctx *pn_dit_cuda_fc(void);

/** The device buffer behind b and its length in floats (NULL / 0 for NULL). */
fc_buffer *pn_dit_cuda_buf(const pn_dit_buf *b);
size_t pn_dit_cuda_len(const pn_dit_buf *b);

/** A device temporary of at least n floats (contents not kept) from the buffer cache, and back. */
fc_buffer *pn_dit_cuda_tmp(size_t n);
void pn_dit_cuda_tmp_put(fc_buffer *b, size_t n);

/**
 * The f32 device matrix of an uploaded weight ([out][in]; a Q8_0 one dequantised into the shared
 * scratch, valid until the next call) and its bias (NULL when none). NULL on failure (error set).
 */
fc_buffer *pn_dit_cuda_weight_f32(const pn_dit_weight *w, fc_buffer **bias);

/** Record the first failure (printf format). */
void pn_dit_cuda_fail(const char *fmt, ...);

/** A Foundry launch's rc: counted; a failure recorded under `what`. Returns 0 or -1. */
int pn_dit_cuda_rc(int rc, const char *what);

#endif /* USE_CUDA */
#endif /* PN_DIT_OPS_CUDA_INTERNAL_H */
