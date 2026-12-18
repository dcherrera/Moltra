/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen35moe_cuda_devxfer.h
 * @brief  qwen35moe K80 decode: the die-to-die hand-off and the per-die position uploads as
 *         stream-ordered copies, so the host never waits for a die between segments.
 * @status Lever (K80 decode). QWEN35_DEV_HANDOFF=1 turns it on; default off.
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN35MOE_CUDA_DEVXFER_H
#define PN_QWEN35MOE_CUDA_DEVXFER_H

#ifdef USE_CUDA

#include <stddef.h>
#include "cuda/fc_cuda.h"

typedef struct qw_dx qw_dx;

/* QWEN35_DEV_HANDOFF=1 (read once). */
int qw_dx_env_on(void);

qw_dx *qw_dx_new(void);

/* Waits for every copy still in flight, then frees (NULL is a no-op). */
void qw_dx_free(qw_dx *x);

/* Copy bytes of src (on src_ctx) to dst (on dst_ctx), ordered after the work already queued on
 * both streams, before the work queued on dst_ctx after it; the host does not wait. peer: the
 * pair has a verified peer link (a peer copy), else through a pinned host slot. 0 = queued,
 * 1 = not available (no slot or event; the caller takes its blocking copy), -1 = a CUDA error. */
int qw_dx_copy(qw_dx *x, fc_cuda_ctx *src_ctx, fc_buffer *src, fc_cuda_ctx *dst_ctx,
               fc_buffer *dst, size_t bytes, int peer);

/* Upload bytes from host src to dst (on ctx), stream-ordered, through a pinned slot; the host
 * waits only if the slot's previous upload has not run yet. 0, 1 (not available), -1. */
int qw_dx_upload(qw_dx *x, fc_cuda_ctx *ctx, fc_buffer *dst, const void *src, size_t bytes);

#endif /* USE_CUDA */

#endif /* PN_QWEN35MOE_CUDA_DEVXFER_H */
