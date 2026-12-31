/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_dit_ops_cuda.h
 * @brief  The DiT op table (pn_dit_ops.h) on one CUDA die, from Foundry's DiT, encoder and vocoder
 *         kernels plus cuBLAS for the GEMMs.
 *
 * @status None
 * @issues modulate without the 1 + scale form, attention windows of 0 and head dims other than 64,
 *         128 and 512 are refused (-1): no model on the die uses them.
 * @todo   None
 *
 * One instance per process: the first pn_dit_ops_cuda call picks the die, later calls return the
 * same table. Buffers are device memory. Weights are moved to the die by weight_upload as the model
 * loads: Q8_0 stays Q8_0 (each GEMM dequantises it into one shared f32 scratch, then SGEMM), BF16 and
 * F32 become F32 (BF16 stays BF16 after pn_dit_cuda_keep_bf16(1): each GEMM widens it into the same
 * scratch, exact, at half the die memory). A coded GGUF's BF16 plain and Q8_0 tensors decode on the die as the model loads
 * (file_attach; PN_INGOT_DECODE=cpu keeps them on the CPU), the rest on the CPU.
 * Launches are asynchronous on the die's stream; upload and download synchronise.
 * GEMM and attention sums are cuBLAS's and the kernel's order, the norms' statistics are f32: results
 * agree with the CPU table to rounding, not bit for bit.
 */
#ifndef PN_DIT_OPS_CUDA_H
#define PN_DIT_OPS_CUDA_H

#include <stddef.h>

#include "pn_dit_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

/** The table on CUDA device `device` (0 under CUDA_VISIBLE_DEVICES), or NULL with a reason (no CUDA
 *  build, no device, a Foundry header without the DiT, encoder or vocoder kernels). */
const pn_dit_ops *pn_dit_ops_cuda(int device, char *err, size_t err_cap);

/** 1 and the first failure since the last call (cleared), else 0. */
int pn_dit_cuda_take_error(char *err, size_t err_cap);

/** Device bytes the table holds now (buffers, cached buffers, weights, scratch), and the most it has held. */
size_t pn_dit_cuda_bytes(size_t *peak);

/** The die's free and total memory (0 when unknown). */
void pn_dit_cuda_mem(size_t *free_bytes, size_t *total_bytes);

/** Wait for every launch on the die. */
void pn_dit_cuda_sync(void);

/** 1: weights uploaded from now on keep BF16 as stored (the GEMM widens them per call; needs Foundry's
 *  fc_widen_bf16, else they become F32 as before); 0 (the default): BF16 becomes F32 at upload. */
void pn_dit_cuda_keep_bf16(int on);

/** Wait for every launch, then free the buffers the table keeps for reuse (up to 1 GiB): the die's room for a
 *  part on another table, as a song's VAE after its DiT. The deq scratch and the weights stay. */
void pn_dit_cuda_trim(void);

/** A coded file's decode during the last load the table was attached to (file_attach). */
typedef struct {
    unsigned long long die_tensors, die_bytes; /* decoded on the die (BF16 plain and Q8_0 entries) */
    unsigned long long cpu_tensors;            /* left to the CPU (other modes, no room, no kernels) */
    double die_s;                              /* the die decodes' wall time */
    unsigned long long match_tensors, match_bytes; /* BF16 match entries decoded on the die */
    unsigned long long match_walks;            /* their launches (one per layer batch) */
    double match_s;                            /* build + put + kernel + gather + get */
    double match_kernel_s;
    unsigned long long match_pool_peak, match_held_peak; /* die bytes: partner rows; all */
} pn_dit_cuda_decode_stats;

void pn_dit_cuda_decode_stats_get(pn_dit_cuda_decode_stats *out);

#ifdef __cplusplus
}
#endif

#endif /* PN_DIT_OPS_CUDA_H */
