/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_ops_cuda.h
 * @brief  The 1-D vocoder op table (vocoder_ops.h) on one CUDA die, from Foundry's vocoder
 *         kernels (cuda/fc_cuda_vocoder.h) plus cuBLAS for linear layers.
 * @status complete
 * @issues conv2d, group_norm, interp_linear and the sinegen uv output are not on the die yet: they set
 *         the error (no model on the die calls them).
 * @todo   None
 *
 * One instance per process (the table's functions take no context): the first
 * pn_voc_ops_cuda call picks the die, later calls return the same table. Buffers handed to the
 * model are device memory behind synthetic addresses: pointer arithmetic on pn_vbuf.ptr (views
 * such as ptr + C) works, a host dereference faults. Launches are asynchronous; download
 * synchronises. The table's ops return void, so an op that cannot run records the first
 * failure: check pn_voc_cuda_take_error after a forward.
 */
#ifndef PN_MODELS_VOCODER_OPS_CUDA_H
#define PN_MODELS_VOCODER_OPS_CUDA_H

#include <stddef.h>
#include <stdio.h>

#include "vocoder_ops.h"

/** The table on CUDA device `device` (0 under CUDA_VISIBLE_DEVICES), or NULL with a reason
 *  (no CUDA build, no device, a Foundry header without the vocoder kernels). */
const pn_voc_ops *pn_voc_ops_cuda(int device, char *err, size_t err_cap);

/** 1 and the first failure since the last call (cleared), else 0. */
int pn_voc_cuda_take_error(char *err, size_t err_cap);

/** The CUDA device the table is on, or -1 before the first pn_voc_ops_cuda call (the table is one per
 *  process: a second model on another die cannot use it). */
int pn_voc_cuda_device(void);

/** Kernel launches issued so far (the census counts these per audio second). */
unsigned long long pn_voc_cuda_launches(void);

/** Device bytes the table holds now, and the most it has held. */
size_t pn_voc_cuda_bytes(size_t *peak);

/** Wait for every launch on the die. */
void pn_voc_cuda_sync(void);

/** Wait for every launch, then free the buffers the table keeps for reuse (the die's room for a part on
 *  another table, as a song's LM and DiT). */
void pn_voc_cuda_trim(void);

/** PN_VOC_CUDA_CACHE_MB=<n> at the first pn_voc_ops_cuda call: keep at most n MiB of freed device buffers for
 *  reuse (default 2048); the rest is freed (cuMemFree synchronises the die). */
/** PN_VOC_CUDA_PROFILE=1 at the first pn_voc_ops_cuda call: every launch is synced and its wall time
 *  (with the host work before it) is credited to its op. Prints the ops, largest first, and resets. */
void pn_voc_cuda_profile_report(FILE *f);

#endif /* PN_MODELS_VOCODER_OPS_CUDA_H */
