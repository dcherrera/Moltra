/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_ops_cuda.h
 * @brief  The RIFE op table on one CUDA die (rife_ops_cuda.c), USE_CUDA builds.
 *
 * Backend memory is device memory: a `float *` of this table is a device address, so the
 * forward's pointer arithmetic (channel slices, concat by consecutive writes) works unchanged.
 * Element ops are Foundry's frame-interpolation kernels, bit-exact with the C reference ops;
 * conv 3x3 = im2col + cuBLAS SGEMM (W x col^T) + the bias / LeakyReLU epilogue, ConvTranspose
 * 4x4 s2 = cuBLAS SGEMM on a transposed weight copy (made on first use, kept) + col2im. The
 * GEMM sums are cuBLAS's (ULP-bounded against the reference, not bit for bit).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_MODELS_RIFE_OPS_CUDA_H
#define PN_MODELS_RIFE_OPS_CUDA_H

#include <stddef.h>

#include "rife.h"

#ifdef USE_CUDA

/**
 * An op table on GPU die `die` (its own context). NULL with a reason in err when the die or the
 * frame-interpolation / encoder kernels are missing. Free with pn_rife_ops_cuda_free after every
 * net and buffer made with it.
 *
 * Thread-safe: no (one table per thread). Reentrant: yes. Signal-safe: no
 */
pn_rife_ops *pn_rife_ops_cuda_new(int die, char *err, size_t err_cap);
void pn_rife_ops_cuda_free(pn_rife_ops *ops);
/** Wait for every queued op (the table's ops are asynchronous except download). */
void pn_rife_ops_cuda_sync(pn_rife_ops *ops);

#endif /* USE_CUDA */
#endif /* PN_MODELS_RIFE_OPS_CUDA_H */
