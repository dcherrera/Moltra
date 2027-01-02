/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_ops_cuda.h
 * @brief  The Qwen3-ASR encoder op table on one CUDA die (qwen3_asr_ops_cuda.c), USE_CUDA builds.
 *
 * pn_asr_buf.p is an fc_buffer * on the die. Weights: every linear layer keeps an f32 copy and
 * gemm_bias runs Foundry's row-invariant GEMM (fc_gemm_nt: each row the bits of any launch, so a round's encoders
 * stack) where the die has it, else (or with PN_ASR_CUDA_GEMM=sgemm) cuBLAS SGEMM (ULP-bounded against the C
 * reference, not bit for bit);
 * PN_ASR_CUDA_GEMM=nx runs the batched matvec of the weight's own type instead (F32, BF16, F16,
 * Q8_0: every token row gets the bits of a one-row call, no f32 copies);
 * the stem keeps fp32 copies of the conv weights (conv_out's columns permuted to the stem's
 * internal (time, freq, channel) layout) and runs each conv as im2col + one GEMM (the same pick).
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN3_ASR_OPS_CUDA_H
#define PN_QWEN3_ASR_OPS_CUDA_H

#include "qwen3_asr.h"

#ifdef USE_CUDA

/**
 * A CUDA op table on GPU die `die` (its own context). NULL with a reason in err when the die
 * or the audio encoder kernels are missing. Free with pn_asr_ops_cuda_free.
 */
pn_asr_ops *pn_asr_ops_cuda_new(int die, char *err, size_t err_cap);
void pn_asr_ops_cuda_free(pn_asr_ops *ops);

#endif /* USE_CUDA */
#endif /* PN_QWEN3_ASR_OPS_CUDA_H */
