/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   llama_q8_load.h
 * @brief  Q8_0 at load for the dense llama-family quantized weights (the `*-q8` profiles): every F32 / F16 / BF16
 *         projection matrix and the LM head become owned Q8_0 copies made by the reference quantizer
 *         (pn_oracle_quantize_q8_0, one row at a time on the shared pool); the mapped originals are only read.
 *         Norms, biases and the embedding table are left as loaded.
 *
 * @status Done.
 * @issues - MoE experts and the router are not converted.
 * @todo   None
 */
#ifndef PN_LLAMA_Q8_LOAD_H
#define PN_LLAMA_Q8_LOAD_H

#include "llama.h"

/**
 * Convert qw's matrices to Q8_0 in place (Q8_0 or other quantized matrices, and ones whose columns are not whole
 * 32-blocks, are kept). The copies go on qw's owned list, freed by pn_llama_qweights_free.
 *
 * @param qw  Weights from pn_llama_load_gguf_quantized
 * @return    Matrices converted, or -1 on out of memory (qw stays valid: converted ones are owned, the rest mapped)
 *
 * Thread-safe: no (writes qw). Reentrant: no. Signal-safe: no
 */
int pn_llama_qweights_to_q8(pn_llama_qweights *qw);

#endif /* PN_LLAMA_Q8_LOAD_H */
