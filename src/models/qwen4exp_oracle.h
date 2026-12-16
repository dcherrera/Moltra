/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_oracle.h
 * @brief  Qwen4 oracle-mode forward: llama.cpp's CPU graph numerics, one token per step.
 *
 * The fp32 reference (qwen4exp_forward.c) is the K80's reference. This path instead rounds
 * where llama.cpp's CPU backend rounds on the no-AVX oracle box: activations to Q8_0 blocks
 * / bf16 / f16 before each matmul, K/V and indexer keys through f16 caches, ggml's summation
 * orders, glibc libm (src/oracle/). Every op mirrors one node of llama.cpp's qwen4exp graph
 * at 74e7f44; the tap reports each node under llama.cpp's callback name.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PANTHEON_QWEN4EXP_ORACLE_H
#define PANTHEON_QWEN4EXP_ORACLE_H

#include <stddef.h>
#include <stdint.h>

#include "qwen4exp.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Called with each graph node the oracle computes for the current token, under llama.cpp's
 * name ("hc_mixed", "linear_attn_out", ...) and layer (-1 for model-level nodes).
 */
typedef void (*pn_qwen4exp_tap_fn)(void *user, const char *name, int il, const float *x, size_t n);

/** Opaque per-sequence oracle state (recurrent states, f16 caches, scratch). */
typedef struct pn_qwen4exp_oracle pn_qwen4exp_oracle;

/**
 * New oracle state for one sequence of up to cap tokens. Refuses (NULL) when the process
 * flushes subnormals to zero (a -ffast-math startup on x86 sets FTZ / DAZ): ggml does not.
 *
 * @return  State (free with pn_qwen4exp_oracle_free), or NULL (stderr)
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
pn_qwen4exp_oracle *pn_qwen4exp_oracle_new(const pn_qwen4exp_model *m, int cap);

/** Free an oracle state. NULL-safe. */
void pn_qwen4exp_oracle_free(pn_qwen4exp_oracle *o);

/**
 * Compute matvec rows on n_threads (1: serial, the default). Every row is still one dot in
 * ggml's order, so the results are the same bits for any n_threads.
 * @return  0, or -1 when the threads cannot be started (the state stays serial)
 * Thread-safe: no. Reentrant: yes. Signal-safe: no
 */
int pn_qwen4exp_oracle_set_threads(pn_qwen4exp_oracle *o, int n_threads);

/** Set (or clear, fn = NULL) the node tap. Thread-safe: no. Reentrant: yes. Signal-safe: no */
void pn_qwen4exp_oracle_set_tap(pn_qwen4exp_oracle *o, pn_qwen4exp_tap_fn fn, void *user);

/**
 * Declare that the next n tokens form one llama.cpp ubatch (the reference's prefill split):
 * ggml picks its flash-attention kernel by ubatch size. Without a declaration each step is
 * a ubatch of one (decode).
 *
 * Thread-safe: no. Reentrant: yes. Signal-safe: no
 */
void pn_qwen4exp_oracle_ubatch(pn_qwen4exp_oracle *o, int n);

/**
 * One token through the trunk at the next position.
 *
 * @param logits  out [n_vocab] or NULL
 * @param h       out [hc * n_embd] or NULL: the residual before the head mixer (MTP input)
 * @return        0, or -1 (stderr) when full or a weight type is not covered
 *
 * Thread-safe: no (the state). Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_oracle_step(pn_qwen4exp_oracle *o, uint32_t token, float *logits, float *h);

/** The residual [hc][n_embd] after trunk layer il of the last step, or NULL. */
const float *pn_qwen4exp_oracle_layer_out(const pn_qwen4exp_oracle *o, int il);

/**
 * The reference context llama.cpp ran: its KV cells (n_ctx; the KV view is padded to 256
 * cells and capped there) and its decode threads. Both matter only to a one-token ubatch
 * over >= 512 cells (ggml's split-KV attention). Defaults: n_ctx = cap, 1 thread.
 *
 * Thread-safe: no. Reentrant: yes. Signal-safe: no
 */
void pn_qwen4exp_oracle_set_reference(pn_qwen4exp_oracle *o, int n_ctx, int n_threads);

/**
 * New oracle state for the MTP block alone (llama.cpp's draft context): its own sparse-
 * attention and indexer caches for up to cap positions. Steps with
 * pn_qwen4exp_oracle_mtp_step; pn_qwen4exp_oracle_step is not valid on it.
 *
 * @return  State (free with pn_qwen4exp_oracle_free), or NULL (stderr; also when the model
 *          has no MTP block bound)
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
pn_qwen4exp_oracle *pn_qwen4exp_oracle_new_mtp(const pn_qwen4exp_model *m, int cap);

/**
 * One MTP row at the next position (= its KV slot), as llama.cpp's graph_mtp: token's
 * embedding with the hc-wide state h (the target's h of the previous position, zeros at
 * position 0, or the previous draft step's h_out), the MTP decoder layer, its head mixer,
 * the shared lm_head.
 *
 * @param h       [hc * n_embd] state input
 * @param logits  out [n_vocab] or NULL
 * @param h_out   out [hc * n_embd] or NULL: the MTP residual (the next draft step's h)
 * @return        0, or -1 (stderr)
 *
 * Thread-safe: no (the state). Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_oracle_mtp_step(pn_qwen4exp_oracle *o, uint32_t token, const float *h,
                                float *logits, float *h_out);

/**
 * Drop MTP positions >= n (llama.cpp's seq_rm of the draft region before a verify), so the
 * next step writes slot n. 0, or -1 when n is past the filled positions.
 *
 * Thread-safe: no. Reentrant: yes. Signal-safe: no
 */
int pn_qwen4exp_oracle_mtp_truncate(pn_qwen4exp_oracle *o, int n);

#ifdef __cplusplus
}
#endif

#endif /* PANTHEON_QWEN4EXP_ORACLE_H */
