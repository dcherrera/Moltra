/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_mtp.h
 * @brief  Qwen4 MTP block on the CPU: one draft row per step, its own attention caches.
 *
 * Spec §2.8 and plan 0.7 (qwen4/mtp_positions.md, llama.cpp 74e7f44): the row for KV slot
 * p pairs token t_p with the state h of position p - 1 (zeros at p = 0) during catch-up;
 * draft step 0 pairs the last sampled token with the target's last h at slot n_past, step
 * i >= 1 pairs draft i with step i - 1's h_out at n_past + i. Before a verify the draft
 * region is dropped (pn_qwen4exp_mtp_truncate) and catch-up re-runs over the verify batch.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN4EXP_MTP_H
#define PN_QWEN4EXP_MTP_H

#include "qwen4exp_forward.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque MTP state: the block's sparse-attention / indexer caches, MoE views, scratch. */
typedef struct pn_qwen4exp_mtp pn_qwen4exp_mtp;

/**
 * New MTP state for up to cap positions with the given numerics.
 *
 * @return  State (free with pn_qwen4exp_mtp_free), or NULL (stderr; also when the model
 *          has no MTP block bound, pn_qwen4exp_bind_mtp_file)
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
pn_qwen4exp_mtp *pn_qwen4exp_mtp_new(const pn_qwen4exp_model *m, int cap,
                                     pn_qwen4exp_numerics numerics);

/** Free an MTP state. NULL-safe. */
void pn_qwen4exp_mtp_free(pn_qwen4exp_mtp *t);

/**
 * One MTP row at the next slot: hnorm(h), enorm(embed(token)), eh_proj per stream, the
 * decoder layer (HC_attn -> sparse attention -> combine -> HC_ffn -> MoE -> combine), the
 * MTP head mixer and the shared lm_head.
 *
 * @param h       [hc * n_embd] state input
 * @param logits  out [n_vocab] or NULL (draft logits)
 * @param h_out   out [hc * n_embd] or NULL: the next draft step's h
 * @return        0, or -1 (stderr) when full or a block fails
 *
 * Thread-safe: no (the state). Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_mtp_step(pn_qwen4exp_mtp *t, uint32_t token, const float *h, float *logits,
                         float *h_out);

/**
 * Drop slots >= n so the next step writes slot n. 0, or -1 when n is past the filled slots.
 *
 * Thread-safe: no. Reentrant: yes. Signal-safe: no
 */
int pn_qwen4exp_mtp_truncate(pn_qwen4exp_mtp *t, int n);

/** The oracle state of a GGML_CPU MTP (taps, ubatch, reference), or NULL for FP32. */
pn_qwen4exp_oracle *pn_qwen4exp_mtp_oracle(pn_qwen4exp_mtp *t);

#ifdef __cplusplus
}
#endif

#endif /* PN_QWEN4EXP_MTP_H */
