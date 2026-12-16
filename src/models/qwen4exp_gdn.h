/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_gdn.h
 * @brief  Qwen4 Gated DeltaNet through the shared qwen35moe GDN (sigmoid output gate).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN4EXP_GDN_H
#define PN_QWEN4EXP_GDN_H

#include "qwen35moe_internal.h"
#include "qwen4exp.h"

#ifdef __cplusplus
extern "C" {
#endif

/** One Qwen4 GDN layer as qwen35moe sees it, plus its recurrent state. */
typedef struct {
    pn_qwen35moe_config cfg;      /* GDN fields only; ssm_gate_sigmoid = 1 */
    pn_qwen35moe_ssm_layer layer; /* views into the model: nothing owned */
    pn_qwen35moe_ssm_state state; /* owned: conv + delta-rule state */
} pn_qwen4exp_gdn;

/**
 * Bind trunk layer il (a GDN layer) of m: spec §2.4, identical to Qwen3.6 except the
 * sigmoid output gate. Merged attn_qkv_gate / ssm_beta_alpha become row views.
 *
 * @return  0, or -1 (stderr) when il is not a GDN layer, a weight type cannot be viewed,
 *          or allocation fails
 *
 * Thread-safe: yes (writes only *g). Reentrant: yes. Signal-safe: no
 */
int pn_qwen4exp_gdn_bind(const pn_qwen4exp_model *m, int il, pn_qwen4exp_gdn *g);

/**
 * One token through the GDN block: out [n_embd] from x [n_embd] (the HC mixer's output).
 *
 * @return  0, or -1 on arena exhaustion
 *
 * Thread-safe: no (state, pn_qmv). Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_gdn_step(pn_qwen4exp_gdn *g, const float *x, pn_arena *arena, float *out);

/** Free the state a bind allocated (the views need nothing). NULL-safe. */
void pn_qwen4exp_gdn_free(pn_qwen4exp_gdn *g);

#ifdef __cplusplus
}
#endif

#endif /* PN_QWEN4EXP_GDN_H */
