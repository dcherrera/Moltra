/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_moe.h
 * @brief  Qwen4 MoE on the shared qwen35moe block: config and per-layer weight views.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN4EXP_MOE_H
#define PN_QWEN4EXP_MOE_H

#include "qwen35moe_internal.h"
#include "qwen4exp.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * The qwen35moe config fields the MoE block reads (softmax router, top-k renormalised).
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
void pn_qwen4exp_moe_config(const pn_qwen4exp_hparams *hp, pn_qwen35moe_config *c);

/**
 * Views of block l's router, routed experts (merged gate_up or split) and shared expert.
 *
 * @param experts  [3 * n_expert] slices the views point into (gate, up, down), caller-owned
 *
 * Thread-safe: yes (writes only experts and moe). Reentrant: yes. Signal-safe: yes
 */
void pn_qwen4exp_moe_bind(const pn_qwen4exp_hparams *hp, const pn_qwen4exp_layer *l,
                          pn_qweight *experts, pn_qwen35moe_moe *moe);

#ifdef __cplusplus
}
#endif

#endif /* PN_QWEN4EXP_MOE_H */
