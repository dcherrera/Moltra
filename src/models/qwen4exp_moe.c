/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_moe.c
 * @brief  Qwen4 MoE on the shared qwen35moe block: config and per-layer weight views.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "qwen4exp_moe.h"

#include <string.h>

/* Rows [r0, r0 + n) of a tensor (all dims past ne[0] flattened) as a pn_qweight. */
static pn_qweight rows_of(const pn_qwen4exp_tensor *t, uint64_t r0, uint64_t n) {
    pn_qweight w = pn_qwen4exp_qweight(t);
    w.data = (const uint8_t *)w.data + r0 * w.row_stride;
    w.rows = (int)n;
    return w;
}

void pn_qwen4exp_moe_config(const pn_qwen4exp_hparams *hp, pn_qwen35moe_config *c) {
    memset(c, 0, sizeof(*c));
    c->n_embd = hp->n_embd;
    c->rms_norm_eps = hp->rms_eps;
    c->n_expert = hp->n_expert;
    c->n_expert_used = hp->n_expert_used;
    c->expert_ff = hp->expert_ff;
    c->shared_ff = hp->shared_ff;
    c->expert_weights_scale = 1.0f;
}

void pn_qwen4exp_moe_bind(const pn_qwen4exp_hparams *hp, const pn_qwen4exp_layer *l,
                          pn_qweight *experts, pn_qwen35moe_moe *moe) {
    const int ne = hp->n_expert;
    const uint64_t ff = (uint64_t)hp->expert_ff, e = (uint64_t)hp->n_embd;
    moe->gate_exps = experts;
    moe->up_exps = experts + ne;
    moe->down_exps = experts + 2 * ne;
    for (int k = 0; k < ne; k++) {
        if (l->ffn_gate_up_exps.data) {
            moe->gate_exps[k] = rows_of(&l->ffn_gate_up_exps, (uint64_t)(2 * k) * ff, ff);
            moe->up_exps[k] = rows_of(&l->ffn_gate_up_exps, (uint64_t)(2 * k + 1) * ff, ff);
        } else {
            moe->gate_exps[k] = rows_of(&l->ffn_gate_exps, (uint64_t)k * ff, ff);
            moe->up_exps[k] = rows_of(&l->ffn_up_exps, (uint64_t)k * ff, ff);
        }
        moe->down_exps[k] = rows_of(&l->ffn_down_exps, (uint64_t)k * e, e);
    }
    moe->ffn_gate_inp = pn_qwen4exp_qweight(&l->ffn_gate_inp);
    moe->ffn_gate_shexp = pn_qwen4exp_qweight(&l->ffn_gate_shexp);
    moe->ffn_up_shexp = pn_qwen4exp_qweight(&l->ffn_up_shexp);
    moe->ffn_down_shexp = pn_qwen4exp_qweight(&l->ffn_down_shexp);
    moe->ffn_gate_inp_shexp = pn_qwen4exp_qweight(&l->ffn_gate_inp_shexp);
}
