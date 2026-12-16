/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_gdn.c
 * @brief  Qwen4 Gated DeltaNet: binds a qwen4exp layer to the shared qwen35moe GDN.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "qwen4exp_gdn.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Rows [r0, r0 + n) of a bound tensor as a pn_qweight. */
static pn_qweight row_view(const pn_qwen4exp_tensor *t, uint64_t r0, uint64_t n) {
    pn_qweight w = pn_qwen4exp_qweight(t);
    w.data = (const uint8_t *)w.data + r0 * w.row_stride;
    w.rows = (int)n;
    return w;
}

static float *f32_data(const pn_qwen4exp_tensor *t, const char *what, int il) {
    if (!t->data || t->type != GGUF_QUANT_F32) {
        fprintf(stderr, "qwen4exp: layer %d %s must be F32 (type %d)\n", il, what, (int)t->type);
        return NULL;
    }
    return (float *)t->data;   /* read-only mmap; qwen35moe only reads it */
}

static void fill_config(const pn_qwen4exp_hparams *hp, pn_qwen35moe_config *c) {
    memset(c, 0, sizeof(*c));
    c->n_embd = hp->n_embd;
    c->rms_norm_eps = hp->rms_eps;
    c->ssm_state = hp->ssm_state;
    c->ssm_n_group = hp->ssm_n_group;
    c->ssm_dt_rank = hp->ssm_dt_rank;
    c->ssm_d_inner = hp->ssm_inner;
    c->ssm_conv = hp->ssm_conv;
    c->conv_dim = 2 * hp->ssm_state * hp->ssm_n_group + hp->ssm_inner;
    c->ssm_gate_sigmoid = 1;
}

int pn_qwen4exp_gdn_bind(const pn_qwen4exp_model *m, int il, pn_qwen4exp_gdn *g) {
    const pn_qwen4exp_hparams *hp = &m->hp;
    memset(g, 0, sizeof(*g));
    if (il < 0 || il >= hp->n_layer || !hp->is_recurrent[il]) {
        fprintf(stderr, "qwen4exp: layer %d is not a GDN layer\n", il);
        return -1;
    }
    const pn_qwen4exp_layer *l = &m->layers[il];
    fill_config(hp, &g->cfg);
    const uint64_t conv = (uint64_t)g->cfg.conv_dim, dt = (uint64_t)hp->ssm_dt_rank;
    if (l->attn_qkv_gate.data) {
        g->layer.attn_qkv = row_view(&l->attn_qkv_gate, 0, conv);
        g->layer.attn_gate = row_view(&l->attn_qkv_gate, conv, (uint64_t)hp->ssm_inner);
    } else {
        g->layer.attn_qkv = pn_qwen4exp_qweight(&l->attn_qkv);
        g->layer.attn_gate = pn_qwen4exp_qweight(&l->attn_gate);
    }
    if (l->ssm_beta_alpha.data) {
        g->layer.ssm_beta = row_view(&l->ssm_beta_alpha, 0, dt);
        g->layer.ssm_alpha = row_view(&l->ssm_beta_alpha, dt, dt);
    } else {
        g->layer.ssm_beta = pn_qwen4exp_qweight(&l->ssm_beta);
        g->layer.ssm_alpha = pn_qwen4exp_qweight(&l->ssm_alpha);
    }
    g->layer.ssm_out = pn_qwen4exp_qweight(&l->ssm_out);
    g->layer.ssm_conv1d = f32_data(&l->ssm_conv1d, "ssm_conv1d", il);
    g->layer.ssm_a = f32_data(&l->ssm_a, "ssm_a", il);
    g->layer.ssm_dt = f32_data(&l->ssm_dt, "ssm_dt", il);
    g->layer.ssm_norm = f32_data(&l->ssm_norm, "ssm_norm", il);
    if (!g->layer.ssm_conv1d || !g->layer.ssm_a || !g->layer.ssm_dt || !g->layer.ssm_norm)
        return -1;
    pn_qwen35moe_ssm_state *s = &g->state;
    s->conv_dim = g->cfg.conv_dim;
    s->conv_minus_1 = hp->ssm_conv - 1;
    s->state_size = hp->ssm_state;
    s->n_v_heads = hp->ssm_dt_rank;
    s->conv_state = calloc((size_t)s->conv_minus_1 * (size_t)s->conv_dim, sizeof(float));
    s->ssm_state = calloc((size_t)hp->ssm_state * (size_t)hp->ssm_state * dt, sizeof(float));
    if (!s->conv_state || !s->ssm_state) {
        pn_qwen4exp_gdn_free(g);
        return -1;
    }
    return 0;
}

int pn_qwen4exp_gdn_step(pn_qwen4exp_gdn *g, const float *x, pn_arena *arena, float *out) {
    return pn_qwen35moe_ssm_block(&g->layer, &g->cfg, x, &g->state, arena, out, NULL);
}

void pn_qwen4exp_gdn_free(pn_qwen4exp_gdn *g) {
    if (!g)
        return;
    free(g->state.conv_state);
    free(g->state.ssm_state);
    g->state.conv_state = NULL;
    g->state.ssm_state = NULL;
}
