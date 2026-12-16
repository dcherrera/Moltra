/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_oracle_mtp.c
 * @brief  Qwen4 oracle forward: the MTP block (llama.cpp graph_mtp), one row per step.
 *
 * llama.cpp 74e7f44 src/models/qwen4exp.cpp graph_mtp: hnorm (grouped) on the state h,
 * enorm on the token embedding broadcast to every stream, eh_proj on [e | h_s] per stream,
 * then the decoder layer at il = n_layer (fused hc_pre / hc_post, sparse attention with its
 * own caches, MoE), its head mixer and lm_head.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "qwen4exp_oracle_internal.h"

#include <stdio.h>
#include <string.h>

#if defined(__FAST_MATH__)
#error "qwen4exp_oracle_mtp.c must be built without -ffast-math (see ORACLE_CFLAGS)"
#endif

/* R_s = eh_proj [enorm(e) | hnorm_s(h_s)] for every stream. */
static int mtp_input(pn_qwen4exp_oracle *o, const pn_qwen4exp_layer *l, int il, uint32_t token,
                     const float *h, float *R) {
    const pn_qwen4exp_hparams *hp = &o->m->hp;
    const int e = hp->n_embd, hc = hp->hc_count;
    float *emb = o->buf[3], *cat = o->buf[4], *hn = o->buf[5];
    if (!l->enorm.data || !l->hnorm.data || !l->eh_proj.data ||
        qo_embed_row(&o->m->token_embd, token, e, emb) != 0)
        return -1;
    qo_tap(o, "mtp_tok_embd", il, emb, (size_t)e);
    const float *gh = (const float *)l->hnorm.data;
    for (int s = 0; s < hc; s++)
        pn_oracle_rms_norm_row(e, hp->rms_eps, h + (size_t)s * e, gh + (size_t)s * e,
                               hn + (size_t)s * e);
    qo_tap(o, "mtp_hnorm", il, hn, (size_t)hc * e);
    pn_oracle_rms_norm_row(e, hp->rms_eps, emb, (const float *)l->enorm.data, cat);
    for (int s = 0; s < hc; s++) {
        memcpy(cat + e, hn + (size_t)s * e, (size_t)e * sizeof(float));
        if (qo_matvec(o, &l->eh_proj, 0, 0, cat, R + (size_t)s * e) != 0)
            return -1;
    }
    qo_tap(o, "mtp_eh_proj", il, R, (size_t)hc * e);
    return 0;
}

int pn_qwen4exp_oracle_mtp_step(pn_qwen4exp_oracle *o, uint32_t token, const float *h,
                                float *logits, float *h_out) {
    const pn_qwen4exp_model *m = o->m;
    const pn_qwen4exp_hparams *hp = &m->hp;
    const pn_qwen4exp_layer *l = &m->mtp;
    const int il = hp->n_layer, e = hp->n_embd;
    const size_t hcd = (size_t)hp->hc_count * e;
    float *mix = o->buf[0], *y = o->buf[1], *inject = o->buf[2];
    if (!o->mtp_qsa.k || o->n >= o->cap || token >= (uint32_t)hp->n_vocab) {
        fprintf(stderr, "qwen4exp oracle: mtp_step: not an MTP state, full, or bad token\n");
        return -1;
    }
    if (o->ub_left <= 0)
        o->ub_size = o->ub_left = 1;
    const pn_qwen4exp_hc_weights wa = qo_hc_of(l, 0), wf = qo_hc_of(l, 1);
    const pn_qwen4exp_hc_weights head = { &l->hc_head_norm, &l->hc_head_up, NULL,
                                          &l->hc_head_down, NULL };
    if (mtp_input(o, l, il, token, h, o->X) != 0 ||
        qo_hc_mix(o, &wa, il, o->X, mix, inject) != 0 ||
        qo_qsa(o, l, il, &o->mtp_qsa, o->n, mix, y) != 0)
        return -1;
    qo_hc_combine(o, il, o->X, y, inject);
    if (qo_hc_mix(o, &wf, il, o->X, mix, inject) != 0 || qo_moe(o, l, il, mix, y) != 0)
        return -1;
    qo_tap(o, "ffn_out", il, y, (size_t)e);
    qo_hc_combine(o, il, o->X, y, inject);
    qo_tap(o, "h_nextn", il, o->X, hcd);
    if (h_out)
        memcpy(h_out, o->X, hcd * sizeof(float));
    if (qo_hc_mix(o, &head, il, o->X, mix, NULL) != 0)
        return -1;
    qo_tap(o, "result_norm", -1, mix, (size_t)e);
    if (logits) {
        if (qo_matvec(o, &m->output, 0, 0, mix, logits) != 0)
            return -1;
        qo_tap(o, "result_output", -1, logits, (size_t)hp->n_vocab);
    }
    o->n++;
    o->ub_left--;
    return 0;
}

int pn_qwen4exp_oracle_mtp_truncate(pn_qwen4exp_oracle *o, int n) {
    if (n < 0 || n > o->n)
        return -1;
    o->n = n;
    o->ub_left = 0;
    return 0;
}
