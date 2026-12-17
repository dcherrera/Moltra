/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_mtp.c
 * @brief  Qwen4 MTP block on the CPU: fp32 reference, or the oracle (GGML_CPU) path.
 *
 * Written from the Qwen4 MTP design and llama.cpp 74e7f44 graph_mtp. The fp32 path reuses
 * the trunk's blocks (hc mixer, sparse attention with its own state at il = n_layer, the
 * qwen35moe MoE); the GGML_CPU path is qwen4exp_oracle_mtp.c.
 *
 * @status None
 * @issues The MTP file's own token_embd / output copies are not read: the trunk's are
 *         used (ggml-org's and our converter's copies are the same tensors).
 * @todo   None
 */
#include "qwen4exp_mtp.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf_dequant.h"
#include "qwen4exp_moe.h"

struct pn_qwen4exp_mtp {
    const pn_qwen4exp_model *m;
    pn_qwen4exp_oracle *oracle;     /* GGML_CPU numerics: the whole step runs there */
    pn_qwen4exp_qsa_state qsa;
    pn_qwen35moe_config moe_cfg;
    pn_qwen35moe_moe moe;
    pn_qweight *experts;
    pn_arena *arena;
    float *X, *m_in, *y, *inject, *cat, *scratch;
};

static int alloc_fp32(pn_qwen4exp_mtp *t, int cap) {
    const pn_qwen4exp_model *m = t->m;
    const pn_qwen4exp_hparams *hp = &m->hp;
    const size_t e = (size_t)hp->n_embd, hcd = (size_t)hp->hc_count * e;
    size_t sn = pn_qwen4exp_hc_scratch_floats(hp);
    if (pn_qwen4exp_qsa_scratch_floats(hp, cap) > sn)
        sn = pn_qwen4exp_qsa_scratch_floats(hp, cap);
    t->experts = calloc((size_t)3 * hp->n_expert, sizeof(*t->experts));
    t->X = calloc(hcd, sizeof(float));
    t->m_in = calloc(e, sizeof(float));
    t->y = calloc(e, sizeof(float));
    t->inject = calloc((size_t)hp->hc_count, sizeof(float));
    t->cat = calloc(2 * e + hcd, sizeof(float));
    t->scratch = calloc(sn, sizeof(float));
    t->arena = pn_arena_new((size_t)8 << 20);
    if (!t->experts || !t->X || !t->m_in || !t->y || !t->inject || !t->cat || !t->scratch ||
        !t->arena || pn_qwen4exp_qsa_init(&t->qsa, hp, hp->n_layer, cap) != 0)
        return -1;
    pn_qwen4exp_moe_config(hp, &t->moe_cfg);
    pn_qwen4exp_moe_bind(hp, &m->mtp, t->experts, &t->moe);
    return 0;
}

pn_qwen4exp_mtp *pn_qwen4exp_mtp_new(const pn_qwen4exp_model *m, int cap,
                                     pn_qwen4exp_numerics numerics) {
    if (!m || !m->has_mtp) {
        fprintf(stderr, "qwen4exp: mtp_new: no MTP block bound\n");
        return NULL;
    }
    pn_qwen4exp_mtp *t = calloc(1, sizeof(*t));
    if (!t)
        return NULL;
    t->m = m;
    const int rc = numerics == PN_QWEN4EXP_NUMERICS_GGML_CPU
                       ? ((t->oracle = pn_qwen4exp_oracle_new_mtp(m, cap)) ? 0 : -1)
                       : alloc_fp32(t, cap);
    if (rc != 0) {
        fprintf(stderr, "qwen4exp: mtp_new failed\n");
        pn_qwen4exp_mtp_free(t);
        return NULL;
    }
    return t;
}

void pn_qwen4exp_mtp_free(pn_qwen4exp_mtp *t) {
    if (!t)
        return;
    pn_qwen4exp_oracle_free(t->oracle);
    pn_qwen4exp_qsa_free(&t->qsa);
    pn_arena_free(t->arena);
    free(t->experts);
    free(t->X);
    free(t->m_in);
    free(t->y);
    free(t->inject);
    free(t->cat);
    free(t->scratch);
    free(t);
}

/* y = (x / rms(x)) * w over n (fp32). */
static void rms_row(const float *x, int n, const float *w, float eps, float *y) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++)
        ss += x[i] * x[i];
    const float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++)
        y[i] = x[i] * inv * w[i];
}

/* X_s = eh_proj [enorm(e) | hnorm_s(h_s)] for every stream. */
static int mtp_input(pn_qwen4exp_mtp *t, uint32_t token, const float *h) {
    const pn_qwen4exp_model *m = t->m;
    const pn_qwen4exp_hparams *hp = &m->hp;
    const pn_qwen4exp_layer *l = &m->mtp;
    const int e = hp->n_embd;
    float *emb = t->cat + 2 * (size_t)e;
    const size_t rb = pn_gguf_type_size(m->token_embd.type, (size_t)e);
    if (pn_dequantize((const uint8_t *)m->token_embd.data + (size_t)token * rb, emb, (size_t)e,
                      m->token_embd.type) != 0)
        return -1;
    rms_row(emb, e, (const float *)l->enorm.data, hp->rms_eps, t->cat);
    const pn_qweight eh = pn_qwen4exp_qweight(&l->eh_proj);
    for (int s = 0; s < hp->hc_count; s++) {
        rms_row(h + (size_t)s * e, e, (const float *)l->hnorm.data + (size_t)s * e, hp->rms_eps,
                t->cat + e);
        pn_qmv(&eh, t->cat, t->X + (size_t)s * e);
    }
    return 0;
}

static int step_fp32(pn_qwen4exp_mtp *t, uint32_t token, const float *h, float *logits,
                     float *h_out) {
    const pn_qwen4exp_model *m = t->m;
    const pn_qwen4exp_hparams *hp = &m->hp;
    const pn_qwen4exp_layer *l = &m->mtp;
    const pn_qwen4exp_hc_weights wa = { &l->hc_attn_norm, &l->hc_attn_up,
        l->hc_attn_down_inject.data ? &l->hc_attn_down_inject : NULL,
        l->hc_attn_down.data ? &l->hc_attn_down : NULL,
        l->hc_attn_inject.data ? &l->hc_attn_inject : NULL };
    const pn_qwen4exp_hc_weights wf = { &l->hc_ffn_norm, &l->hc_ffn_up,
        l->hc_ffn_down_inject.data ? &l->hc_ffn_down_inject : NULL,
        l->hc_ffn_down.data ? &l->hc_ffn_down : NULL,
        l->hc_ffn_inject.data ? &l->hc_ffn_inject : NULL };
    const pn_qwen4exp_hc_weights head = { &l->hc_head_norm, &l->hc_head_up, NULL,
                                          &l->hc_head_down, NULL };
    if (mtp_input(t, token, h) != 0 ||
        pn_qwen4exp_hc_mix(hp, &wa, t->X, t->m_in, t->inject, t->scratch) != 0 ||
        pn_qwen4exp_qsa_step(m, &t->qsa, t->m_in, NULL, NULL, t->y, t->scratch) != 0)
        return -1;
    pn_qwen4exp_hc_combine(hp, t->X, t->y, t->inject);
    pn_arena_reset(t->arena);
    if (pn_qwen4exp_hc_mix(hp, &wf, t->X, t->m_in, t->inject, t->scratch) != 0 ||
        pn_qwen35moe_moe_block(&t->moe, &t->moe_cfg, t->m_in, t->arena, t->y, NULL) != 0)
        return -1;
    pn_qwen4exp_hc_combine(hp, t->X, t->y, t->inject);
    if (h_out)
        memcpy(h_out, t->X, (size_t)hp->hc_count * hp->n_embd * sizeof(float));
    if (pn_qwen4exp_hc_mix(hp, &head, t->X, t->m_in, NULL, t->scratch) != 0)
        return -1;
    if (logits) {
        const pn_qweight out = pn_qwen4exp_qweight(&m->output);
        pn_qmv(&out, t->m_in, logits);
    }
    return 0;
}

int pn_qwen4exp_mtp_step(pn_qwen4exp_mtp *t, uint32_t token, const float *h, float *logits,
                         float *h_out) {
    if (t->oracle)
        return pn_qwen4exp_oracle_mtp_step(t->oracle, token, h, logits, h_out);
    if (token >= (uint32_t)t->m->hp.n_vocab || t->qsa.n >= t->qsa.cap) {
        fprintf(stderr, "qwen4exp: mtp_step: full or token %u out of range\n", token);
        return -1;
    }
    return step_fp32(t, token, h, logits, h_out);
}

int pn_qwen4exp_mtp_truncate(pn_qwen4exp_mtp *t, int n) {
    if (t->oracle)
        return pn_qwen4exp_oracle_mtp_truncate(t->oracle, n);
    if (n < 0 || n > t->qsa.n)
        return -1;
    t->qsa.n = n;
    return 0;
}

pn_qwen4exp_oracle *pn_qwen4exp_mtp_oracle(pn_qwen4exp_mtp *t) {
    return t ? t->oracle : NULL;
}
