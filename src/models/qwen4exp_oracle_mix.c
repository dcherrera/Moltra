/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_oracle_mix.c
 * @brief  Qwen4 oracle forward: hyper-connection mixer / combine, PLE layer, MoE.
 *
 * llama.cpp 74e7f44: build_hc_mix / build_hc_combine (fused dsv4_hc_pre_gated / hc_post
 * for il >= 0), build_ple, build_layer_ffn + llm_graph_context::build_moe_ffn. The fused
 * hc_pre (0 + g0 + ..., scale * sum) and the trunk head's unfused one (g0 + g1 + ...,
 * sum * scale) round the same: 0 + g0 == g0 (up to the sign of a zero) and * commutes.
 *
 * @status None
 * @issues Exact ties in the router's soft-max probabilities are ordered by expert index;
 *         ggml's std::sort leaves their order unspecified (it changes only the order of
 *         the expert sum, or the set when the tie is at rank n_used: G1's internal-tie rule).
 * @todo   None
 */
#include "qwen4exp_oracle_internal.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "../oracle/oracle_libm.h"

#if defined(__FAST_MATH__)
#error "qwen4exp_oracle_mix.c must be built without -ffast-math (see ORACLE_CFLAGS)"
#endif

/* Each stream's row through rms_norm, times its slice of the [n_embd, hc] gamma. */
static void grouped_norm(const pn_qwen4exp_hparams *hp, const float *x, const pn_qwen4exp_tensor *g,
                         float *y) {
    const int e = hp->n_embd;
    const float *w = (const float *)g->data;
    for (int s = 0; s < hp->hc_count; s++)
        pn_oracle_rms_norm_row(e, hp->rms_eps, x + (size_t)s * e, w + (size_t)s * e,
                               y + (size_t)s * e);
}

int qo_hc_mix(pn_qwen4exp_oracle *o, const pn_qwen4exp_hc_weights *w, int il, const float *X,
              float *m, float *inject) {
    const pn_qwen4exp_hparams *hp = &o->m->hp;
    const int hc = hp->hc_count, e = hp->n_embd, lr = hp->hc_low_rank;
    const size_t hcd = (size_t)hc * e;
    const float scale = 1.0f / (float)hc;
    float *xn = o->buf[3], *lo = o->buf[4], *gate = o->buf[5];
    if (!w->norm->data || w->norm->type != GGUF_QUANT_F32) {
        fprintf(stderr, "qwen4exp oracle: hc_mix: norm weight missing or not F32\n");
        return -1;
    }
    grouped_norm(hp, X, w->norm, xn);
    qo_tap(o, "hc_norm", il, xn, hcd);
    if (qo_matvec(o, w->down_inject ? w->down_inject : w->down, 0, 0, xn, lo) != 0)
        return -1;
    const int n_lo = w->down_inject ? lr + hc : lr;
    for (int k = 0; k < n_lo; k++)
        lo[k] *= scale;
    if (w->down_inject && inject) {
        memcpy(inject, lo + lr, (size_t)hc * sizeof(float));
        qo_tap(o, "hc_inject", il, inject, (size_t)hc);
    }
    pn_oracle_silu_row(lr, lo, lo);
    if (qo_matvec(o, w->up, 0, 0, lo, gate) != 0)
        return -1;
    qo_tap(o, "hc_gate", il, gate, hcd);
    for (int i = 0; i < e; i++) {
        float sum = 0.0f;
        for (int s = 0; s < hc; s++) {
            const size_t k = (size_t)s * e + i;
            sum += xn[k] * pn_oracle_sigmoid(gate[k]);
        }
        m[i] = sum * scale;
    }
    qo_tap(o, "hc_mixed", il, m, (size_t)e);
    if (!w->down_inject && inject) {
        if (!w->inject || qo_matvec(o, w->inject, 0, 0, xn, inject) != 0)
            return -1;
        for (int k = 0; k < hc; k++)
            inject[k] *= scale;
        qo_tap(o, "hc_inject", il, inject, (size_t)hc);
    }
    return 0;
}

void qo_hc_combine(pn_qwen4exp_oracle *o, int il, float *X, const float *y, const float *inject) {
    const pn_qwen4exp_hparams *hp = &o->m->hp;
    const int e = hp->n_embd;
    for (int s = 0; s < hp->hc_count; s++) {
        const float w = pn_oracle_sigmoid(inject[s]) * 2.0f;
        for (int i = 0; i < e; i++)
            X[(size_t)s * e + i] = y[i] * w + X[(size_t)s * e + i];
    }
    qo_tap(o, "hc_combine", il, X, (size_t)hp->hc_count * e);
}

/* The dilated depthwise conv of one token: taps oldest first from the history, then N. */
static int ple_conv(pn_qwen4exp_oracle *o, const pn_qwen4exp_layer *l, const float *N, float *out) {
    const pn_qwen4exp_hparams *hp = &o->m->hp;
    const int K = hp->ple_conv_kernel, dil = hp->ple_dilation, hist = (K - 1) * dil;
    const size_t hcd = (size_t)hp->hc_count * hp->n_embd;
    const int is_bf16 = l->ple_conv1d.type == GGUF_QUANT_BF16;
    if (!is_bf16 && l->ple_conv1d.type != GGUF_QUANT_F32) {
        fprintf(stderr, "qwen4exp oracle: ple_conv1d type %d not covered\n",
                (int)l->ple_conv1d.type);
        return -1;
    }
    /* BF16 weights: ggml rounds the activation to bf16 first. F32 weights (our converter's
     * files): plain fp32 products; the G0 short-dump gate on the real file is what checks it. */
    const uint16_t *wb = (const uint16_t *)l->ple_conv1d.data;
    const float *wf = (const float *)l->ple_conv1d.data;
    for (size_t c = 0; c < hcd; c++) {
        double sum = 0.0;
        for (int k = 0; k < K; k++) {
            const int t = k * dil;   /* index into [hist rows | this token] */
            const float v = t < hist ? o->ple_hist[(size_t)t * hcd + c] : N[c];
            if (is_bf16) {
                const float vb = pn_oracle_bf16_to_fp32(pn_oracle_fp32_to_bf16(v));
                sum += (double)(pn_oracle_bf16_to_fp32(wb[c * (size_t)K + k]) * vb);
            } else {
                sum += (double)(wf[c * (size_t)K + k] * v);
            }
        }
        out[c] = (float)sum;
    }
    memmove(o->ple_hist, o->ple_hist + hcd, (size_t)(hist - 1) * hcd * sizeof(float));
    memcpy(o->ple_hist + (size_t)(hist - 1) * hcd, N, hcd * sizeof(float));
    pn_oracle_silu_row((int)hcd, out, out);
    return 0;
}

int qo_ple(pn_qwen4exp_oracle *o, int il, uint32_t token, float *X) {
    const pn_qwen4exp_model *m = o->m;
    const pn_qwen4exp_hparams *hp = &m->hp;
    const pn_qwen4exp_layer *l = &m->layers[il];
    const int e = hp->n_embd, hc = hp->hc_count;
    const size_t hcd = (size_t)hc * e;
    float *E = o->buf[3], *key = o->buf[4], *val = o->buf[5], *q = o->buf[6], *gv = o->buf[7];
    uint64_t rows[PN_QWEN4EXP_MAX_PLE_HEADS];
    pn_qwen4exp_ple_rows(hp, &o->ple_ctx, token, rows);
    pn_qwen4exp_ple_ctx_push(&o->ple_ctx, hp, token);
    const uint64_t all = hp->ple_n_heads >= 64 ? ~0ull : (1ull << hp->ple_n_heads) - 1;
    if (pn_qwen4exp_engram_gather(hp, &m->engram, rows, 0, m->engram.ne[1], E) != all)
        return -1;
    qo_tap(o, "ple_embd", -1, E, (size_t)e);
    if (qo_matvec(o, &l->ple_key, 0, 0, E, key) != 0 ||
        qo_matvec(o, &l->ple_value, 0, 0, E, val) != 0)
        return -1;
    grouped_norm(hp, key, &l->ple_norm_key, key);
    grouped_norm(hp, X, &l->ple_norm_query, q);
    float gate[PN_QWEN4EXP_MAX_NGRAM * 8];
    for (int s = 0; s < hc; s++) {
        const float sc = pn_oracle_dot_f32(e, key + (size_t)s * e, q + (size_t)s * e) *
                         (1.0f / sqrtf((float)e));
        const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
        const float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
        gate[s] = pn_oracle_sigmoid(sgn * mag);
        for (int i = 0; i < e; i++)
            gv[(size_t)s * e + i] = val[i] * gate[s];
    }
    qo_tap(o, "ple_gate", il, gate, (size_t)hc);
    qo_tap(o, "ple_gated_value", il, gv, hcd);
    grouped_norm(hp, gv, &l->ple_norm_conv, q);
    if (ple_conv(o, l, q, key) != 0)
        return -1;
    qo_tap(o, "ple_conv_out", il, key, hcd);
    for (size_t k = 0; k < hcd; k++)
        X[k] = X[k] + (gv[k] + key[k]);
    return 0;
}

/* Top n of probs, descending; ties by expert index. */
static void top_experts(const float *p, int n_expert, int n, int *sel) {
    for (int k = 0; k < n; k++) {
        int best = -1;
        for (int x = 0; x < n_expert; x++) {
            int taken = 0;
            for (int j = 0; j < k; j++)
                taken |= sel[j] == x;
            if (!taken && (best < 0 || p[x] > p[best]))
                best = x;
        }
        sel[k] = best;
    }
}

/* gate / up rows of expert x: merged [gate | up] blocks, or the split tensors. */
static int expert_gate_up(pn_qwen4exp_oracle *o, const pn_qwen4exp_layer *l, int x, const float *m,
                          float *gate, float *up) {
    const uint64_t ff = (uint64_t)o->m->hp.expert_ff;
    if (l->ffn_gate_up_exps.data)
        return qo_matvec(o, &l->ffn_gate_up_exps, (uint64_t)(2 * x) * ff, ff, m, gate) ||
               qo_matvec(o, &l->ffn_gate_up_exps, (uint64_t)(2 * x + 1) * ff, ff, m, up);
    return qo_matvec(o, &l->ffn_gate_exps, (uint64_t)x * ff, ff, m, gate) ||
           qo_matvec(o, &l->ffn_up_exps, (uint64_t)x * ff, ff, m, up);
}

static int moe_routed(pn_qwen4exp_oracle *o, const pn_qwen4exp_layer *l, int il, const float *m,
                      float *out) {
    const pn_qwen4exp_hparams *hp = &o->m->hp;
    const int ne = hp->n_expert, nu = hp->n_expert_used, ff = hp->expert_ff, e = hp->n_embd;
    float *lg = o->buf[3], *pr = lg + ne, *w = pr + ne, *gate = o->buf[4], *up = o->buf[5];
    float *sw = o->buf[6], *dn = o->buf[7];
    int sel[64];
    if (nu > 64 || qo_matvec(o, &l->ffn_gate_inp, 0, 0, m, lg) != 0)
        return -1;
    qo_tap(o, "ffn_moe_logits", il, lg, (size_t)ne);
    pn_oracle_soft_max_row(ne, pr, lg);
    qo_tap(o, "ffn_moe_probs", il, pr, (size_t)ne);
    top_experts(pr, ne, nu, sel);
    for (int k = 0; k < nu; k++)
        w[k] = pr[sel[k]];
    qo_tap(o, "ffn_moe_weights", il, w, (size_t)nu);
    float sum = pn_oracle_sum_f32(nu, w);
    qo_tap(o, "ffn_moe_weights_sum", il, &sum, 1);
    sum = fmaxf(fminf(sum, INFINITY), 6.103515625e-5f);
    for (int k = 0; k < nu; k++)
        w[k] = w[k] / sum;
    qo_tap(o, "ffn_moe_weights_norm", il, w, (size_t)nu);
    for (int k = 0; k < nu; k++) {
        float *g = gate + (size_t)k * ff, *u = up + (size_t)k * ff, *s = sw + (size_t)k * ff;
        float *d = dn + (size_t)k * e;
        if (expert_gate_up(o, l, sel[k], m, g, u) != 0)
            return -1;
        pn_oracle_swiglu_row(ff, s, g, u);
        if (qo_matvec(o, &l->ffn_down_exps, (uint64_t)sel[k] * e, (uint64_t)e, s, d) != 0)
            return -1;
        for (int i = 0; i < e; i++)
            d[i] = d[i] * w[k];
    }
    qo_tap(o, "ffn_moe_gate", il, gate, (size_t)nu * ff);
    qo_tap(o, "ffn_moe_up", il, up, (size_t)nu * ff);
    qo_tap(o, "ffn_moe_swiglu", il, sw, (size_t)nu * ff);
    qo_tap(o, "ffn_moe_weighted", il, dn, (size_t)nu * e);
    for (int i = 0; i < e; i++) {
        float acc = dn[i];
        for (int k = 1; k < nu; k++)
            acc = acc + dn[(size_t)k * e + i];
        out[i] = acc;
    }
    qo_tap(o, "ffn_moe_out", il, out, (size_t)e);
    return 0;
}

int qo_moe(pn_qwen4exp_oracle *o, const pn_qwen4exp_layer *l, int il, const float *m, float *out) {
    const pn_qwen4exp_hparams *hp = &o->m->hp;
    const int e = hp->n_embd, sf = hp->shared_ff;
    if (moe_routed(o, l, il, m, out) != 0)
        return -1;
    if (!l->ffn_up_shexp.data)
        return 0;
    float *g = o->buf[3], *u = o->buf[4], *s = o->buf[5], *d = o->buf[6], sg = 0.0f;
    if (qo_matvec(o, &l->ffn_gate_shexp, 0, 0, m, g) != 0 ||
        qo_matvec(o, &l->ffn_up_shexp, 0, 0, m, u) != 0)
        return -1;
    qo_tap(o, "ffn_gate", il, g, (size_t)sf);
    qo_tap(o, "ffn_up", il, u, (size_t)sf);
    pn_oracle_swiglu_row(sf, s, g, u);
    qo_tap(o, "ffn_swiglu", il, s, (size_t)sf);
    if (qo_matvec(o, &l->ffn_down_shexp, 0, 0, s, d) != 0 ||
        qo_matvec(o, &l->ffn_gate_inp_shexp, 0, 0, m, &sg) != 0)
        return -1;
    qo_tap(o, "ffn_shexp", il, d, (size_t)e);
    qo_tap(o, "shared_expert_gate", il, &sg, 1);
    sg = pn_oracle_sigmoid(sg);
    qo_tap(o, "shared_expert_gate_sigmoid", il, &sg, 1);
    for (int i = 0; i < e; i++)
        d[i] = d[i] * sg;
    qo_tap(o, "ffn_shexp_gated", il, d, (size_t)e);
    for (int i = 0; i < e; i++)
        out[i] = out[i] + d[i];
    return 0;
}
