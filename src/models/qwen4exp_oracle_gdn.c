/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_oracle_gdn.c
 * @brief  Qwen4 oracle forward: Gated DeltaNet layer (ggml ssm_conv + gated_delta_net).
 *
 * llama.cpp 74e7f44 build_layer_attn_linear: qkvz / beta-alpha matmuls, sigmoid(beta),
 * softplus(alpha + dt) * a, ssm_conv over [state | x], silu, build_gdn_l2_norm (rms_norm
 * with eps / n, then * 1 / sqrt(n)), ggml_compute_forward_gated_delta_net_one_chunk (q / k
 * head = v head % n_k_heads, state rows transposed), rms_norm * w, * sigmoid(z), ssm_out.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "qwen4exp_oracle_internal.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "../oracle/oracle_libm.h"

#if defined(__FAST_MATH__)
#error "qwen4exp_oracle_gdn.c must be built without -ffast-math (see ORACLE_CFLAGS)"
#endif

/* qkv [channels] and z [H_v * S_v] from the merged or split projections. */
static int gdn_project(pn_qwen4exp_oracle *o, const pn_qwen4exp_layer *l, int il, const float *m,
                       float *qkv, float *z, int channels) {
    const pn_qwen4exp_hparams *hp = &o->m->hp;
    const size_t nz = (size_t)hp->ssm_inner;
    if (l->attn_qkv_gate.data) {
        float *all = o->buf[7];
        if (qo_matvec(o, &l->attn_qkv_gate, 0, 0, m, all) != 0)
            return -1;
        qo_tap(o, "linear_attn_qkvz", il, all, (size_t)channels + nz);
        memcpy(qkv, all, (size_t)channels * sizeof(float));
        memcpy(z, all + channels, nz * sizeof(float));
    } else if (qo_matvec(o, &l->attn_qkv, 0, 0, m, qkv) != 0 ||
               qo_matvec(o, &l->attn_gate, 0, 0, m, z) != 0) {
        return -1;
    }
    qo_tap(o, "linear_attn_qkv_mixed", il, qkv, (size_t)channels);
    qo_tap(o, "z", il, z, nz);
    return 0;
}

/* beta = sigmoid(b), gate = softplus(a + dt) * ssm_a, per v head. */
static int gdn_gates(pn_qwen4exp_oracle *o, const pn_qwen4exp_layer *l, int il, const float *m,
                     float *beta, float *gate) {
    const int hv = o->m->hp.ssm_dt_rank;
    float ba[2 * 256];
    if (hv > 256)
        return -1;
    if (l->ssm_beta_alpha.data) {
        if (qo_matvec(o, &l->ssm_beta_alpha, 0, 0, m, ba) != 0)
            return -1;
        qo_tap(o, "beta_alpha", il, ba, (size_t)2 * hv);
    } else if (qo_matvec(o, &l->ssm_beta, 0, 0, m, ba) != 0 ||
               qo_matvec(o, &l->ssm_alpha, 0, 0, m, ba + hv) != 0) {
        return -1;
    }
    const float *dt = (const float *)l->ssm_dt.data, *a = (const float *)l->ssm_a.data;
    float sp[256];
    for (int h = 0; h < hv; h++) {
        beta[h] = pn_oracle_sigmoid(ba[h]);
        sp[h] = pn_oracle_softplus(ba[hv + h] + dt[h]);
        gate[h] = sp[h] * a[h];
    }
    qo_tap(o, "a_softplus", il, sp, (size_t)hv);
    qo_tap(o, "gate", il, gate, (size_t)hv);
    qo_tap(o, "beta_sigmoid", il, beta, (size_t)hv);
    return 0;
}

/* ssm_conv on [state | x] per channel (float sum from 0), state shift, silu over the row. */
static void gdn_conv(pn_qwen4exp_oracle *o, const pn_qwen4exp_layer *l, int il, qo_gdn_state *st,
                     const float *x, float *out, int channels) {
    const int K = o->m->hp.ssm_conv, ns = K - 1;
    const float *w = (const float *)l->ssm_conv1d.data;
    for (int c = 0; c < channels; c++) {
        float *s = st->conv + (size_t)c * ns;
        float sum = 0.0f;
        for (int i = 0; i < K; i++)
            sum += (i < ns ? s[i] : x[c]) * w[(size_t)c * K + i];
        out[c] = sum;
        memmove(s, s + 1, (size_t)(ns - 1) * sizeof(float));
        s[ns - 1] = x[c];
    }
    qo_tap(o, "conv_output_raw", il, out, (size_t)channels);
    pn_oracle_silu_row(channels, out, out);
    qo_tap(o, "conv_output_silu", il, out, (size_t)channels);
}

/* build_gdn_l2_norm on each head row of n: rms_norm(eps / n) then * (1 / sqrtf(n)). */
static void gdn_l2(float eps, int n, int heads, float *x) {
    const float nf = (float)n, inv = 1.0f / sqrtf(nf);
    for (int h = 0; h < heads; h++) {
        float *r = x + (size_t)h * n;
        pn_oracle_rms_norm_row(n, eps / nf, r, NULL, r);
        for (int i = 0; i < n; i++)
            r[i] *= inv;
    }
}

/* One token of ggml's gated delta rule for every v head. */
static void gdn_delta(const pn_qwen4exp_hparams *hp, qo_gdn_state *st, const float *q,
                      const float *k, const float *v, const float *gate, const float *beta,
                      float *out) {
    const int sv = hp->ssm_state, hv = hp->ssm_dt_rank, hk = hp->ssm_n_group;
    const float scale = 1.0f / sqrtf((float)sv);
    float delta[512];
    for (int h = 0; h < hv; h++) {
        float *S = st->S + (size_t)h * sv * sv;
        const float *qh = q + (size_t)(h % hk) * sv, *kh = k + (size_t)(h % hk) * sv;
        const float *vh = v + (size_t)h * sv;
        const float eg = pn_oracle_expf(gate[h]);
        for (int i = 0; i < sv * sv; i++)
            S[i] *= eg;
        for (int j = 0; j < sv; j++)
            delta[j] = (vh[j] - pn_oracle_dot_f32(sv, S + (size_t)j * sv, kh)) * beta[h];
        for (int j = 0; j < sv; j++)
            for (int i = 0; i < sv; i++)
                S[(size_t)j * sv + i] += kh[i] * delta[j];
        for (int j = 0; j < sv; j++)
            out[(size_t)h * sv + j] = pn_oracle_dot_f32(sv, S + (size_t)j * sv, qh) * scale;
    }
}

int qo_gdn(pn_qwen4exp_oracle *o, int il, const float *m, float *out) {
    const pn_qwen4exp_hparams *hp = &o->m->hp;
    const pn_qwen4exp_layer *l = &o->m->layers[il];
    const int sv = hp->ssm_state, hv = hp->ssm_dt_rank, hk = hp->ssm_n_group;
    const int nk = hk * sv, channels = 2 * nk + hv * sv;
    float *qkv = o->buf[3], *z = o->buf[4], *conv = o->buf[5], *att = o->buf[6];
    float beta[256], gate[256];
    if (sv > 512 || gdn_project(o, l, il, m, qkv, z, channels) != 0 ||
        gdn_gates(o, l, il, m, beta, gate) != 0)
        return -1;
    gdn_conv(o, l, il, &o->gdn[il], qkv, conv, channels);
    float *q = conv, *k = conv + nk, *v = conv + 2 * nk;
    gdn_l2(hp->rms_eps, sv, hk, q);
    gdn_l2(hp->rms_eps, sv, hk, k);
    qo_tap(o, "q_conv_predelta", il, q, (size_t)nk);
    qo_tap(o, "k_conv_predelta", il, k, (size_t)nk);
    qo_tap(o, "v_conv_predelta", il, v, (size_t)hv * sv);
    gdn_delta(hp, &o->gdn[il], q, k, v, gate, beta, att);
    qo_tap(o, "attn_output", il, att, (size_t)hv * sv);
    const float *w = (const float *)l->ssm_norm.data;
    for (int h = 0; h < hv; h++) {
        float *r = att + (size_t)h * sv;
        pn_oracle_rms_norm_row(sv, hp->rms_eps, r, w, r);
        for (int i = 0; i < sv; i++)
            r[i] = r[i] * pn_oracle_sigmoid(z[(size_t)h * sv + i]);
    }
    qo_tap(o, "final_output", il, att, (size_t)hv * sv);
    if (qo_matvec(o, &l->ssm_out, 0, 0, att, out) != 0)
        return -1;
    qo_tap(o, "linear_attn_out", il, out, (size_t)hp->n_embd);
    return 0;
}
