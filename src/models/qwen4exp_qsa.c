/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_qsa.c
 * @brief  Qwen4 sparse attention (QSA), CPU reference: block indexer, selection, gated GQA.
 *
 * Written from the Qwen4 sparse-attention design. Decode-order reference: one token per call; prefill is
 * the same call per token (each query has its own selection). Selection ties at the last
 * budget slot keep the lower block index (the reference leaves that order unspecified).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "qwen4exp.h"
#include "qwen35moe_kv_q4.h"
#include "../oracle/oracle_ops.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int pn_qwen4exp_qsa_init(pn_qwen4exp_qsa_state *st, const pn_qwen4exp_hparams *hp, int il, int cap) {
    memset(st, 0, sizeof(*st));
    const size_t kv = (size_t)hp->n_head_kv * (size_t)hp->head_dim_k;
    st->il = il;
    st->cap = cap;
    st->k = calloc((size_t)cap * kv, sizeof(float));
    st->v = calloc((size_t)cap * (size_t)hp->n_head_kv * (size_t)hp->head_dim_v, sizeof(float));
    st->idx_raw = calloc((size_t)cap * (size_t)hp->idx_head_dim, sizeof(float));
    st->idx_pool = calloc((size_t)(cap / hp->compress_ratio + 1) * (size_t)hp->idx_head_dim,
                          sizeof(float));
    if (!st->k || !st->v || !st->idx_raw || !st->idx_pool) {
        pn_qwen4exp_qsa_free(st);
        return -1;
    }
    return 0;
}

void pn_qwen4exp_qsa_free(pn_qwen4exp_qsa_state *st) {
    if (!st)
        return;
    free(st->k);
    free(st->v);
    free(st->idx_raw);
    free(st->idx_pool);
    free(st->kq);
    free(st->vq);
    memset(st, 0, sizeof(*st));
}

int pn_qwen4exp_qsa_body_alloc(pn_qwen4exp_qsa_state *st, const pn_qwen4exp_hparams *hp) {
    const size_t rows = (size_t)st->cap * (size_t)hp->n_head_kv;
    if (!st->kq)
        st->kq = calloc(rows * (size_t)hp->head_dim_k, sizeof(float));
    if (!st->vq)
        st->vq = calloc(rows * (size_t)hp->head_dim_v, sizeof(float));
    return st->kq && st->vq ? 0 : -1;
}

const char *pn_qwen4exp_kv_name(int kv_type) {
    return kv_type == PN_QWEN4EXP_KV_FP32 ? "fp32"
           : kv_type == PN_QWEN4EXP_KV_F16 ? "f16"
           : kv_type == PN_QWEN4EXP_KV_Q8 ? "q8"
           : kv_type == PN_QWEN4EXP_KV_Q4 ? "q4"
           : kv_type == PN_QWEN4EXP_KV_Q8W ? "q8w" : "?";
}

int pn_qwen4exp_kv_parse(const char *name) {
    for (int t = PN_QWEN4EXP_KV_FP32; name && t <= PN_QWEN4EXP_KV_Q8W; t++)
        if (strcmp(name, pn_qwen4exp_kv_name(t)) == 0)
            return t;
    return -1;
}

size_t pn_qwen4exp_kv_row_bytes(int kv_type, int head_dim) {
    if (head_dim <= 0)
        return 0;
    if (kv_type == PN_QWEN4EXP_KV_FP32)
        return (size_t)head_dim * sizeof(float);
    if (kv_type == PN_QWEN4EXP_KV_F16)
        return (size_t)head_dim * 2;
    if ((kv_type == PN_QWEN4EXP_KV_Q8 || kv_type == PN_QWEN4EXP_KV_Q8W) && head_dim % 32 == 0)
        return (size_t)head_dim / 32 * 34;
    if (kv_type == PN_QWEN4EXP_KV_Q4 && head_dim % 32 == 0)
        return (size_t)pn_kvq4_row_bytes(head_dim);
    return 0;
}

void pn_qwen4exp_kv_round_row(int kv_type, float *x, int n) {
    if (kv_type == PN_QWEN4EXP_KV_F16) {
        for (int i = 0; i < n; i++)
            x[i] = pn_oracle_round_fp16(x[i]);
        return;
    }
    if (kv_type == PN_QWEN4EXP_KV_Q4) {
        for (int b = 0; b + PN_KVQ4_BLK <= n; b += PN_KVQ4_BLK) {
            uint8_t q[PN_KVQ4_BLK_BYTES];
            pn_kvq4_quant_row(x + b, q, PN_KVQ4_BLK);
            pn_kvq4_dequant_row(q, x + b, PN_KVQ4_BLK);
        }
        return;
    }
    if (kv_type != PN_QWEN4EXP_KV_Q8 && kv_type != PN_QWEN4EXP_KV_Q8W)
        return;
    for (int b = 0; b + 32 <= n; b += 32) {
        uint8_t blk[34];
        uint16_t dh;
        pn_oracle_quantize_q8_0(32, x + b, blk);
        memcpy(&dh, blk, 2);
        const float d = pn_oracle_fp16_to_fp32(dh);
        for (int j = 0; j < 32; j++)
            x[b + j] = (float)(int8_t)blk[2 + j] * d;
    }
}

uint64_t pn_qwen4exp_stage_state_bytes(const pn_qwen4exp_hparams *hp, int n_stage, int n_rank,
                                       int stage, int kv_type, int idx_f16, int cap) {
    return pn_qwen4exp_rank_state_bytes(hp, n_stage, n_rank, stage, 0, kv_type, idx_f16, cap);
}

uint64_t pn_qwen4exp_rank_state_bytes(const pn_qwen4exp_hparams *hp, int n_stage, int n_rank,
                                      int stage, int rank, int kv_type, int idx_f16, int cap) {
    const size_t row = pn_qwen4exp_kv_row_bytes(kv_type, hp ? hp->head_dim_k : 0);
    const int qr = n_rank <= 2 ? n_rank : 2;   /* more ranks: each QSA layer on one board pair */
    if (!hp || n_stage < 1 || n_rank < 1 || stage < 0 || stage >= n_stage || cap < 1 || !row ||
        rank < 0 || rank >= n_rank || hp->n_head_kv % qr != 0 || hp->compress_ratio < 1 ||
        (n_rank > 2 && n_rank % 2))
        return 0;
    const uint64_t ie = idx_f16 ? 2 : sizeof(float), id = (uint64_t)hp->idx_head_dim;
    const uint64_t kvh = (uint64_t)(hp->n_head_kv / qr);
    const uint64_t shadow = pn_qwen4exp_kv_shadowed(kv_type)   /* fp16 sink + window ring, K and V */
                                ? 2 * kvh * (PN_KVQ4_SINKMAX + PN_KVQ4_WMAX) * (uint64_t)hp->head_dim_k * 2
                                : 0;
    const uint64_t per_layer = 2 * kvh * (uint64_t)cap * row + shadow +
                               (uint64_t)hp->compress_ratio * id * ie +
                               ((uint64_t)cap / (uint64_t)hp->compress_ratio + 1) * id * ie;
    uint64_t total = 0;
    int q = 0;   /* QSA layers before il; with more than two ranks board pair b holds q % pairs == b */
    for (int il = stage * hp->n_layer / n_stage; il < (stage + 1) * hp->n_layer / n_stage; il++)
        if (!hp->is_recurrent[il])
            total += n_rank <= 2 || q++ % (n_rank / 2) == rank / 2 ? per_layer : 0;
    return total;
}

size_t pn_qwen4exp_qsa_scratch_floats(const pn_qwen4exp_hparams *hp, int cap) {
    const size_t q = (size_t)hp->n_head * (size_t)hp->head_dim_k;
    return 4 * q + (size_t)hp->n_head_kv * (size_t)hp->head_dim_k +
           (size_t)hp->idx_n_head * (size_t)hp->idx_head_dim + 2 * (size_t)cap;
}

/* RMS norm of one head in place, times gamma (F32). */
static void head_norm(float *x, int d, const float *gamma, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < d; i++)
        ss += x[i] * x[i];
    const float inv = 1.0f / sqrtf(ss / (float)d + eps);
    for (int i = 0; i < d; i++)
        x[i] = x[i] * inv * gamma[i];
}

/* NeoX rotate-half on dims [0, rope_dim) at position pos; the rest of the head is untouched. */
static void rope_neox(float *x, int rope_dim, float theta, int pos) {
    const int half = rope_dim / 2;
    for (int i = 0; i < half; i++) {
        const float ang = (float)pos * powf(theta, -2.0f * (float)i / (float)rope_dim);
        const float c = cosf(ang), s = sinf(ang), a = x[i], b = x[i + half];
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

/* G3 replay (qwen4exp_replay.c): dump this position's scores and selected blocks, and with a replay
 * file attend that run's blocks instead (the dump still holds this run's own choice). Only called when a
 * dump or replay switch is on. sel holds the budget selected blocks, each as cr consecutive tokens. */
static void qsa_dump_and_replay(int il, int p, int n_blocks, int cr, int budget, const float *score,
                                int *sel) {
    int *blocks = malloc((size_t)budget * sizeof(int));
    if (!blocks)
        return;
    for (int i = 0; i < budget; i++)
        blocks[i] = sel[i * cr] / cr;
    pn_qwen4exp_idx_dump(il, p, n_blocks, score, blocks, budget);
    free(blocks);
    const int *replayed = pn_qwen4exp_idx_replay(il, p, n_blocks, budget);
    for (int i = 0; replayed && i < budget; i++)
        for (int j = 0; j < cr; j++)
            sel[i * cr + j] = replayed[i] * cr + j;
}

/* Indexer for the token at p: raw key, pooled key when block p/4 completes, and selection.
 * Writes the selected token positions to sel (ascending) and returns their count. */
static int qsa_select(const pn_qwen4exp_model *m, pn_qwen4exp_qsa_state *st, const float *x,
                      float *qi, float *score, int *sel) {
    const pn_qwen4exp_hparams *hp = &m->hp;
    const pn_qwen4exp_layer *l = pn_qwen4exp_block(m, st->il);
    const int p = st->n, id = hp->idx_head_dim, cr = hp->compress_ratio;
    const pn_qweight wk = pn_qwen4exp_qweight(&l->idx_k_proj), wq = pn_qwen4exp_qweight(&l->idx_q_proj);
    float *raw = st->idx_raw + (size_t)p * id;
    pn_qmv(&wk, x, raw);
    if (st->idx_f16)   /* the f16 cache: the raw key rounds as it lands, before pooling */
        for (int i = 0; i < id; i++)
            raw[i] = pn_oracle_round_fp16(raw[i]);
    if ((p + 1) % cr == 0) {
        const int b = p / cr;
        float *pk = st->idx_pool + (size_t)b * id;
        for (int i = 0; i < id; i++) {
            float acc = 0.0f;
            for (int j = 0; j < cr; j++)
                acc += st->idx_raw[(size_t)(b * cr + j) * id + i];
            pk[i] = acc / (float)cr;
        }
        head_norm(pk, id, (const float *)l->idx_k_norm.data, hp->rms_eps);
        rope_neox(pk, hp->rope_dim, hp->rope_theta, b * cr);
        if (st->idx_f16)
            for (int i = 0; i < id; i++)
                pk[i] = pn_oracle_round_fp16(pk[i]);
    }
    const int n_blocks = (p + 1) / cr, budget = hp->idx_top_k / cr;
    int n_sel = 0;
    if (n_blocks <= budget) {
        for (int t = 0; t <= p; t++)
            sel[n_sel++] = t;
        return n_sel;
    }
    pn_qmv(&wq, x, qi);
    for (int h = 0; h < hp->idx_n_head; h++) {
        head_norm(qi + (size_t)h * id, id, (const float *)l->idx_q_norm.data, hp->rms_eps);
        rope_neox(qi + (size_t)h * id, hp->rope_dim, hp->rope_theta, p);
    }
    for (int b = 0; b < n_blocks; b++) {
        float s = 0.0f;
        for (int h = 0; h < hp->idx_n_head; h++) {
            float dot = 0.0f;
            for (int i = 0; i < id; i++)
                dot += qi[(size_t)h * id + i] * st->idx_pool[(size_t)b * id + i];
            s += dot > 0.0f ? dot : 0.0f;
        }
        score[b] = s / sqrtf((float)id);
    }
    /* keep the budget highest; a block is in when fewer than budget blocks beat it */
    for (int b = 0; b < n_blocks; b++) {
        int above = 0;
        for (int c = 0; c < n_blocks && above < budget; c++)
            above += score[c] > score[b] || (score[c] == score[b] && c < b);
        if (above < budget)
            for (int j = 0; j < cr; j++)
                sel[n_sel++] = b * cr + j;
    }
    if (pn_qwen4exp_replay_any_on())
        qsa_dump_and_replay(st->il, p, n_blocks, cr, budget, score, sel);
    for (int t = n_blocks * cr; t <= p; t++)
        sel[n_sel++] = t;
    return n_sel;
}

/* GQA over the selected tokens; out [n_head * head_dim]. */
/* Row of token s of KV head g for the query at p: K (kv 0) or V (1); Q4 / Q8W read the fp16
 * shadow's values for the sink and the recent window, else the body's. */
static const float *kv_row(const pn_qwen4exp_hparams *hp, const pn_qwen4exp_qsa_state *st, int kv,
                           int s, int g, int p) {
    const int nkv = hp->n_head_kv, d = kv ? hp->head_dim_v : hp->head_dim_k;
    const int body = pn_qwen4exp_kv_shadowed(st->kv_type) && !pn_kvq4_is_fp16(s, p, st->kv_sink, st->kv_win);
    const float *base = kv ? (body ? st->vq : st->v) : (body ? st->kq : st->k);
    return base + ((size_t)s * nkv + g) * d;
}

static void qsa_attend(const pn_qwen4exp_hparams *hp, const pn_qwen4exp_qsa_state *st,
                       const float *q, const int *sel, int n_sel, float *w, float *out) {
    const int hd = hp->head_dim_k, hv = hp->head_dim_v, nkv = hp->n_head_kv;
    const int group = hp->n_head / nkv;
    const float scale = 1.0f / sqrtf((float)hd);
    for (int h = 0; h < hp->n_head; h++) {
        const int g = h / group;
        float mx = -FLT_MAX;
        for (int j = 0; j < n_sel; j++) {
            const float *k = kv_row(hp, st, 0, sel[j], g, st->n);
            float dot = 0.0f;
            for (int i = 0; i < hd; i++)
                dot += q[(size_t)h * hd + i] * k[i];
            w[j] = dot * scale;
            mx = fmaxf(mx, w[j]);
        }
        float sum = 0.0f;
        for (int j = 0; j < n_sel; j++) {
            w[j] = expf(w[j] - mx);
            sum += w[j];
        }
        float *o = out + (size_t)h * hv;
        memset(o, 0, (size_t)hv * sizeof(float));
        for (int j = 0; j < n_sel; j++) {
            const float *v = kv_row(hp, st, 1, sel[j], g, st->n);
            for (int i = 0; i < hv; i++)
                o[i] += (w[j] / sum) * v[i];
        }
    }
}

/* q (part 0), k (1) or v (2): the split tensor, or its rows of the merged attn_qkv. */
static pn_qweight qkv_part(const pn_qwen4exp_hparams *hp, const pn_qwen4exp_layer *l, int part) {
    const pn_qwen4exp_tensor *split[3] = { &l->attn_q, &l->attn_k, &l->attn_v };
    if (split[part]->data)
        return pn_qwen4exp_qweight(split[part]);
    const int q = 2 * hp->head_dim_k * hp->n_head, k = hp->head_dim_k * hp->n_head_kv;
    const int r0[3] = { 0, q, q + k }, n[3] = { q, k, k };
    pn_qweight w = pn_qwen4exp_qweight(&l->attn_qkv);
    w.data = (const uint8_t *)w.data + (size_t)r0[part] * w.row_stride;
    w.rows = n[part];
    return w;
}

int pn_qwen4exp_qsa_step(const pn_qwen4exp_model *m, pn_qwen4exp_qsa_state *st, const float *x,
                         float *pregate, int *n_sel_out, float *out, float *scratch) {
    const pn_qwen4exp_hparams *hp = &m->hp;
    const pn_qwen4exp_layer *l = pn_qwen4exp_block(m, st->il);
    if (st->n >= st->cap)
        return -1;
    const int hd = hp->head_dim_k, nh = hp->n_head, nkv = hp->n_head_kv, p = st->n;
    const size_t nq = (size_t)nh * hd;
    float *qfull = scratch, *q = qfull + 2 * nq, *att = q + nq, *kcur = att + nq;
    float *qi = kcur + (size_t)nkv * hd, *score = qi + (size_t)hp->idx_n_head * hp->idx_head_dim;
    float *w = score + st->cap;
    int *sel = malloc((size_t)st->cap * sizeof(int));
    if (!sel)
        return -1;
    const pn_qweight wq = qkv_part(hp, l, 0), wk = qkv_part(hp, l, 1), wv = qkv_part(hp, l, 2);
    const pn_qweight wo = pn_qwen4exp_qweight(&l->attn_output);
    pn_qmv(&wq, x, qfull);   /* per head [q | gate] */
    for (int h = 0; h < nh; h++) {
        memcpy(q + (size_t)h * hd, qfull + (size_t)h * 2 * hd, (size_t)hd * sizeof(float));
        head_norm(q + (size_t)h * hd, hd, (const float *)l->attn_q_norm.data, hp->rms_eps);
        rope_neox(q + (size_t)h * hd, hp->rope_dim, hp->rope_theta, p);
    }
    pn_qmv(&wk, x, kcur);
    pn_qmv(&wv, x, st->v + (size_t)p * nkv * hp->head_dim_v);
    for (int g = 0; g < nkv; g++) {
        head_norm(kcur + (size_t)g * hd, hd, (const float *)l->attn_k_norm.data, hp->rms_eps);
        rope_neox(kcur + (size_t)g * hd, hp->rope_dim, hp->rope_theta, p);
        float *vrow = st->v + ((size_t)p * nkv + g) * hp->head_dim_v;
        if (pn_qwen4exp_kv_shadowed(st->kv_type)) {   /* the body, and the fp16 shadow's values */
            if (pn_qwen4exp_qsa_body_alloc(st, hp) != 0) {
                free(sel);
                return -1;
            }
            float *kq = st->kq + ((size_t)p * nkv + g) * hd;
            float *vq = st->vq + ((size_t)p * nkv + g) * hp->head_dim_v;
            memcpy(kq, kcur + (size_t)g * hd, (size_t)hd * sizeof(float));
            memcpy(vq, vrow, (size_t)hp->head_dim_v * sizeof(float));
            pn_qwen4exp_kv_round_row(st->kv_type, kq, hd);
            pn_qwen4exp_kv_round_row(st->kv_type, vq, hp->head_dim_v);
            pn_qwen4exp_kv_round_row(PN_QWEN4EXP_KV_F16, kcur + (size_t)g * hd, hd);
            pn_qwen4exp_kv_round_row(PN_QWEN4EXP_KV_F16, vrow, hp->head_dim_v);
            continue;
        }
        /* the cache's format: each head's row rounds as it is stored */
        pn_qwen4exp_kv_round_row(st->kv_type, kcur + (size_t)g * hd, hd);
        pn_qwen4exp_kv_round_row(st->kv_type, vrow, hp->head_dim_v);
    }
    memcpy(st->k + (size_t)p * nkv * hd, kcur, (size_t)nkv * hd * sizeof(float));
    const int n_sel = qsa_select(m, st, x, qi, score, sel);
    qsa_attend(hp, st, q, sel, n_sel, w, att);
    free(sel);
    if (pregate)
        memcpy(pregate, att, nq * sizeof(float));
    for (int h = 0; h < nh; h++)
        for (int i = 0; i < hd; i++) {
            const float gt = qfull[(size_t)h * 2 * hd + hd + i];
            att[(size_t)h * hd + i] *= pn_qwen4exp_sigmoidf(gt);
        }
    pn_qmv(&wo, att, out);
    if (n_sel_out)
        *n_sel_out = n_sel;
    st->n++;
    return 0;
}
