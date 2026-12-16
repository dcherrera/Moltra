/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_oracle.c
 * @brief  Qwen4 oracle forward: state, the per-token layer loop, head mixer, lm_head.
 *
 * Mirrors llama.cpp 74e7f44 src/models/qwen4exp.cpp graph(): embed -> hc_init -> per layer
 * [PLE] hc_mix -> GDN | QSA -> hc_combine -> hc_mix -> MoE -> hc_combine -> head mixer
 * (unfused, il = -1) -> lm_head.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "qwen4exp_oracle_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void qo_tap(const pn_qwen4exp_oracle *o, const char *name, int il, const float *x, size_t n) {
    if (o->tap)
        o->tap(o->tap_user, name, il, x, n);
}

int qo_matvec(pn_qwen4exp_oracle *o, const pn_qwen4exp_tensor *t, uint64_t r0, uint64_t n_rows,
              const float *x, float *y) {
    if (!t || !t->data) {
        fprintf(stderr, "qwen4exp oracle: matvec on a missing tensor\n");
        return -1;
    }
    pn_qweight w = pn_qwen4exp_qweight(t);
    if (n_rows) {
        w.data = (const uint8_t *)w.data + r0 * w.row_stride;
        w.rows = (int)n_rows;
    }
    return pn_oracle_matvec_pool(o->pool, &w, x, y, o->qscratch);
}

static size_t max_sz(size_t a, size_t b) { return a > b ? a : b; }

/* The widest vector any block holds in one scratch buffer. */
static size_t qo_buf_floats(const pn_qwen4exp_hparams *hp, int cap) {
    const size_t hcd = (size_t)hp->hc_count * (size_t)hp->n_embd;
    const size_t gdn = (size_t)hp->ssm_n_group * hp->ssm_state * 2 + 2 * (size_t)hp->ssm_inner;
    const size_t qsa = (size_t)hp->n_head * hp->head_dim_k * 2;
    size_t n = max_sz(hcd, gdn);
    n = max_sz(n, qsa);
    n = max_sz(n, (size_t)hp->idx_n_head * hp->idx_head_dim);
    n = max_sz(n, (size_t)2 * hp->expert_ff + (size_t)hp->n_expert);
    /* the routed MoE keeps every selected expert's gate / up / swiglu rows and weighted outputs */
    n = max_sz(n, (size_t)hp->n_expert_used * (size_t)hp->n_embd);
    n = max_sz(n, (size_t)hp->n_expert_used * (size_t)hp->expert_ff);
    n = max_sz(n, (size_t)cap + 64);
    return n + 64;
}

int qo_qsa_alloc(qo_qsa_state *q, const pn_qwen4exp_hparams *hp, int cap_tokens) {
    const size_t kv = (size_t)hp->n_head_kv * hp->head_dim_k, cap = (size_t)cap_tokens;
    q->k = calloc(cap * kv, sizeof(uint16_t));
    q->v = calloc(cap * kv, sizeof(uint16_t));
    q->raw = calloc(cap * (size_t)hp->idx_head_dim, sizeof(uint16_t));
    q->pool = calloc((cap / (size_t)hp->compress_ratio + 1) * (size_t)hp->idx_head_dim,
                     sizeof(uint16_t));
    return q->k && q->v && q->raw && q->pool ? 0 : -1;
}

void qo_qsa_release(qo_qsa_state *q) {
    free(q->k);
    free(q->v);
    free(q->raw);
    free(q->pool);
    memset(q, 0, sizeof(*q));
}

static int alloc_layers(pn_qwen4exp_oracle *o) {
    const pn_qwen4exp_hparams *hp = &o->m->hp;
    const size_t ch = (size_t)hp->ssm_n_group * hp->ssm_state * 2 + (size_t)hp->ssm_inner;
    for (int il = 0; il < hp->n_layer; il++) {
        if (hp->is_recurrent[il]) {
            o->gdn[il].conv = calloc(ch * (size_t)(hp->ssm_conv - 1), sizeof(float));
            o->gdn[il].S = calloc((size_t)hp->ssm_dt_rank * hp->ssm_state * hp->ssm_state,
                                  sizeof(float));
            if (!o->gdn[il].conv || !o->gdn[il].S)
                return -1;
        } else if (qo_qsa_alloc(&o->qsa[il], hp, o->cap) != 0) {
            return -1;
        }
    }
    return 0;
}

/* ggml never flushes subnormals; a process that does (FTZ / DAZ) cannot reproduce it. */
static int subnormals_preserved(void) {
    volatile float tiny = 0x1p-126f, half = 0.5f;
    return tiny * half != 0.0f;
}

/* What every oracle state holds: residual, scratch buffers, matvec scratch. */
static pn_qwen4exp_oracle *oracle_create(const pn_qwen4exp_model *m, int cap) {
    if (!subnormals_preserved()) {
        fprintf(stderr, "qwen4exp oracle: this process flushes subnormals (FTZ/DAZ); refusing\n");
        return NULL;
    }
    const pn_qwen4exp_hparams *hp = &m->hp;
    pn_qwen4exp_oracle *o = calloc(1, sizeof(*o));
    if (!o)
        return NULL;
    o->m = m;
    o->cap = cap;
    o->ref_ctx = cap;
    o->ref_threads = 1;
    o->buf_n = qo_buf_floats(hp, cap);
    o->X = calloc((size_t)hp->hc_count * (size_t)hp->n_embd, sizeof(float));
    o->qscratch = malloc(pn_oracle_matvec_scratch_bytes((int)o->buf_n));
    int ok = o->X && o->qscratch;
    for (int i = 0; ok && i < QO_NBUF; i++)
        ok = (o->buf[i] = calloc(o->buf_n, sizeof(float))) != NULL;
    if (!ok) {
        fprintf(stderr, "qwen4exp oracle: out of memory\n");
        pn_qwen4exp_oracle_free(o);
        return NULL;
    }
    return o;
}

pn_qwen4exp_oracle *pn_qwen4exp_oracle_new_mtp(const pn_qwen4exp_model *m, int cap) {
    if (!m->has_mtp) {
        fprintf(stderr, "qwen4exp oracle: the model has no MTP block\n");
        return NULL;
    }
    pn_qwen4exp_oracle *o = oracle_create(m, cap);
    if (o && qo_qsa_alloc(&o->mtp_qsa, &m->hp, cap) != 0) {
        fprintf(stderr, "qwen4exp oracle: out of memory\n");
        pn_qwen4exp_oracle_free(o);
        return NULL;
    }
    return o;
}

void pn_qwen4exp_oracle_set_reference(pn_qwen4exp_oracle *o, int n_ctx, int n_threads) {
    o->ref_ctx = n_ctx;
    o->ref_threads = n_threads > 0 ? n_threads : 1;
}

pn_qwen4exp_oracle *pn_qwen4exp_oracle_new(const pn_qwen4exp_model *m, int cap) {
    pn_qwen4exp_oracle *o = oracle_create(m, cap);
    if (!o)
        return NULL;
    const pn_qwen4exp_hparams *hp = &m->hp;
    const size_t hcd = (size_t)hp->hc_count * (size_t)hp->n_embd;
    o->gdn = calloc((size_t)hp->n_layer, sizeof(*o->gdn));
    o->qsa = calloc((size_t)hp->n_layer, sizeof(*o->qsa));
    o->layer_out = calloc((size_t)hp->n_layer * hcd, sizeof(float));
    int ok = o->gdn && o->qsa && o->layer_out;
    if (ok && hp->ple_layer >= 0) {
        pn_qwen4exp_ple_ctx_init(&o->ple_ctx, hp);
        o->ple_hist = calloc((size_t)(hp->ple_conv_kernel - 1) * hp->ple_dilation * hcd,
                             sizeof(float));
        ok = o->ple_hist != NULL;
    }
    if (!ok || alloc_layers(o) != 0) {
        fprintf(stderr, "qwen4exp oracle: out of memory\n");
        pn_qwen4exp_oracle_free(o);
        return NULL;
    }
    return o;
}

void pn_qwen4exp_oracle_free(pn_qwen4exp_oracle *o) {
    if (!o)
        return;
    for (int il = 0; o->gdn && o->qsa && il < o->m->hp.n_layer; il++) {
        free(o->gdn[il].conv);
        free(o->gdn[il].S);
        qo_qsa_release(&o->qsa[il]);
    }
    qo_qsa_release(&o->mtp_qsa);
    for (int i = 0; i < QO_NBUF; i++)
        free(o->buf[i]);
    free(o->gdn);
    free(o->qsa);
    free(o->ple_hist);
    free(o->X);
    free(o->layer_out);
    free(o->qscratch);
    pn_oracle_pool_free(o->pool);
    free(o);
}

int pn_qwen4exp_oracle_set_threads(pn_qwen4exp_oracle *o, int n_threads) {
    pn_oracle_pool_free(o->pool);
    o->pool = pn_oracle_pool_new(n_threads);
    return n_threads <= 1 || o->pool ? 0 : -1;
}

void pn_qwen4exp_oracle_set_tap(pn_qwen4exp_oracle *o, pn_qwen4exp_tap_fn fn, void *user) {
    o->tap = fn;
    o->tap_user = user;
}

pn_qwen4exp_hc_weights qo_hc_of(const pn_qwen4exp_layer *l, int ffn) {
    const pn_qwen4exp_tensor *dj = ffn ? &l->hc_ffn_down_inject : &l->hc_attn_down_inject;
    const pn_qwen4exp_tensor *d = ffn ? &l->hc_ffn_down : &l->hc_attn_down;
    const pn_qwen4exp_tensor *j = ffn ? &l->hc_ffn_inject : &l->hc_attn_inject;
    pn_qwen4exp_hc_weights w = { ffn ? &l->hc_ffn_norm : &l->hc_attn_norm,
                                 ffn ? &l->hc_ffn_up : &l->hc_attn_up,
                                 dj->data ? dj : NULL, d->data ? d : NULL, j->data ? j : NULL };
    return w;
}

static int layer_step(pn_qwen4exp_oracle *o, int il, uint32_t token) {
    const pn_qwen4exp_hparams *hp = &o->m->hp;
    const pn_qwen4exp_layer *l = &o->m->layers[il];
    float *m = o->buf[0], *y = o->buf[1], *inject = o->buf[2];
    const pn_qwen4exp_hc_weights wa = qo_hc_of(l, 0), wf = qo_hc_of(l, 1);
    if (il == hp->ple_layer && qo_ple(o, il, token, o->X) != 0)
        return -1;
    if (qo_hc_mix(o, &wa, il, o->X, m, inject) != 0)
        return -1;
    const int rc = hp->is_recurrent[il] ? qo_gdn(o, il, m, y)
                                        : qo_qsa(o, l, il, &o->qsa[il], o->n, m, y);
    if (rc != 0)
        return -1;
    qo_hc_combine(o, il, o->X, y, inject);
    if (qo_hc_mix(o, &wf, il, o->X, m, inject) != 0 || qo_moe(o, l, il, m, y) != 0)
        return -1;
    qo_tap(o, "ffn_out", il, y, (size_t)hp->n_embd);
    qo_hc_combine(o, il, o->X, y, inject);
    qo_tap(o, "l_last", il, o->X, (size_t)hp->hc_count * hp->n_embd);
    return 0;
}

/* Rows of a token embedding table: exact dequantization (Q8_0 d * q, bf16 / f16 widening). */
int qo_embed_row(const pn_qwen4exp_tensor *t, uint32_t row, int n, float *out) {
    const pn_qweight w = pn_qwen4exp_qweight(t);
    const uint8_t *r = (const uint8_t *)w.data + (size_t)row * w.row_stride;
    for (int i = 0; i < n; i++) {
        switch (t->type) {
        case GGUF_QUANT_Q8_0: {
            uint16_t d;
            memcpy(&d, r + (size_t)(i / 32) * 34, 2);
            const int8_t qv = (int8_t)r[(size_t)(i / 32) * 34 + 2 + i % 32];
            out[i] = (float)qv * pn_oracle_fp16_to_fp32(d);
            break;
        }
        case GGUF_QUANT_BF16: out[i] = pn_oracle_bf16_to_fp32(((const uint16_t *)r)[i]); break;
        case GGUF_QUANT_F16: out[i] = pn_oracle_fp16_to_fp32(((const uint16_t *)r)[i]); break;
        case GGUF_QUANT_F32: out[i] = ((const float *)r)[i]; break;
        default:
            fprintf(stderr, "qwen4exp oracle: embedding type %d not covered\n", (int)t->type);
            return -1;
        }
    }
    return 0;
}

void pn_qwen4exp_oracle_ubatch(pn_qwen4exp_oracle *o, int n) {
    o->ub_size = o->ub_left = n;
}

int pn_qwen4exp_oracle_step(pn_qwen4exp_oracle *o, uint32_t token, float *logits, float *h) {
    const pn_qwen4exp_model *m = o->m;
    const pn_qwen4exp_hparams *hp = &m->hp;
    const size_t e = (size_t)hp->n_embd, hcd = (size_t)hp->hc_count * e;
    if (o->n >= o->cap || token >= (uint32_t)hp->n_vocab) {
        fprintf(stderr, "qwen4exp oracle: step: full or token %u out of range\n", token);
        return -1;
    }
    if (o->ub_left <= 0)
        o->ub_size = o->ub_left = 1;
    if (qo_embed_row(&m->token_embd, token, hp->n_embd, o->X) != 0)
        return -1;
    qo_tap(o, "model.input_embed", -1, o->X, e);
    for (int st = 1; st < hp->hc_count; st++)
        memcpy(o->X + (size_t)st * e, o->X, e * sizeof(float));
    for (int il = 0; il < hp->n_layer; il++) {
        if (layer_step(o, il, token) != 0) {
            fprintf(stderr, "qwen4exp oracle: step: layer %d failed\n", il);
            return -1;
        }
        memcpy(o->layer_out + (size_t)il * hcd, o->X, hcd * sizeof(float));
    }
    if (h)
        memcpy(h, o->X, hcd * sizeof(float));
    const pn_qwen4exp_hc_weights head = { &m->output_hc_norm, &m->output_hc_up, NULL,
                                          &m->output_hc_down, NULL };
    float *mix = o->buf[0];
    if (qo_hc_mix(o, &head, -1, o->X, mix, NULL) != 0)
        return -1;
    qo_tap(o, "result_norm", -1, mix, e);
    if (logits) {
        if (qo_matvec(o, &m->output, 0, 0, mix, logits) != 0)
            return -1;
        qo_tap(o, "result_output", -1, logits, (size_t)hp->n_vocab);
    }
    o->n++;
    o->ub_left--;
    return 0;
}

const float *pn_qwen4exp_oracle_layer_out(const pn_qwen4exp_oracle *o, int il) {
    if (!o || il < 0 || il >= o->m->hp.n_layer)
        return NULL;
    return o->layer_out + (size_t)il * (size_t)o->m->hp.hc_count * (size_t)o->m->hp.n_embd;
}
