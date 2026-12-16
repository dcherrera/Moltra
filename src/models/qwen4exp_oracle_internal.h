/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_oracle_internal.h
 * @brief  Qwen4 oracle forward: state layout and the per-block functions (oracle files only).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PANTHEON_QWEN4EXP_ORACLE_INTERNAL_H
#define PANTHEON_QWEN4EXP_ORACLE_INTERNAL_H

#include "../oracle/oracle_ops.h"
#include "qwen4exp_oracle.h"

/* Gated DeltaNet layer: conv window and delta-rule state, as llama.cpp's recurrent cache. */
typedef struct {
    float *conv;    /* [channels][conv_kernel - 1], oldest first (ggml conv_states layout) */
    float *S;       /* [H_v][S_v][S_v]; S[h][j][i] = state[i][j] (ggml's transposed rows) */
} qo_gdn_state;

/* Sparse-attention layer: the f16 KV cache and the f16 indexer cache (raw | pooled keys). */
typedef struct {
    uint16_t *k, *v;    /* [cap][n_head_kv * head_dim] */
    uint16_t *raw;      /* [cap][idx_head_dim] */
    uint16_t *pool;     /* [cap / compress][idx_head_dim] */
} qo_qsa_state;

#define QO_NBUF 8

struct pn_qwen4exp_oracle {
    const pn_qwen4exp_model *m;
    int cap, n;
    qo_gdn_state *gdn;      /* [n_layer] (GDN layers) */
    qo_qsa_state *qsa;      /* [n_layer] (QSA layers) */
    pn_qwen4exp_ple_ctx ple_ctx;
    float *ple_hist;        /* [(kernel - 1) * dilation][hc * n_embd], oldest first */
    float *X, *layer_out;
    float *buf[QO_NBUF];    /* scratch, qo_buf_floats() each */
    size_t buf_n;
    void *qscratch;         /* pn_oracle_matvec scratch */
    pn_oracle_pool *pool;   /* matvec row threads, or NULL */
    int ub_size, ub_left;   /* llama.cpp ubatch of the current token (FA kernel choice) */
    int ref_ctx;            /* the reference context's KV cells (its n_ctx) */
    int ref_threads;        /* the reference's decode threads (split-KV attention) */
    qo_qsa_state mtp_qsa;   /* the MTP block's caches (an MTP state only) */
    pn_qwen4exp_tap_fn tap;
    void *tap_user;
};

/** Allocate / free one sparse-attention layer's f16 caches for cap tokens. */
int qo_qsa_alloc(qo_qsa_state *q, const pn_qwen4exp_hparams *hp, int cap);
void qo_qsa_release(qo_qsa_state *q);

/** Exact dequantization of embedding row `row` (Q8_0 / bf16 / f16 / f32). */
int qo_embed_row(const pn_qwen4exp_tensor *t, uint32_t row, int n, float *out);

/** A layer's attn (ffn = 0) or ffn (ffn = 1) mixer weights. */
pn_qwen4exp_hc_weights qo_hc_of(const pn_qwen4exp_layer *l, int ffn);

/** Report a node to the tap, if any. */
void qo_tap(const pn_qwen4exp_oracle *o, const char *name, int il, const float *x, size_t n);

/** pn_oracle_matvec on a bound tensor (rows r0 .. r0 + n_rows of it; n_rows 0 = all). */
int qo_matvec(pn_qwen4exp_oracle *o, const pn_qwen4exp_tensor *t, uint64_t r0, uint64_t n_rows,
              const float *x, float *y);

/** HC mixer X -> m, inject (il tags the taps; -1 is the trunk head). */
int qo_hc_mix(pn_qwen4exp_oracle *o, const pn_qwen4exp_hc_weights *w, int il, const float *X,
              float *m, float *inject);

/** Fused hc_post: X_s += y * (2 * sigmoid(inject_s)). */
void qo_hc_combine(pn_qwen4exp_oracle *o, int il, float *X, const float *y, const float *inject);

/** The PLE layer on X for this token (rows hashed from token). */
int qo_ple(pn_qwen4exp_oracle *o, int il, uint32_t token, float *X);

/** Routed + shared MoE of layer l (index il) on m -> out [n_embd]. */
int qo_moe(pn_qwen4exp_oracle *o, const pn_qwen4exp_layer *l, int il, const float *m, float *out);

/** Gated DeltaNet layer il on m -> out [n_embd]. */
int qo_gdn(pn_qwen4exp_oracle *o, int il, const float *m, float *out);

/** Sparse-attention layer l (index il, state st) at position pos on m -> out [n_embd]. */
int qo_qsa(pn_qwen4exp_oracle *o, const pn_qwen4exp_layer *l, int il, qo_qsa_state *st, int pos,
           const float *m, float *out);

#endif /* PANTHEON_QWEN4EXP_ORACLE_INTERNAL_H */
