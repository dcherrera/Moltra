/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_forward.c
 * @brief  Qwen4 CPU reference forward: embed -> hc streams -> layers -> head mixer -> lm_head.
 *
 * Written from the port spec §2.3-§2.7. The GDN and the MoE are the shared qwen35moe
 * blocks (sigmoid output gate for the GDN); HC, PLE and QSA are qwen4exp's own.
 *
 * Prefill (pn_qwen4exp_session_prefill) runs a chunk layer-major, the K80 prefill's order:
 * every layer takes the chunk's tokens in position order before the next layer starts. Each
 * layer's state (GDN, QSA, PLE) only sees its own inputs in order, so the result is the steps'
 * bit for bit.
 *
 * @status One-token steps and layer-major prefill.
 * @issues None
 * @todo   None
 */
#include "qwen4exp_forward.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf_dequant.h"
#include "qwen35moe_kv_q4.h"
#include "qwen4exp_gdn.h"
#include "qwen4exp_moe.h"

struct pn_qwen4exp_session {
    const pn_qwen4exp_model *m;
    pn_qwen35moe_config moe_cfg;
    pn_qwen35moe_moe *moe;          /* [n_layer] views */
    pn_qweight *experts;            /* [n_layer][3][n_expert] slices behind moe */
    pn_qwen4exp_gdn *gdn;           /* [n_layer], bound for GDN layers */
    pn_qwen4exp_qsa_state *qsa;     /* [n_layer], allocated for QSA layers */
    pn_qwen4exp_ple_ctx ple_ctx;
    pn_qwen4exp_ple_state ple;
    pn_qwen4exp_oracle *oracle;     /* GGML_CPU numerics: the whole forward runs there */
    pn_arena *arena;
    float *X, *m_in, *y, *inject, *E, *scratch, *layer_out;
    float *Xs;                      /* prefill: [xs_rows][hc * n_embd] */
    size_t scratch_n, xs_rows;
    int n, cap;
};

static int alloc_buffers(pn_qwen4exp_session *s) {
    const pn_qwen4exp_hparams *hp = &s->m->hp;
    const size_t e = (size_t)hp->n_embd, hcd = (size_t)hp->hc_count * e;
    size_t sn = pn_qwen4exp_hc_scratch_floats(hp);
    if (pn_qwen4exp_ple_scratch_floats(hp) > sn)
        sn = pn_qwen4exp_ple_scratch_floats(hp);
    if (pn_qwen4exp_qsa_scratch_floats(hp, s->cap) > sn)
        sn = pn_qwen4exp_qsa_scratch_floats(hp, s->cap);
    s->scratch_n = sn;
    s->X = calloc(hcd, sizeof(float));
    s->m_in = calloc(e, sizeof(float));
    s->y = calloc(e, sizeof(float));
    s->inject = calloc((size_t)hp->hc_count, sizeof(float));
    s->E = calloc(e, sizeof(float));
    s->scratch = calloc(sn, sizeof(float));
    s->layer_out = calloc((size_t)hp->n_layer * hcd, sizeof(float));
    s->arena = pn_arena_new((size_t)8 << 20);
    return s->X && s->m_in && s->y && s->inject && s->E && s->scratch && s->layer_out && s->arena
               ? 0 : -1;
}

pn_qwen4exp_session *pn_qwen4exp_session_new(const pn_qwen4exp_model *m, int cap) {
    const pn_qwen4exp_hparams *hp = &m->hp;
    pn_qwen4exp_session *s = calloc(1, sizeof(*s));
    if (!s)
        return NULL;
    s->m = m;
    s->cap = cap;
    pn_qwen4exp_moe_config(hp, &s->moe_cfg);
    s->moe = calloc((size_t)hp->n_layer, sizeof(*s->moe));
    s->experts = calloc((size_t)hp->n_layer * 3 * (size_t)hp->n_expert, sizeof(*s->experts));
    s->gdn = calloc((size_t)hp->n_layer, sizeof(*s->gdn));
    s->qsa = calloc((size_t)hp->n_layer, sizeof(*s->qsa));
    if (!s->moe || !s->experts || !s->gdn || !s->qsa || alloc_buffers(s) != 0)
        goto fail;
    for (int il = 0; il < hp->n_layer; il++) {
        pn_qwen4exp_moe_bind(hp, &m->layers[il], s->experts + (size_t)il * 3 * hp->n_expert,
                             &s->moe[il]);
        if (hp->is_recurrent[il] ? pn_qwen4exp_gdn_bind(m, il, &s->gdn[il])
                                 : pn_qwen4exp_qsa_init(&s->qsa[il], hp, il, cap))
            goto fail;
    }
    if (hp->ple_layer >= 0) {
        pn_qwen4exp_ple_ctx_init(&s->ple_ctx, hp);
        if (pn_qwen4exp_ple_state_init(&s->ple, hp) != 0)
            goto fail;
    }
    return s;

fail:
    fprintf(stderr, "qwen4exp: session_new failed\n");
    pn_qwen4exp_session_free(s);
    return NULL;
}

pn_qwen4exp_session *pn_qwen4exp_session_new_ex(const pn_qwen4exp_model *m, int cap,
                                                pn_qwen4exp_numerics numerics) {
    if (numerics == PN_QWEN4EXP_NUMERICS_FP32)
        return pn_qwen4exp_session_new(m, cap);
    pn_qwen4exp_session *s = calloc(1, sizeof(*s));
    if (!s)
        return NULL;
    s->m = m;
    s->cap = cap;
    s->oracle = pn_qwen4exp_oracle_new(m, cap);
    if (!s->oracle) {
        free(s);
        return NULL;
    }
    return s;
}

int pn_qwen4exp_session_set_idx_f16(pn_qwen4exp_session *s, int on) {
    if (!s || s->oracle || s->n > 0)
        return -1;
    for (int il = 0; il < s->m->hp.n_layer; il++)
        s->qsa[il].idx_f16 = on ? 1 : 0;
    return 0;
}

int pn_qwen4exp_session_set_kv_type(pn_qwen4exp_session *s, int kv_type) {
    if (!s || s->oracle || s->n > 0 || pn_qwen4exp_kv_row_bytes(kv_type, s->m->hp.head_dim_k) == 0 ||
        pn_qwen4exp_kv_row_bytes(kv_type, s->m->hp.head_dim_v) == 0)
        return -1;
    for (int il = 0; il < s->m->hp.n_layer; il++) {
        s->qsa[il].kv_type = kv_type;
        s->qsa[il].kv_sink = pn_qwen4exp_kv_shadowed(kv_type) ? pn_kvq4_sink() : 0;
        s->qsa[il].kv_win = pn_qwen4exp_kv_shadowed(kv_type) ? pn_kvq4_win() : 0;
    }
    return 0;
}

void pn_qwen4exp_session_free(pn_qwen4exp_session *s) {
    if (!s)
        return;
    for (int il = 0; s->gdn && s->qsa && il < s->m->hp.n_layer; il++) {
        pn_qwen4exp_gdn_free(&s->gdn[il]);
        pn_qwen4exp_qsa_free(&s->qsa[il]);
    }
    pn_qwen4exp_ple_state_free(&s->ple);
    pn_qwen4exp_oracle_free(s->oracle);
    pn_arena_free(s->arena);
    free(s->moe);
    free(s->experts);
    free(s->gdn);
    free(s->qsa);
    free(s->X);
    free(s->Xs);
    free(s->m_in);
    free(s->y);
    free(s->inject);
    free(s->E);
    free(s->scratch);
    free(s->layer_out);
    free(s);
}

static pn_qwen4exp_hc_weights hc_weights(const pn_qwen4exp_layer *l, int ffn) {
    const pn_qwen4exp_tensor *dj = ffn ? &l->hc_ffn_down_inject : &l->hc_attn_down_inject;
    const pn_qwen4exp_tensor *d = ffn ? &l->hc_ffn_down : &l->hc_attn_down;
    const pn_qwen4exp_tensor *j = ffn ? &l->hc_ffn_inject : &l->hc_attn_inject;
    pn_qwen4exp_hc_weights w = { ffn ? &l->hc_ffn_norm : &l->hc_attn_norm,
                                 ffn ? &l->hc_ffn_up : &l->hc_attn_up,
                                 dj->data ? dj : NULL, d->data ? d : NULL, j->data ? j : NULL };
    return w;
}

/* The engram vector of token at this step (rows, gather) then the PLE layer on X. */
static int ple_step(pn_qwen4exp_session *s, uint32_t token, float *X) {
    const pn_qwen4exp_hparams *hp = &s->m->hp;
    uint64_t rows[PN_QWEN4EXP_MAX_PLE_HEADS];
    pn_qwen4exp_ple_rows(hp, &s->ple_ctx, token, rows);
    pn_qwen4exp_ple_ctx_push(&s->ple_ctx, hp, token);
    const uint64_t all = (hp->ple_n_heads >= 64) ? ~0ull : (1ull << hp->ple_n_heads) - 1;
    if (pn_qwen4exp_engram_gather(hp, &s->m->engram, rows, 0, s->m->engram.ne[1], s->E) != all)
        return -1;
    return pn_qwen4exp_ple_apply(s->m, &s->ple, s->E, X, NULL, NULL, NULL, s->scratch);
}

/* QWEN4EXP_TRACE_FINITE=1: name the first stage of a layer whose output has a NaN / Inf (a bit
 * test: a float compare is folded away by -ffast-math). Off by default; costs one pass per stage. */
static int trace_finite(const char *stage, int il, const float *x, size_t n) {
    static int on = -1;
    if (on < 0)
        on = getenv("QWEN4EXP_TRACE_FINITE") != NULL;
    if (!on)
        return 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t b;
        memcpy(&b, &x[i], sizeof(b));
        if ((b & 0x7f800000u) == 0x7f800000u) {
            fprintf(stderr, "qwen4exp trace: layer %d %s: non-finite at elem %zu\n", il, stage, i);
            return 1;
        }
    }
    return 0;
}

/* G3 replay: dump the router logits and the top k (the MoE block's own
 * rule: highest first, ties to the lower index) and, with a router replay file, force that run's
 * experts for this layer's MoE. */
static int router_diag(pn_qwen4exp_session *s, int il) {
    if (!pn_qwen4exp_replay_any_on())
        return 0;
    const int ne = s->m->hp.n_expert, k = s->m->hp.n_expert_used;
    float *lg = malloc((size_t)ne * sizeof(float));
    int top[64];
    if (!lg || k > 64) {
        free(lg);
        return -1;
    }
    pn_qmv(&s->moe[il].ffn_gate_inp, s->m_in, lg);
    for (int j = 0; j < k; j++) {
        int best = -1;
        for (int e = 0; e < ne; e++) {
            int used = 0;
            for (int i = 0; i < j; i++)
                used |= top[i] == e;
            if (!used && (best < 0 || lg[e] > lg[best]))
                best = e;
        }
        top[j] = best;
    }
    pn_qwen4exp_router_dump(il, s->n, ne, lg, top, k);
    free(lg);
    s->moe_cfg.forced_top = pn_qwen4exp_router_replay(il, s->n, ne, k);
    return 0;
}

/* Trunk layer il on one token's residual X. */
static int layer_step(pn_qwen4exp_session *s, int il, float *X) {
    const pn_qwen4exp_layer *l = &s->m->layers[il];
    pn_qwen4exp_hc_weights wa = hc_weights(l, 0), wf = hc_weights(l, 1);
    pn_arena_reset(s->arena);
    const size_t hcd = (size_t)s->m->hp.hc_count * (size_t)s->m->hp.n_embd;
    const size_t ne = (size_t)s->m->hp.n_embd;
    trace_finite("input residual", il, X, hcd);
    if (pn_qwen4exp_hc_mix(&s->m->hp, &wa, X, s->m_in, s->inject, s->scratch) != 0)
        return -1;
    trace_finite("attn hc_mix", il, s->m_in, ne);
    const int rc = s->m->hp.is_recurrent[il]
        ? pn_qwen4exp_gdn_step(&s->gdn[il], s->m_in, s->arena, s->y)
        : pn_qwen4exp_qsa_step(s->m, &s->qsa[il], s->m_in, NULL, NULL, s->y, s->scratch);
    if (rc != 0)
        return -1;
    trace_finite(s->m->hp.is_recurrent[il] ? "gdn out" : "qsa out", il, s->y, ne);
    pn_qwen4exp_hc_combine(&s->m->hp, X, s->y, s->inject);
    trace_finite("attn combine", il, X, hcd);
    pn_arena_reset(s->arena);
    if (pn_qwen4exp_hc_mix(&s->m->hp, &wf, X, s->m_in, s->inject, s->scratch) != 0)
        return -1;
    trace_finite("ffn hc_mix", il, s->m_in, ne);
    if (router_diag(s, il) != 0)
        return -1;
    const int moe_rc = pn_qwen35moe_moe_block(&s->moe[il], &s->moe_cfg, s->m_in, s->arena, s->y, NULL);
    s->moe_cfg.forced_top = NULL;
    if (moe_rc != 0)
        return -1;
    trace_finite("moe out", il, s->y, ne);
    pn_qwen4exp_hc_combine(&s->m->hp, X, s->y, s->inject);
    return 0;
}

/* X streams <- token_embd[token]. */
static int embed(pn_qwen4exp_session *s, uint32_t token, float *X) {
    const pn_qwen4exp_model *m = s->m;
    const size_t e = (size_t)m->hp.n_embd;
    const size_t rb = pn_gguf_type_size(m->token_embd.type, e);
    if (pn_dequantize((const uint8_t *)m->token_embd.data + (size_t)token * rb, X, e,
                      m->token_embd.type) != 0)
        return -1;
    for (int st = 1; st < m->hp.hc_count; st++)
        memcpy(X + (size_t)st * e, X, e * sizeof(float));
    return 0;
}

/* Head mixer on X -> lm_head (logits may be NULL). */
static int head(pn_qwen4exp_session *s, const float *X, float *logits) {
    const pn_qwen4exp_model *m = s->m;
    const pn_qwen4exp_hc_weights w = { &m->output_hc_norm, &m->output_hc_up, NULL,
                                       &m->output_hc_down, NULL };
    if (pn_qwen4exp_hc_mix(&m->hp, &w, X, s->m_in, NULL, s->scratch) != 0)
        return -1;
    if (logits) {
        const pn_qweight out = pn_qwen4exp_qweight(&m->output);
        pn_qmv(&out, s->m_in, logits);
    }
    return 0;
}

int pn_qwen4exp_session_step(pn_qwen4exp_session *s, uint32_t token, float *logits, float *h) {
    if (s->oracle) {
        const int rc = pn_qwen4exp_oracle_step(s->oracle, token, logits, h);
        s->n += rc == 0;
        return rc;
    }
    const pn_qwen4exp_model *m = s->m;
    const pn_qwen4exp_hparams *hp = &m->hp;
    const size_t e = (size_t)hp->n_embd, hcd = (size_t)hp->hc_count * e;
    if (s->n >= s->cap || token >= (uint32_t)hp->n_vocab) {
        fprintf(stderr, "qwen4exp: step: session full or token %u out of range\n", token);
        return -1;
    }
    if (embed(s, token, s->X) != 0)
        return -1;
    for (int il = 0; il < hp->n_layer; il++) {
        if (il == hp->ple_layer && ple_step(s, token, s->X) != 0)
            return -1;
        if (il == hp->ple_layer)
            trace_finite("after ple", il, s->X, hcd);
        if (layer_step(s, il, s->X) != 0) {
            fprintf(stderr, "qwen4exp: step: layer %d failed\n", il);
            return -1;
        }
        memcpy(s->layer_out + (size_t)il * hcd, s->X, hcd * sizeof(float));
    }
    if (h)
        memcpy(h, s->X, hcd * sizeof(float));
    if (head(s, s->X, logits) != 0)
        return -1;
    s->n++;
    return 0;
}

int pn_qwen4exp_session_prefill(pn_qwen4exp_session *s, const uint32_t *tokens, int n,
                                float *logits, float *h) {
    const pn_qwen4exp_hparams *hp = &s->m->hp;
    const size_t hcd = (size_t)hp->hc_count * (size_t)hp->n_embd;
    if (n < 1 || n > s->cap - s->n) {
        fprintf(stderr, "qwen4exp: prefill: %d tokens at %d exceed cap %d\n", n, s->n, s->cap);
        return -1;
    }
    if (s->oracle || n == 1) {   /* oracle mode keeps llama.cpp's own order: steps */
        for (int t = 0; t < n; t++)
            if (pn_qwen4exp_session_step(s, tokens[t], t == n - 1 ? logits : NULL,
                                         h ? h + (size_t)t * hcd : NULL) != 0)
                return -1;
        return 0;
    }
    if ((size_t)n > s->xs_rows) {
        float *xs = realloc(s->Xs, (size_t)n * hcd * sizeof(float));
        if (!xs)
            return -1;
        s->Xs = xs;
        s->xs_rows = (size_t)n;
    }
    for (int t = 0; t < n; t++)
        if (tokens[t] >= (uint32_t)hp->n_vocab || embed(s, tokens[t], s->Xs + (size_t)t * hcd) != 0) {
            fprintf(stderr, "qwen4exp: prefill: token %u out of range\n", tokens[t]);
            return -1;
        }
    for (int il = 0; il < hp->n_layer; il++) {
        for (int t = 0; t < n; t++) {
            float *X = s->Xs + (size_t)t * hcd;
            if ((il == hp->ple_layer && ple_step(s, tokens[t], X) != 0) || layer_step(s, il, X) != 0) {
                fprintf(stderr, "qwen4exp: prefill: layer %d failed\n", il);
                return -1;
            }
        }
        memcpy(s->layer_out + (size_t)il * hcd, s->Xs + (size_t)(n - 1) * hcd, hcd * sizeof(float));
    }
    if (h)
        memcpy(h, s->Xs, (size_t)n * hcd * sizeof(float));
    memcpy(s->X, s->Xs + (size_t)(n - 1) * hcd, hcd * sizeof(float));
    if (head(s, s->X, logits) != 0)
        return -1;
    s->n += n;
    return 0;
}

const pn_qwen4exp_qsa_state *pn_qwen4exp_session_qsa(const pn_qwen4exp_session *s, int il) {
    if (!s || s->oracle || il < 0 || il >= s->m->hp.n_layer || s->m->hp.is_recurrent[il])
        return NULL;
    return &s->qsa[il];
}

const float *pn_qwen4exp_session_layer_out(const pn_qwen4exp_session *s, int il) {
    if (s && s->oracle)
        return pn_qwen4exp_oracle_layer_out(s->oracle, il);
    if (!s || il < 0 || il >= s->m->hp.n_layer)
        return NULL;
    return s->layer_out + (size_t)il * (size_t)s->m->hp.hc_count * (size_t)s->m->hp.n_embd;
}

int pn_qwen4exp_session_moe_probe(const pn_qwen4exp_model *m, int il, const float *x, int n,
                                  float *out) {
    pn_qwen4exp_session *s = pn_qwen4exp_session_new(m, 1);
    if (!s)
        return -1;
    const size_t e = (size_t)m->hp.n_embd;
    int rc = 0;
    for (int p = 0; p < n && rc == 0; p++) {
        pn_arena_reset(s->arena);
        rc = pn_qwen35moe_moe_block(&s->moe[il], &s->moe_cfg, x + (size_t)p * e, s->arena,
                                    out + (size_t)p * e, NULL);
    }
    pn_qwen4exp_session_free(s);
    return rc;
}

pn_qwen4exp_oracle *pn_qwen4exp_session_oracle(pn_qwen4exp_session *s) {
    return s ? s->oracle : NULL;
}

/* ---- snapshots (qwen4exp_snapshot.h) ---------------------------------------------------- */

/* The CPU reference's layout key: forward kind 1, the dims every segment size depends on. */
uint64_t pn_qwen4exp_session_layout(const pn_qwen4exp_session *s) {
    const pn_qwen4exp_hparams *hp = &s->m->hp;
    const int f[] = { 1, hp->n_layer, hp->n_embd, hp->hc_count, hp->n_head_kv, hp->head_dim_k,
                      hp->head_dim_v, hp->idx_head_dim, hp->compress_ratio, hp->ssm_state,
                      hp->ple_layer, hp->ple_conv_kernel, hp->ple_dilation,
                      s->qsa[0].idx_f16, s->qsa[0].kv_type, s->qsa[0].kv_sink, s->qsa[0].kv_win };
    return pn_qwen4exp_snap_layout_key(f, (int)(sizeof(f) / sizeof(f[0])));
}

/* Segments of one layer's recurrent state (GDN) or, when full, its rows [0, pos) (QSA); Q4 / Q8W
 * add the body's rows (kq / vq; k / v then hold the fp16 shadow's values). */
static int take_layer(const pn_qwen4exp_session *s, int il, int full, pn_qwen4exp_snap *snap) {
    const pn_qwen4exp_hparams *hp = &s->m->hp;
    if (hp->is_recurrent[il]) {
        const pn_qwen35moe_ssm_state *g = &s->gdn[il].state;
        return pn_qwen4exp_snap_append(snap, g->conv_state, (size_t)g->conv_minus_1 *
                                       (size_t)g->conv_dim * sizeof(float)) |
               pn_qwen4exp_snap_append(snap, g->ssm_state, (size_t)g->state_size *
                                       (size_t)g->state_size * (size_t)g->n_v_heads * sizeof(float));
    }
    if (!full)
        return 0;
    const pn_qwen4exp_qsa_state *q = &s->qsa[il];
    const size_t n = (size_t)s->n, F = sizeof(float), id = (size_t)hp->idx_head_dim;
    const size_t kb = n * (size_t)hp->n_head_kv * (size_t)hp->head_dim_k * F;
    const size_t vb = n * (size_t)hp->n_head_kv * (size_t)hp->head_dim_v * F;
    int rc = pn_qwen4exp_snap_append(snap, q->k, kb) | pn_qwen4exp_snap_append(snap, q->v, vb) |
             pn_qwen4exp_snap_append(snap, q->idx_raw, n * id * F) |
             pn_qwen4exp_snap_append(snap, q->idx_pool, (n / (size_t)hp->compress_ratio) * id * F);
    if (rc == 0 && pn_qwen4exp_kv_shadowed(q->kv_type))   /* kq / vq exist once n > 0 */
        rc = pn_qwen4exp_snap_append(snap, q->kq, kb) | pn_qwen4exp_snap_append(snap, q->vq, vb);
    return rc;
}

pn_qwen4exp_snap *pn_qwen4exp_session_snapshot(const pn_qwen4exp_session *s,
                                               pn_qwen4exp_snap_kind kind) {
    if (!s || s->oracle)
        return NULL;
    const pn_qwen4exp_hparams *hp = &s->m->hp;
    const int full = kind == PN_QWEN4EXP_SNAP_FULL;
    pn_qwen4exp_snap *snap = pn_qwen4exp_snap_new(kind, s->n, pn_qwen4exp_session_layout(s));
    int rc = snap ? 0 : -1;
    for (int il = 0; rc == 0 && il < hp->n_layer; il++)
        rc = take_layer(s, il, full, snap);
    if (rc == 0 && hp->ple_layer >= 0)
        rc = pn_qwen4exp_snap_append(snap, s->ple.hist, (size_t)s->ple.n_hist *
                                     (size_t)hp->hc_count * (size_t)hp->n_embd * sizeof(float)) |
             pn_qwen4exp_snap_append(snap, &s->ple_ctx, sizeof(s->ple_ctx));
    if (rc != 0) {
        pn_qwen4exp_snap_free(snap);
        return NULL;
    }
    return snap;
}

/* Copy the next segment (exactly n bytes) to dst. 0, or -1 when it does not match. */
static int put_seg(pn_qwen4exp_snap_reader *r, void *dst, size_t n) {
    const void *src = pn_qwen4exp_snap_next(r, n);
    if (!src)
        return -1;
    if (n)
        memcpy(dst, src, n);
    return 0;
}

/* Inverse of take_layer for a snapshot at position pos. */
static int put_layer(pn_qwen4exp_session *s, int il, int full, int pos,
                     pn_qwen4exp_snap_reader *r) {
    const pn_qwen4exp_hparams *hp = &s->m->hp;
    if (hp->is_recurrent[il]) {
        pn_qwen35moe_ssm_state *g = &s->gdn[il].state;
        return put_seg(r, g->conv_state, (size_t)g->conv_minus_1 * (size_t)g->conv_dim * sizeof(float)) |
               put_seg(r, g->ssm_state, (size_t)g->state_size * (size_t)g->state_size *
                                            (size_t)g->n_v_heads * sizeof(float));
    }
    pn_qwen4exp_qsa_state *q = &s->qsa[il];
    q->n = pos;
    if (!full)
        return 0;
    const size_t n = (size_t)pos, F = sizeof(float), id = (size_t)hp->idx_head_dim;
    const size_t kb = n * (size_t)hp->n_head_kv * (size_t)hp->head_dim_k * F;
    const size_t vb = n * (size_t)hp->n_head_kv * (size_t)hp->head_dim_v * F;
    int rc = put_seg(r, q->k, kb) | put_seg(r, q->v, vb) | put_seg(r, q->idx_raw, n * id * F) |
             put_seg(r, q->idx_pool, (n / (size_t)hp->compress_ratio) * id * F);
    if (rc == 0 && pn_qwen4exp_kv_shadowed(q->kv_type))
        rc = pn_qwen4exp_qsa_body_alloc(q, hp);
    if (rc == 0 && pn_qwen4exp_kv_shadowed(q->kv_type))
        rc = put_seg(r, q->kq, kb) | put_seg(r, q->vq, vb);
    return rc;
}

int pn_qwen4exp_session_restore(pn_qwen4exp_session *s, const pn_qwen4exp_snap *snap) {
    const int pos = pn_qwen4exp_snap_pos(snap);
    const int full = pn_qwen4exp_snap_kind_of(snap) == PN_QWEN4EXP_SNAP_FULL;
    if (!s || s->oracle || !snap ||
        pn_qwen4exp_snap_layout(snap) != pn_qwen4exp_session_layout(s) ||
        pos < 0 || pos > s->cap || (!full && pos > s->n)) {
        fprintf(stderr, "qwen4exp: restore: snapshot does not fit this sequence (pos %d, at %d)\n",
                pos, s ? s->n : -1);
        return -1;
    }
    const pn_qwen4exp_hparams *hp = &s->m->hp;
    pn_qwen4exp_snap_reader r;
    pn_qwen4exp_snap_read_begin(&r, snap);
    int rc = 0;
    for (int il = 0; rc == 0 && il < hp->n_layer; il++)
        rc = put_layer(s, il, full, pos, &r);
    if (rc == 0 && hp->ple_layer >= 0)
        rc = put_seg(&r, s->ple.hist, (size_t)s->ple.n_hist * (size_t)hp->hc_count *
                                          (size_t)hp->n_embd * sizeof(float)) |
             put_seg(&r, &s->ple_ctx, sizeof(s->ple_ctx));
    if (rc != 0 || !pn_qwen4exp_snap_read_done(&r)) {
        fprintf(stderr, "qwen4exp: restore: snapshot segments do not match; sequence reset needed\n");
        return -1;
    }
    s->n = pos;
    return 0;
}

int pn_qwen4exp_session_pos(const pn_qwen4exp_session *s) { return s ? s->n : -1; }
