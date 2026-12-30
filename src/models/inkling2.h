/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2.h
 * @brief  Inkling 2 Mini (GGUF arch `inkling2_loop`) CPU reference: hparams, weights, per-slot
 *         state and the one-token step. fp32 activations; weights through pn_qweight.
 * The model: layers in attention-residual blocks (each layer's input is a softmax mix of the
 * earlier block outputs), no RoPE (a learned relative-position bias and a per-head sink), short
 * convolutions on K, V and both residual branches, sigmoid-routed experts with a softcapped
 * SwiGLU, and a loop: layers [core_start, core_end) run `passes` times, every pass restarting
 * from the prelude output and taking a message from the previous pass through four gated
 * controllers. Each layer visit (cache slot) has its own KV and convolution state.
 * @status New 2026-12-15. Oracle: llama.cpp at 74e7f446 on the tiny model (tests/inkling2_tiny.h).
 * @issues KV is kept for every position of every slot (no sliding ring yet): fine for the tiny
 *         model and short real prompts, not for long contexts.
 * @todo   None
 */
#ifndef PN_INKLING2_H
#define PN_INKLING2_H

#include <stdint.h>
#include <stdio.h>

#include "../core/qweight.h"
#include "../formats/gguf.h"

#define PN_IK_MAX_LAYERS 64

typedef struct pn_ik_state pn_ik_state_t;
#define PN_IK_MAX_SLOTS  128
#define PN_IK_CTRL       4 /* q, k, v, ffn */

typedef struct {
    int n_embd, n_layer, n_head, n_head_kv, head_dim;
    int n_rel, rel_extent, swa;
    int n_expert, n_expert_used, expert_ff, conv;
    int vocab, vocab_padded, block;
    int core_start, core_end, passes, gate_rank, log_floor;
    int n_slot;
    float eps, qk_clip, rel_clip, log_alpha, situ_beta, situ_linear, route_scale, softcap;
    uint8_t is_swa[PN_IK_MAX_LAYERS];
} pn_ik_hparams;

typedef struct {
    pn_qweight wq, wk, wv, wo, wgate, wrel, wsink, router;
    pn_qweight wk_dyn, wv_dyn; /* global layers only (data NULL otherwise) */
    float *q_clip, *rel_clip, *rel_bias, *k_conv, *v_conv, *post_conv, *ffn_conv;
    float *attn_norm, *q_norm, *k_norm, *v_norm, *ffn_norm, *router_bias;
    float *attn_query; /* NULL for layer 0; 1 row (SWA) or 3 rows (global) */
    float *ffn_query;
    pn_qweight *gate_up, *down; /* [n_expert] */
    float *gate_up_t, *down_t;  /* [n_expert] NVFP4 second-level scales (`.scale`), applied to each
                                 * expert matmul's output; NULL when the stack has none */
    int rel_rows;              /* bias table length: swa (SWA layers) or rel_extent */
    /* loop layers */
    float *msg_query; /* [4][n_embd]: q, k, v, ffn */
    pn_qweight ctrl_down[PN_IK_CTRL], ctrl_gain[PN_IK_CTRL], ctrl_forget[PN_IK_CTRL];
} pn_ik_layer;

/**
 * A MoE backend for one visit (the card, inkling2_tt.h): route `x` (the normed FFN input, [n_embd]) over layer
 * `layer`'s router and experts and write the weighted expert sum to `y` [n_embd] and the chosen experts, rank
 * order, to `sel` [n_expert_used]. 0, or -1 (the token fails).
 */
typedef int (*pn_ik_moe_fn)(void *user, int layer, int slot, const float *x, float *y, int *sel);

/** A dense matmul backend: y = W x for the 2-D weight `w` of this model. 0 done, 1 not served here (the CPU
 *  runs it), -1 failed (the token fails). */
typedef int (*pn_ik_mv_fn)(void *user, const pn_qweight *w, const float *x, float *y);

/** A head backend: the unembedding of `x` (the normed head input, [n_embd]) and its top `n` raw logits (before
 *  the softcap) as (id, value) pairs, best first, the lowest id on a tie. 0, or -1 (the token fails). */
typedef int (*pn_ik_head_fn)(void *user, const float *x, int n, int *ids, float *vals);

#define PN_IK_HEAD_MAX_N 64

/* pn_ik_model.attn_bf16: where the CPU attention rounds to bf16 as the card's does (the attention floor). */
#define PN_IK_ATTN_BF16_KV   1u  /* the K / V cache rows */
#define PN_IK_ATTN_BF16_IN   2u  /* q, r, the sinks, 1/sqrt(d) and the scaled query */
#define PN_IK_ATTN_BF16_S    4u  /* the scores (and the running max) */
#define PN_IK_ATTN_BF16_P    8u  /* the exponentials and their row sum */
#define PN_IK_ATTN_BF16_SUM  16u /* exp(m_old - m_new), the running sum and its reciprocal */
#define PN_IK_ATTN_BF16_O    32u /* P.V, the running output and the normalised output */
#define PN_IK_ATTN_BF16_GATE 64u /* sigmoid(gate) and the gated product */
#define PN_IK_ATTN_BF16_ALL  127u
#define PN_IK_ATTN_FLASH     128u /* the flash form alone, no rounding (the reorder's control) */

/**
 * An attention backend for one visit (the card): the visit's attention and its output gate + projection.
 * In: q [n_head * head_dim] and r [n_head * n_rel] (clipped, tau applied), sink [n_head], the position's k, v
 * [n_head_kv * head_dim] (after the convs, the clip and the norm), in0 [n_embd] (the gate's input); `seq` the
 * sequence (its state), `pos` the position. Out: wo [n_embd] = W_o (sigmoid(W_gate in0) * attention). 0, or -1.
 */
/**
 * A projections backend for one visit (the card): from the visit's three mixed attention inputs in3 [3][n_embd]
 * (the q, k, v roles before the loop controllers) and, on a loop visit, its messages msgs [4][n_embd] (NULL
 * otherwise): the controllers, the attention norms and every projection of the normed inputs. Out: q [n_head *
 * head_dim], kp, vp [n_head_kv * head_dim], r [n_head * n_rel], sink [n_head], and on a global layer tk, tv
 * [conv * n_head_kv]. The gate's normed input stays there for the attention backend. 0, or -1.
 */
typedef int (*pn_ik_qkv_fn)(void *user, int layer, const float *in3, const float *msgs, float *q, float *kp,
                            float *vp, float *r, float *sink, float *tk, float *tv);

/** An FFN-input backend for a loop visit: the FFN controller of x (the mixed FFN input [n_embd]) and msg
 *  [n_embd], then the FFN norm, left on the backend as the MoE's input (the MoE backend then ignores its x). 0/-1. */
typedef int (*pn_ik_ffn_fn)(void *user, int layer, const float *x, const float *msg);

/**
 * A whole-visit attention backend (the card): from the visit's three mixed inputs in3 [3][n_embd] (before the loop
 * controllers) and its messages (NULL off the loop), everything up to the output projection: controllers, norms,
 * projections, the convs, clips and norms of q / k / v / r, the K / V cache and history, the attention, the gate.
 * Out: wo [n_embd]. `tau` the global layers' scale (applied there). 0, or -1.
 */
typedef int (*pn_ik_visit_fn)(void *user, const void *seq, int layer, int slot, int pos, const float *in3,
                              const float *msgs, float tau, float *wo);

/**
 * A whole-token backend (the card's residual stream): from the embedded token `x` [n_embd] (the embedding normed)
 * every visit of the token, the residual stream, the block and loop mixes and the head's mix and norm there; out
 * [n_embd] the head's normed input (the head then runs as pn_ik_step's own). `s` the state (its position, its slots'
 * host history when the backend keeps one there), `tau` the global layers' scale. 0, or -1.
 */
typedef int (*pn_ik_token_fn)(void *user, pn_ik_state_t *s, const float *x, float tau, float *out);

typedef int (*pn_ik_attn_fn)(void *user, const void *seq, int layer, int slot, int pos, const float *in0,
                             const float *q, const float *r, const float *sink, const float *k, const float *v,
                             float *wo);

/**
 * The shadow's card replays (inkling2_fwd_dump --shadow --replay; the forward stays the CPU's): the FFN depth mix of
 * `rows` [nr][n_embd] (oldest block first, then cur) under layer `layer`'s FFN query, normed by its FFN norm when
 * `norm`, at three pieces throughout when `mix32`; out [n_embd] the card's output (bf16 values). 0, or -1.
 */
typedef int (*pn_ik_replay_mix_fn)(void *user, int layer, const float *const *rows, int nr, int norm, int mix32,
                                   float *out);
/** The card router's top-k (rank order) of x [n_embd] (bf16 values) under layer `layer`'s router. 0, or -1. */
typedef int (*pn_ik_replay_route_fn)(void *user, int layer, const float *x, int *ids);

typedef struct {
    pn_ik_hparams hp;
    pn_gguf_file *gguf;
    pn_qweight embed, output;
    float *embed_norm, *out_norm, *out_query;
    pn_ik_layer layers[PN_IK_MAX_LAYERS];
    void **owned; /* fp32 copies of the small tensors */
    int n_owned, cap_owned;
    pn_ik_moe_fn moe_fn; /* non-NULL: every visit's router + experts run there, not on the CPU */
    void *moe_user;
    /* CPU only, the bf16-operand floor (the card's bars): round the MoE's operands where the card does: the
     * router and gate/up input, the SwiGLU output, the down input bf16(act x bf16(w T2)) (T2 folded into the
     * weight) and the down output. */
    int moe_bf16;
    pn_ik_mv_fn mv_fn; /* non-NULL: dense 2-D matmuls (attention, controllers, head) are offered there first */
    void *mv_user;
    /* CPU only, the stage-B floor: dense matmul inputs and outputs rounded to bf16 (the card's operands). */
    int dense_bf16;
    /* CPU only, the card attention's floor: a PN_IK_ATTN_BF16_* mask (the card's flash decode, 256-position
     * blocks, and its gate); 0: fp32 throughout. */
    unsigned attn_bf16;
    /* With attn_bf16 == PN_IK_ATTN_FLASH and no rounding bit: which fp32 summation order (0..7,
     * inkling2_sumorder.h). Ignored when a rounding bit is set. */
    unsigned attn_order;
    /* CPU only: nonzero, every head's attention is pn_ik_probe_attend under these PN_IK_PROBE_* flags (the card
     * model, inkling2_attnprobe.h); it wins over attn_bf16. */
    unsigned probe_attn;
    /* CPU only: nonzero, every depth mix (and the FFN and head norms after one) in the card's ikres arithmetic
     * (foundry tt/tests/ft_tt_ikres_model.h): the card stream's emulation. */
    int mix_card;
    /* head_fn with head_topn in 1..PN_IK_HEAD_MAX_N: the head's matmul and a top-N run there, and pn_ik_step's
     * logits row is -inf outside those N ids (their softcapped values on them); 0: the whole row (mv_fn / CPU). */
    pn_ik_head_fn head_fn;
    void *head_user;
    int head_topn;
    pn_ik_attn_fn attn_fn; /* non-NULL: every visit's attention, gate and output projection run there */
    void *attn_user;
    pn_ik_qkv_fn qkv_fn;   /* non-NULL (with attn_fn): the controllers, attention norms and projections there */
    void *qkv_user;
    pn_ik_ffn_fn ffn_fn;   /* non-NULL (with qkv_fn or visit_fn): a loop visit's FFN controller + norm there */
    void *ffn_user;
    pn_ik_visit_fn visit_fn; /* non-NULL: the whole attention side of every visit there (the CPU's caches unused) */
    void *visit_user;
    pn_ik_token_fn token_fn; /* non-NULL: every visit of the token there (pn_ik_step embeds and runs the head) */
    void *token_user;
    pn_ik_replay_mix_fn replay_mix;     /* non-NULL: the shadow's kind-7 variants replay the FFN mix there */
    pn_ik_replay_route_fn replay_route; /* non-NULL: and the router */
    void *replay_user;
} pn_ik_model;

/** Emit one trace record through the hook pn_ik_set_trace installed (a token backend's "ffn_route"). */
void pn_ik_trace_emit(const char *name, int slot, const float *v, int n);

/** Per cache slot: K, V for every position, the conv inputs of the last conv-1 tokens. */
typedef struct {
    float *k, *v;           /* [ctx][n_head_kv * head_dim] */
    float *hk, *hv, *ha, *hf; /* [conv-1][channels]: K and V projections, attn out, ffn out */
} pn_ik_slot;

typedef struct pn_ik_state {
    int ctx, n_pos;
    pn_ik_slot slots[PN_IK_MAX_SLOTS];
} pn_ik_state;

/**
 * Load hparams and bind every tensor of an inkling2_loop GGUF (owned). NULL on failure (stderr).
 * `PN_FTTW_ORACLE=<artifact.fttw>` attaches a release artifact (gguf_fttw_overlay.h) to a metadata
 * GGUF first, so the matmuls, experts and T tables read the card's bytes (the release oracle).
 */
pn_ik_model *pn_ik_model_load(const char *gguf_path);
void pn_ik_model_free(pn_ik_model *m);

pn_ik_state *pn_ik_state_new(const pn_ik_model *m, int ctx);
void pn_ik_state_free(pn_ik_state *s);

/** Run one token at position s->n_pos; logits [vocab] (unpadded; a top-N row under head_topn). 0, or -1 past the
 *  context or when a backend fails. */
int pn_ik_step(const pn_ik_model *m, pn_ik_state *s, int token, float *logits);

/**
 * Trace hook (tests): called with llama.cpp's callback names ("Qcur", "Kcur", "Vcur", "Rcur",
 * "kqv_out", "attn_out", "ffn_inp", "ffn_out", "l_out" with the cache slot; "result_norm" with -1)
 * and the token's values; "ffn_route" with the chosen expert ids (rank order, as floats) and, on the CPU path,
 * "ffn_route_key" with their selection keys s + bias (rank order) then the best unchosen key (k + 1 values).
 * NULL disables it. Not thread-safe.
 */
typedef void (*pn_ik_trace_fn)(const char *name, int slot, const float *v, int n, void *user);
void pn_ik_set_trace(pn_ik_trace_fn fn, void *user);

/** Profile (tests, PN_IK_PROFILE): 1 resets and starts the host-wall accounting per op family of pn_ik_step, 0
 *  stops it. pn_ik_profile_report writes one line a family (ms a token, the dense-matmul share). Not thread-safe. */
void pn_ik_set_profile(int on);
/* CPU only: the shadow probe's records to f (inkling2_forward.c, inkling2_attnprobe.h); NULL off.
 * PN_IK_SHADOW_MIXONLY=1: only ref64, base and the mix variants (kinds 4, 7) run; the rest write ids -1. */
void pn_ik_set_shadow(FILE *f);
void pn_ik_profile_report(FILE *f, double tokens);

/* ---- ops (inkling2_ops.c), exposed for the per-op tests ---- */

/** out = x / sqrt(mean(x^2) + eps) (* w when w != NULL). out may alias x. */
void pn_ik_rmsnorm(const float *x, const float *w, int n, float eps, float *out);

/** v *= scale (when scale != NULL), then v *= thr / max(|v|, thr). */
void pn_ik_clip(float *v, const float *scale, int n, float thr);

/** Attention over the depth: rows = earlier blocks (oldest first) then cur, nq queries. */
void pn_ik_mix(const float *const *blocks, int n_blocks, const float *cur, const float *queries, int nq, int n,
               float *out);

/**
 * Causal short conv with residual: window = hist (conv-1 rows, oldest first) + cur; out =
 * (cur + sum_k w[c*conv + k] x_k[c] [+ dynamic taps]) / sqrt((dyn ? 2 : 1) * conv + 1); the
 * history shifts by one. `taps` [heads][conv] (lag 0 = cur) or NULL.
 */
void pn_ik_conv(const float *cur, const float *w, float *hist, int conv, int channels, const float *taps,
                int heads, float *out);

#endif /* PN_INKLING2_H */
