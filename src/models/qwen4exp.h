/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp.h
 * @brief  Qwen4 (`qwen4exp` GGUF arch): hyperparameters, tensor name map, loader.
 *
 * @status Hparams, name map and engram shard. No forward yet: the engine
 *         refuses the arch after a successful bind.
 * @issues None
 * @todo   None
 */

/*
 * The residual is hc_count hyper-connection streams of n_embd; layers are Gated DeltaNet
 * (recurrent) or sparse attention with a block indexer; every layer has a routed MoE; one
 * layer adds the n-gram "engram" embedding (PLE), whose table may live in a second GGUF
 * (the engram shard). Tensor dims below are GGUF order: ne[0] is the row length.
 *
 * Merged and split forms: a file stores either the merged tensor (e.g. attn_qkv_gate)
 * or both halves (attn_qkv + attn_gate). The loader binds whichever is present; a
 * binding that is absent has data == NULL.
 */
#ifndef PN_QWEN4EXP_H
#define PN_QWEN4EXP_H

#include <stdint.h>

#include "../core/qweight.h"
#include "../formats/gguf.h"

#include <math.h>

/**
 * Overflow-safe sigmoid and SiLU for the CPU forward. 1 / (1 + expf(-x)) overflows to inf for
 * x < -88, and under -ffast-math (reciprocal approximation in vectorised loops) 1 / inf is NaN
 * (the real model's layer-14 HC mixer, QWEN4EXP_TRACE_FINITE): exp(x) / (1 + exp(x)) never does.
 */
static inline float pn_qwen4exp_sigmoidf(float x) {
    if (x >= 0.0f)
        return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}

static inline float pn_qwen4exp_siluf(float x) { return x * pn_qwen4exp_sigmoidf(x); }

#ifdef __cplusplus
extern "C" {
#endif

#define PN_QWEN4EXP_MAX_LAYERS    96
#define PN_QWEN4EXP_MAX_PLE_HEADS 64
#define PN_QWEN4EXP_MAX_NGRAM     8

/** Every hyperparameter the forward reads, from the `qwen4exp.*` keys and tensor shapes. */
typedef struct {
    int n_layer;            /* trunk layers = block_count - nextn_predict_layers */
    int n_layer_all;        /* block_count */
    int n_nextn;            /* MTP blocks stored after the trunk (0 or 1) */
    int n_embd;
    int n_vocab;            /* token_embd rows */
    int n_ctx_train;
    int n_head;
    int n_head_kv;
    int head_dim_k;
    int head_dim_v;
    int rope_dim;
    int rope_sections[4];
    float rope_theta;
    float rms_eps;
    int n_expert;
    int n_expert_used;
    int expert_ff;
    int shared_ff;
    int ssm_conv;
    int ssm_state;          /* GDN head dim */
    int ssm_n_group;        /* GDN q/k heads */
    int ssm_dt_rank;        /* GDN v heads */
    int ssm_inner;
    uint8_t is_recurrent[PN_QWEN4EXP_MAX_LAYERS];   /* 1 = GDN, 0 = sparse attention */
    int hc_count;
    int hc_low_rank;
    int idx_n_head;
    int idx_head_dim;
    int idx_top_k;          /* budget in tokens */
    int compress_ratio;     /* tokens per pooled indexer key; one value for all QSA layers */
    int ple_layer;          /* -1 = no PLE */
    int ple_ngram;
    int ple_heads_per_ngram;
    int ple_n_heads;        /* (ple_ngram - 1) * ple_heads_per_ngram */
    int ple_head_dim;       /* embedding_length_per_layer_input */
    int ple_conv_kernel;
    int ple_dilation;       /* = ple_ngram */
    uint32_t ple_eos;
    uint32_t ple_image_token;
    uint64_t ple_multipliers[PN_QWEN4EXP_MAX_NGRAM];
    uint64_t ple_head_offsets[PN_QWEN4EXP_MAX_PLE_HEADS];
    uint64_t ple_head_vocab[PN_QWEN4EXP_MAX_PLE_HEADS];
    uint64_t ple_rows_min;  /* max(offset + vocab): rows the hash can address */
} pn_qwen4exp_hparams;

struct ingot_reader;
struct ingot_qrow_reader;

/** One bound tensor: mmapped bytes, storage type and GGUF-order dims. */
typedef struct {
    const void *data;       /* NULL = not present in the file (or coded) */
    pn_gguf_quant type;
    int n_dims;
    uint64_t ne[4];
    const struct ingot_qrow_reader *coded; /* the engram from an .ingot file: Ingot mode 3 Q8_0
                                              rows with row access (data NULL), else NULL */
} pn_qwen4exp_tensor;

/** Every tensor a trunk or MTP block can carry; unused slots stay NULL. */
typedef struct {
    pn_qwen4exp_tensor hc_attn_norm, hc_attn_up, hc_attn_down_inject, hc_attn_down,
        hc_attn_inject;
    pn_qwen4exp_tensor hc_ffn_norm, hc_ffn_up, hc_ffn_down_inject, hc_ffn_down, hc_ffn_inject;
    /* Gated DeltaNet */
    pn_qwen4exp_tensor attn_qkv_gate, attn_qkv, attn_gate;
    pn_qwen4exp_tensor ssm_conv1d, ssm_dt, ssm_a, ssm_beta_alpha, ssm_beta, ssm_alpha,
        ssm_norm, ssm_out;
    /* sparse attention + indexer (attn_qkv above doubles as the merged q|k|v) */
    pn_qwen4exp_tensor attn_q, attn_k, attn_v, attn_output, attn_q_norm, attn_k_norm;
    pn_qwen4exp_tensor idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;
    /* PLE */
    pn_qwen4exp_tensor ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv,
        ple_conv1d;
    /* MoE */
    pn_qwen4exp_tensor ffn_gate_inp, ffn_gate_up_exps, ffn_gate_exps, ffn_up_exps,
        ffn_down_exps;
    pn_qwen4exp_tensor ffn_gate_inp_shexp, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
    /* MTP block only */
    pn_qwen4exp_tensor eh_proj, enorm, hnorm, hc_head_norm, hc_head_down, hc_head_up;
} pn_qwen4exp_layer;

/** A bound model. Tensors point into the caller's GGUF and the engram shard's mapping. */
typedef struct {
    pn_qwen4exp_hparams hp;
    pn_qwen4exp_tensor token_embd, output, output_hc_norm, output_hc_down, output_hc_up;
    pn_qwen4exp_tensor engram;          /* per_layer_token_embd [ple_head_dim, rows] */
    pn_qwen4exp_layer *layers;          /* [hp.n_layer] */
    pn_qwen4exp_layer mtp;              /* valid when has_mtp */
    int has_mtp;
    pn_gguf_file *engram_file;          /* owned: the engram shard, or NULL */
    struct ingot_reader *engram_ingot;  /* owned: the engram shard as .ingot, or NULL */
    struct ingot_qrow_reader *engram_rows; /* owned: its table's row reader (engram.coded) */
    pn_gguf_file *mtp_file;             /* owned: a separate MTP GGUF, or NULL */
    pn_gguf_file *trunk_file;           /* the caller's GGUF (not owned). A coded GGUF (gguf_ingot.h):
                                           its tensors read only while acquired */
} pn_qwen4exp_model;

/** The n-gram hash's token history: hist[0] = t[p-1], hist[1] = t[p-2], ... (EOS-resolved). */
typedef struct {
    uint32_t hist[PN_QWEN4EXP_MAX_NGRAM - 1];
} pn_qwen4exp_ple_ctx;

/**
 * Start a sequence: every predecessor reads as the PLE EOS token.
 *
 * Thread-safe: no (the ctx). Reentrant: yes. Signal-safe: yes
 */
void pn_qwen4exp_ple_ctx_init(pn_qwen4exp_ple_ctx *ctx, const pn_qwen4exp_hparams *hp);

/**
 * Engram row ids of `token` at the current position: for n-gram order n
 * (2..ple_ngram) mix = t0*m0 ^ t1*m1 ^ ... ^ t[n-1]*m[n-1] in uint64, and head h of that
 * order reads row mix % vocab[h] + offset[h]. Writes hp->ple_n_heads rows. The token's own
 * EOS does not cut its own context.
 *
 * Thread-safe: yes (reads only). Reentrant: yes. Signal-safe: yes
 */
void pn_qwen4exp_ple_rows(const pn_qwen4exp_hparams *hp, const pn_qwen4exp_ple_ctx *ctx,
                          uint32_t token, uint64_t *rows);

/**
 * Advance past `token`. After an EOS every predecessor reads as EOS again (the next
 * position starts a new segment).
 *
 * Thread-safe: no (the ctx). Reentrant: yes. Signal-safe: yes
 */
void pn_qwen4exp_ple_ctx_push(pn_qwen4exp_ple_ctx *ctx, const pn_qwen4exp_hparams *hp,
                              uint32_t token);

/**
 * Split n_rows engram rows into contiguous ranges, one per shard (die), proportional to
 * each shard's capacity in rows (so a die that also holds other weights, e.g. the head
 * die, takes fewer). Shard s owns rows [row_begin[s], row_begin[s+1]).
 *
 * @param capacity   rows each shard can hold [n_shards]
 * @param row_begin  out [n_shards + 1]; row_begin[0] = 0, row_begin[n_shards] = n_rows
 * @return           0, or -1 (stderr) when n_shards < 1 or the capacities sum below n_rows
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
int pn_qwen4exp_engram_plan(uint64_t n_rows, int n_shards, const uint64_t *capacity,
                            uint64_t *row_begin);

/**
 * Split n_rows engram rows over shards that share their dies with per-sequence state: shard s
 * takes room[s] - L * cost[s] rows (at least 0), one L for all, so every die is left the same
 * number of sequences' worth of room (the most sequences every die can hold). Contiguous ranges
 * as pn_qwen4exp_engram_plan; rounding leftovers go to the shards with room, last first.
 * Every shard takes at least `least` rows (a shard of no rows has no table to upload).
 *
 * @param room       rows each shard could hold with no sequence [n_shards]
 * @param cost       one sequence's bytes on the shard's die, in rows [n_shards]
 * @param least      rows every shard takes at least (one coded block, or 1)
 * @param row_begin  out [n_shards + 1]
 * @return           0, or -1 (stderr) when n_shards < 1 or the rooms sum below n_rows, or a shard
 *                   has less room than least
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
int pn_qwen4exp_engram_fill(uint64_t n_rows, int n_shards, const uint64_t *room,
                            const uint64_t *cost, uint64_t least, uint64_t *row_begin);

/**
 * One shard's part of the engram gather: dequantize the row of every head whose row id
 * lies in [row_begin, row_end) into out[h * ple_head_dim ...]; other heads are left as
 * they are. Returns a bitmask of the heads written (bit h = head h).
 *
 * @param table  per_layer_token_embd; row r of the shard is row r of the table
 *
 * Thread-safe: yes (reads table, writes out). Reentrant: yes. Signal-safe: yes
 */
uint64_t pn_qwen4exp_engram_gather(const pn_qwen4exp_hparams *hp, const pn_qwen4exp_tensor *table,
                                   const uint64_t *rows, uint64_t row_begin, uint64_t row_end,
                                   float *out);

/**
 * Assemble the n_embd engram vector from per-shard partials: head h is copied from the
 * shard whose mask has bit h (exact: no sum, so no -0.0 + 0.0 rounding). Every head must
 * be owned by exactly one shard.
 *
 * @return  0, or -1 when a head has no owner or two
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
int pn_qwen4exp_engram_combine(const pn_qwen4exp_hparams *hp, int n_shards,
                               const float *const *partials, const uint64_t *masks, float *out);

/** PLE layer state: the last (kernel - 1) * dilation rows of the conv input (hc * n_embd each). */
typedef struct {
    float *hist;    /* [(kernel - 1) * dilation][hc * n_embd], oldest first */
    int n_hist;
} pn_qwen4exp_ple_state;

/** Allocate a zeroed PLE state. 0 or -1. Free with pn_qwen4exp_ple_state_free. */
int pn_qwen4exp_ple_state_init(pn_qwen4exp_ple_state *st, const pn_qwen4exp_hparams *hp);

/** Free a PLE state. NULL-safe. */
void pn_qwen4exp_ple_state_free(pn_qwen4exp_ple_state *st);

/** Scratch floats pn_qwen4exp_ple_apply needs. */
size_t pn_qwen4exp_ple_scratch_floats(const pn_qwen4exp_hparams *hp);

/**
 * The PLE layer on one token: K = groupRMS(Wk E) * gk, V = Wv E,
 * a_s = signed-sqrt((K_s . groupRMS(X)_s * gq) / sqrt(n_embd)), Gv_s = sigmoid(a_s) V,
 * N = groupRMS(Gv) * gc, C = silu(dilated causal depthwise conv of N), X += Gv + C.
 *
 * @param E        engram vector [n_embd] (pn_qwen4exp_engram_gather / _combine)
 * @param X        residual [hc][n_embd], updated in place
 * @param gate     out [hc] or NULL: sigmoid(a_s)
 * @param gated    out [hc * n_embd] or NULL: Gv
 * @param conv     out [hc * n_embd] or NULL: C
 * @return         0, or -1 (stderr) when the model has no PLE or a weight type is unusable
 *
 * Thread-safe: no (state, pn_qmv). Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_ple_apply(const pn_qwen4exp_model *m, pn_qwen4exp_ple_state *st, const float *E,
                          float *X, float *gate, float *gated, float *conv, float *scratch);

/** One sparse-attention layer's growing state: K/V cache and the indexer's raw / pooled keys. */
typedef struct {
    int il;          /* the layer */
    int n;           /* tokens held */
    int cap;         /* capacity in tokens */
    float *k;        /* [cap][n_head_kv][head_dim], normed + RoPE */
    float *v;        /* [cap][n_head_kv][head_dim] */
    float *idx_raw;  /* [cap][idx_head_dim], raw indexer keys */
    float *idx_pool; /* [cap / compress][idx_head_dim], pooled keys (norm + RoPE at block start) */
    int idx_f16;     /* 1: raw and pooled keys rounded to f16 as stored (llama.cpp's cache type, the
                        K80's idx_f16 = 1); 0: fp32 (default) */
    int kv_type;     /* pn_qwen4exp_kv_type: K and V rows rounded as that cache stores them (the
                        K80's opts.kv_type); fp32 (default) keeps them as computed */
    int kv_sink, kv_win;  /* Q4 / Q8W: the fp16 shadow (key s of the query at p reads k / v, rounded to
                             fp16, when s < sink or s > p - win, else kq / vq) */
    float *kq, *vq;  /* Q4 / Q8W: the body's values [cap][n_head_kv][head_dim] (allocated on first
                        use) */
} pn_qwen4exp_qsa_state;

/** KV cache format of the QSA layers. The values are foundry's FC_KV_* (one byte
 * layout: kv_format.cuh). */
typedef enum {
    PN_QWEN4EXP_KV_FP32 = 0,   /* fp32 rows (the reference) */
    PN_QWEN4EXP_KV_F16 = 1,    /* binary16, round to nearest even */
    PN_QWEN4EXP_KV_Q8 = 2,     /* Q8_0 blocks of 32 (binary16 scale + 32 int8), quantized as Q8_0 */
    PN_QWEN4EXP_KV_Q4 = 3,     /* TurboQuant Q4_0 body (qwen35moe_kv_q4.h) + an fp16 sink / recent-
                                  window shadow: QWEN35_KV_Q4_SINK (default 4) / _WIN (128) */
    PN_QWEN4EXP_KV_Q8W = 4,    /* Q8_0 body (as Q8) + Q4's fp16 sink / recent-window shadow */
} pn_qwen4exp_kv_type;

/** 1 for a type with the fp16 sink / window shadow over a quantized body (Q4, Q8W). */
static inline int pn_qwen4exp_kv_shadowed(int kv_type) {
    return kv_type == PN_QWEN4EXP_KV_Q4 || kv_type == PN_QWEN4EXP_KV_Q8W;
}

/** "fp32", "f16", "q8", "q4", "q8w"; "?" for anything else. Thread-safe: yes. Reentrant: yes. Signal-safe: yes */
const char *pn_qwen4exp_kv_name(int kv_type);

/** The type named "fp32" / "f16" / "q8" / "q4" / "q8w", or -1. Thread-safe: yes. Reentrant: yes. Signal-safe: yes */
int pn_qwen4exp_kv_parse(const char *name);

/** Bytes of one K or V row of head_dim values in kv_type (Q4 / Q8W: the body); 0 for a bad type
 * or shape (Q8 / Q4 / Q8W need head_dim % 32 == 0). Thread-safe: yes. Reentrant: yes. Signal-safe: yes */
size_t pn_qwen4exp_kv_row_bytes(int kv_type, int head_dim);

/**
 * x [n] through a kv_type cache and back, in place: f16 rounds each value (nearest even); Q8
 * quantizes each block of 32 as Q8_0 (pn_oracle_quantize_q8_0: d = amax / 127 to binary16,
 * code = roundf(x / d)) and dequantizes code * d (exact in fp32), the values the K80 kernels
 * read from the same bytes. Q4: the Q4 body's values (pn_kvq4_quant_row / dequant_row; the
 * shadow's are the f16 rounding); Q8W: its body's, as Q8. fp32 leaves x as it is. n % 32 == 0
 * for Q8 / Q4 / Q8W.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
void pn_qwen4exp_kv_round_row(int kv_type, float *x, int n);

/**
 * Device bytes of the per-sequence QSA state (K and V caches, Q4 / Q8W's fp16 shadow, raw-key ring,
 * pooled keys) on
 * each die of stage `stage` of the K80 layout (n_stage stages, layers split evenly in order;
 * n_rank dies per stage, each holding n_head_kv / n_rank KV heads; with more than two ranks each
 * QSA layer on one board pair, n_head_kv / 2 heads a die, and the bytes are the heaviest pair's), for
 * a sequence of cap tokens. The allocation the K80 forward makes, byte for byte.
 *
 * @return  Bytes, or 0 for a bad layout or KV type
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
uint64_t pn_qwen4exp_stage_state_bytes(const pn_qwen4exp_hparams *hp, int n_stage, int n_rank,
                                       int stage, int kv_type, int idx_f16, int cap);

/**
 * pn_qwen4exp_stage_state_bytes for one die: rank `rank` of stage `stage`. With more than two
 * ranks, the QSA layers of the rank's board pair (QSA layer q of the stage on pair q % pairs);
 * else every rank's share is the same. Rank 0 is the heaviest (the stage's figure).
 *
 * @return  Bytes, or 0 for a bad layout, rank or KV type
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
uint64_t pn_qwen4exp_rank_state_bytes(const pn_qwen4exp_hparams *hp, int n_stage, int n_rank,
                                      int stage, int rank, int kv_type, int idx_f16, int cap);

/** Allocate a zeroed state for layer il holding up to cap tokens. 0 or -1. */
int pn_qwen4exp_qsa_init(pn_qwen4exp_qsa_state *st, const pn_qwen4exp_hparams *hp, int il, int cap);

/**
 * Replay hooks (src/models/qwen4exp_replay.c). Off unless an environment variable is set
 * (read once): QWEN4EXP_IDX_DUMP=<file> appends one record per QSA selection, QWEN4EXP_ROUTER_DUMP=<file> one
 * per MoE routing; QWEN4EXP_IDX_REPLAY / QWEN4EXP_ROUTER_REPLAY=<another run's dump> make this run take that
 * run's choices at the same (layer, position). Record: int32 il, p, n, k; float values[n]; int32 chosen[k]
 * (indexer: n blocks, scores, k = budget blocks ascending; router: n experts, logits, k experts).
 *
 * Thread-safe: yes (one lock). Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_replay_any_on(void);   /* any of the four switches */
int pn_qwen4exp_idx_dump_on(void);
int pn_qwen4exp_router_dump_on(void);
void pn_qwen4exp_idx_dump(int il, int p, int n_blocks, const float *scores, const int *sel_blocks,
                          int budget);
const int *pn_qwen4exp_idx_replay(int il, int p, int n_blocks, int budget);   /* replayed blocks, or NULL */
void pn_qwen4exp_router_dump(int il, int p, int n_expert, const float *logits, const int *top, int k);
const int *pn_qwen4exp_router_replay(int il, int p, int n_expert, int k);     /* replayed experts, or NULL */

/** Free a sparse-attention state. NULL-safe. */
void pn_qwen4exp_qsa_free(pn_qwen4exp_qsa_state *st);

/** Q4 / Q8W: allocate the body's values kq / vq (zeroed) if they are not yet. 0 or -1. */
int pn_qwen4exp_qsa_body_alloc(pn_qwen4exp_qsa_state *st, const pn_qwen4exp_hparams *hp);

/** Scratch floats pn_qwen4exp_qsa_step needs for a state of capacity cap. */
size_t pn_qwen4exp_qsa_scratch_floats(const pn_qwen4exp_hparams *hp, int cap);

/**
 * One token at position st->n through sparse attention: q/gate split, q/k norms,
 * partial NeoX RoPE, the block indexer (raw key; pooled key when a block completes), top
 * min(blocks, budget / compress) blocks by score plus the tail (all blocks while within
 * budget), GQA over the selection, sigmoid gate, o_proj.
 *
 * @param x        block input [n_embd]
 * @param pregate  out [n_head * head_dim] or NULL: attention before the gate
 * @param n_sel    out or NULL: tokens attended
 * @param out      out [n_embd]
 * @return         0, or -1 when the state is full
 *
 * Thread-safe: no (state, pn_qmv). Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_qsa_step(const pn_qwen4exp_model *m, pn_qwen4exp_qsa_state *st, const float *x,
                         float *pregate, int *n_sel, float *out, float *scratch);

/**
 * The pn_qweight view of a bound tensor: rows = product of ne[1..], cols = ne[0].
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
pn_qweight pn_qwen4exp_qweight(const pn_qwen4exp_tensor *t);

/** One hyper-connection mixer: a layer's attn / ffn module, or the head mixer (no inject). */
typedef struct {
    const pn_qwen4exp_tensor *norm;          /* gamma, hc * n_embd (folded 1 + w) */
    const pn_qwen4exp_tensor *up;            /* [low_rank -> hc * n_embd] */
    const pn_qwen4exp_tensor *down_inject;   /* merged [down ; inject], or NULL */
    const pn_qwen4exp_tensor *down;          /* split form, or the head mixer's down */
    const pn_qwen4exp_tensor *inject;        /* split form; NULL for the head mixer */
} pn_qwen4exp_hc_weights;

/** Scratch floats pn_qwen4exp_hc_mix needs. */
size_t pn_qwen4exp_hc_scratch_floats(const pn_qwen4exp_hparams *hp);

/**
 * GatedResidual of the residual X [hc][n_embd]: Xn = groupRMS(X) * gamma,
 * lo = silu(D Xn / hc), G = sigmoid(U lo), m = mean over streams of G_s * Xn_s, and the raw
 * inject logits J Xn / hc (the combine applies 2 * sigmoid).
 *
 * @param m       out [n_embd], the block input
 * @param inject  out [hc] or NULL (head mixer)
 * @param scratch pn_qwen4exp_hc_scratch_floats(hp) floats
 * @return        0, or -1 when the weights are missing a part
 *
 * Thread-safe: no (pn_qmv). Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_hc_mix(const pn_qwen4exp_hparams *hp, const pn_qwen4exp_hc_weights *w,
                       const float *X, float *m, float *inject, float *scratch);

/**
 * combine(X, y, inject): X_s += 2 * sigmoid(inject_s) * y for every stream s.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
void pn_qwen4exp_hc_combine(const pn_qwen4exp_hparams *hp, float *X, const float *y,
                            const float *inject);

/**
 * Read and validate every `qwen4exp.*` hyperparameter. PLE arrays must be UINT64 (they
 * are hash constants and never go through float).
 *
 * @return  0, or -1 with a stderr line naming the bad or missing key
 *
 * Thread-safe: yes (reads only). Reentrant: yes. Signal-safe: no
 */
int pn_qwen4exp_read_hparams(pn_gguf_file *gguf, pn_qwen4exp_hparams *hp);

/**
 * Block il: a trunk layer (il < n_layer), or the MTP block (il == n_layer, when bound).
 *
 * @return  The block, or NULL
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
const pn_qwen4exp_layer *pn_qwen4exp_block(const pn_qwen4exp_model *m, int il);

/**
 * Bind every tensor of the trunk (and an MTP block stored in the same file). The engram
 * table is taken from `gguf`, or from `engram_path` (a GGUF holding only
 * per_layer_token_embd, e.g. shard 2 of a two-shard split), never both.
 *
 * @param gguf         Open trunk GGUF (borrowed; must outlive the model)
 * @param engram_path  Engram shard path, or NULL
 * @return             New model (free with pn_qwen4exp_free), or NULL with a stderr line
 *                     naming the missing or mis-shaped tensor
 *
 * Thread-safe: yes (no shared state). Reentrant: yes. Signal-safe: no
 */
pn_qwen4exp_model *pn_qwen4exp_load(pn_gguf_file *gguf, const char *engram_path);

/**
 * Bind the MTP block from a separate GGUF (block_count = trunk + 1, the block at index
 * hp.n_layer). The model takes ownership of `mtp_gguf` on success only.
 *
 * @return  0, or -1 with a stderr line (the model is unchanged)
 *
 * Thread-safe: no (the model). Reentrant: yes. Signal-safe: no
 */
int pn_qwen4exp_bind_mtp_file(pn_qwen4exp_model *model, pn_gguf_file *mtp_gguf);

/**
 * Free a model, closing the engram and MTP files it owns (never the trunk GGUF).
 *
 * Thread-safe: no (the model). Reentrant: yes. Signal-safe: no
 */
void pn_qwen4exp_free(pn_qwen4exp_model *model);

#ifdef __cplusplus
}
#endif

#endif /* PN_QWEN4EXP_H */
