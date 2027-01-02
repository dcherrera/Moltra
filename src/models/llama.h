/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
#ifndef PN_LLAMA_H
#define PN_LLAMA_H

#include "../../include/pantheon.h"
#include "../core/engine.h"
#include "../core/qweight.h"
#include "../formats/gguf.h"

/*
 * Llama model architecture.
 *
 * Covers: Llama 2, Llama 3, Llama 3.1/3.2, CodeLlama, Yi, Solar.
 *
 * Architecture:
 *   embed -> for each layer:
 *     RMSNorm -> Q/K/V proj -> RoPE -> GQA -> O proj -> residual ->
 *     RMSNorm -> SwiGLU FFN (gate*silu(up), down) -> residual
 *   -> RMSNorm -> LM head -> logits
 *
 * Two weight representations:
 *   1. F32 (legacy): all weights dequantized to tm_tensor (pn_llama_weights)
 *   2. Quantized: weights stay in mmap'd quant form (pn_llama_qweights)
 */

/* ============================================================
 * F32 weight structs (legacy)
 * ============================================================ */

/* Llama layer weights (F32) */
typedef struct {
    tm_tensor *attn_norm;       /* RMSNorm weight [n_embd] */
    tm_tensor *wq;              /* Q projection [n_head * head_dim, n_embd] */
    tm_tensor *wk;              /* K projection [n_kv_head * head_dim, n_embd] */
    tm_tensor *wv;              /* V projection [n_kv_head * head_dim, n_embd] */
    tm_tensor *wo;              /* Output projection [n_embd, n_head * head_dim] */
    tm_tensor *ffn_norm;        /* RMSNorm weight [n_embd] */
    tm_tensor *w_gate;          /* Gate projection [n_ff, n_embd] */
    tm_tensor *w_up;            /* Up projection [n_ff, n_embd] */
    tm_tensor *w_down;          /* Down projection [n_embd, n_ff] */
} pn_llama_layer;

/* Llama model weights (F32) */
typedef struct {
    int is_quantized;           /* Always 0: pn_model_free tells the two structs apart here */
    tm_tensor *tok_embd;        /* Token embeddings [n_vocab, n_embd] */
    tm_tensor *output_norm;     /* Final RMSNorm [n_embd] */
    tm_tensor *output;          /* LM head [n_vocab, n_embd] (may share with tok_embd) */
    pn_llama_layer *layers;     /* Per-layer weights [n_layer] */
    int n_layers;
    pn_gguf_file *gguf;         /* Kept open for on-the-fly dequant */
} pn_llama_weights;

/* ============================================================
 * Quantized weight structs
 * ============================================================ */

/* MoE expert weights (one expert's FFN) */
typedef struct {
    pn_qweight w_gate;          /* Gate projection [n_ff, n_embd] */
    pn_qweight w_up;            /* Up projection [n_ff, n_embd] */
    pn_qweight w_down;          /* Down projection [n_embd, n_ff] */
} pn_moe_expert;

/* Llama layer with quantized projections + F32 norms */
typedef struct {
    float *attn_norm;           /* RMSNorm weight [n_embd] (F32, owned) */
    pn_qweight wq;              /* Q projection (quantized, mmap) */
    pn_qweight wk;              /* K projection (quantized, mmap) */
    pn_qweight wv;              /* V projection (quantized, mmap) */
    pn_qweight wo;              /* Output projection (quantized, mmap) */
    float *bq, *bk, *bv, *bo;  /* Attention biases (NULL for Llama, F32 owned) */
    float *attn_q_norm;         /* Qwen3 per-head Q RMSNorm [head_dim] (F32 owned, NULL otherwise) */
    float *attn_k_norm;         /* Qwen3 per-head K RMSNorm [head_dim] (F32 owned, NULL otherwise) */
    float *ffn_norm;            /* RMSNorm weight [n_embd] (F32, owned) */
    pn_qweight w_gate;          /* Gate projection (quantized, mmap) — zeroed for MoE */
    pn_qweight w_up;            /* Up projection (quantized, mmap) — zeroed for MoE */
    pn_qweight w_down;          /* Down projection (quantized, mmap) — zeroed for MoE */
    /* MoE fields (NULL/zeroed for non-MoE models) */
    pn_qweight ffn_gate_inp;    /* Router [n_experts, n_embd] */
    pn_moe_expert *experts;     /* Array of n_experts (NULL for non-MoE) */
} pn_llama_qlayer;

/* Llama model with quantized weights */
typedef struct {
    int is_quantized;           /* Always 1, used to distinguish from pn_llama_weights */
    float *tok_embd;            /* Token embeddings [n_vocab * n_embd] (F32, owned), or NULL: embd_row gives the rows */
    /* With tok_embd NULL: one embedding row (n_embd floats, the values tok_embd held) into out; 0, or -1.
     * A GPU-resident tied head reads its rows on the die (llama_forward_cuda.c): no host table. */
    int (*embd_row)(void *ctx, uint32_t token, float *out);
    void *embd_row_ctx;
    float *output_norm;         /* Final RMSNorm [n_embd] (F32, owned) */
    pn_qweight output;          /* LM head (quantized or F32, mmap or owned) */
    float *output_f32;          /* LM head F32 if needed for tied embeddings (owned) */
    pn_llama_qlayer *layers;    /* Per-layer quantized weights [n_layer] */
    int n_layers;
    int n_embd;
    int n_vocab;
    pn_gguf_file *gguf;         /* Kept open (mmap backing) */
    void **owned;               /* buffers made at load (Q8_0 copies, llama_q8_load.c), freed with the weights */
    int n_owned, cap_owned;
} pn_llama_qweights;

/* ============================================================
 * Llama KV cache
 * ============================================================ */

typedef struct {
    tm_tensor **k_cache;        /* Key cache per layer [n_layer][n_kv_head, max_seq, head_dim] */
    tm_tensor **v_cache;        /* Value cache per layer [n_layer][n_kv_head, max_seq, head_dim] */
    int n_layers;
    int max_seq;
    /* WHERE THE LIVE KV ACTUALLY IS.
     *
     * NULL — and it stays NULL on every path but one — means the tensors above hold it and a
     * snapshot is a host memcpy. NON-NULL means the cache lives on an accelerator: the
     * Tenstorrent backend running ON-CARD ATTENTION keeps it in card DRAM as bf16, the
     * tensors above are never written, and a snapshot that read them anyway would export a
     * page of zeros and call it a session.
     *
     * It is a FUNCTION POINTER rather than a device handle for two reasons that both matter.
     * llama_state_snapshot.c then needs no accelerator header and links into every build,
     * including the ones with no card support compiled in; and the off-hardware suite can
     * install a FAKE mover, so the card branch is covered by a test that can go red instead
     * of by an `#ifdef` nothing exercises.
     *
     * Set by the FORWARD that owns the cache, not by whoever allocated it — the forward is
     * the only code that knows which arm is live. */
    void *kv_device;
    /* Move one layer's K (`values` 0) or V (`values` 1) between the device and a packed
     * [head][position][dim] fp32 array of `position_count` positions. `capture` non-zero is
     * device -> host; zero is host -> device. Returns 0, or non-zero on a failed transfer —
     * which the caller must NOT absorb. */
    int (*kv_move)(void *device, int layer, int values, int position_count, float *rows,
                   int capture);
    /* Called by pn_llama_kv_cache_free while kv_device is set: the forward that owns the
     * device copy forgets this cache (it must not write to it again). NULL = nothing to do. */
    void (*kv_forget)(void *device, void *cache);
    /* Non-NULL for a lazy ring (pn_llama_kv_cache_new_lazy): every tensor's data is a slice of
     * this one anonymous mapping, whose pages cost host RAM only once written. */
    void *lazy_map;
    size_t lazy_bytes;
} pn_llama_kv_cache;

/* ============================================================
 * Forward passes
 * ============================================================ */

/* Forward pass — quantized weights + arena (preferred) */
tm_tensor* pn_llama_forward(pn_model *model, uint32_t token, pn_state *state);

/* Forward pass — F32 weights (legacy) */
tm_tensor* pn_llama_forward_f32(pn_model *model, uint32_t token, pn_state *state);

#ifdef USE_CUDA
/* ============================================================
 * Single-die GPU forward (plain-Llama arch: MiniCPM5, Llama-3, etc.)
 *
 * Mirrors pn_llama_forward with the projections, norms, SwiGLU FFN and LM head on
 * the GPU (Foundry fc_* kernels, GPU-resident weights). Attention: for Qwen3 (NEOX
 * RoPE, q/k RMSNorm) it runs on the die too, with an fp32 device KV cache, batched
 * flash prefill (pn_llama_prefill) and a CUDA graph per decode step; other models
 * (interleaved RoPE) and PN_LLAMA_CUDA_HOST_ATTN=1 keep RoPE + GQA softmax on the
 * host, bit-identical to the CPU oracle. Non-MoE softmax layers only.
 * ============================================================ */

/**
 * Repack + upload every quantized projection (q/k/v/o + gate/up/down + LM head)
 * and the F32 norms/embeddings of a loaded pn_llama_qweights to persistent
 * device buffers, attaching the GPU handle to the model. Idempotent; a no-op
 * (leaving the model un-uploaded) when fc_available() is false or a weight's
 * quant type has no GPU kernel. The CPU weights are kept live (host fallback).
 *
 * @param model  Loaded pn_model whose weights are pn_llama_qweights.
 * @return       0 on success (or graceful skip when no GPU), -1 on failure.
 *
 * Thread-safe: no  Reentrant: no  Signal-safe: no
 */
int pn_llama_gpu_upload(pn_model *model);

/* How the upload stores dense weights on the die. NATIVE keeps each tensor's GGUF type
 * (BF16 and F16 run their own kernels, quantized types are repacked); F16 converts
 * BF16 / F32 to binary16, keeping in fp32 any tensor binary16 cannot hold exactly; F32
 * widens everything dense to fp32 (exact); Q8_0 quantizes dense tensors to Q8_0. */
typedef enum {
    PN_LLAMA_GPU_NATIVE = 0,
    PN_LLAMA_GPU_F16,
    PN_LLAMA_GPU_F32,
    PN_LLAMA_GPU_Q8_0,
} pn_llama_gpu_format;

/** pn_llama_gpu_upload with an explicit weight format (pn_llama_gpu_upload reads
 *  PN_LLAMA_GPU_WEIGHTS: native | f16 | f32 | q8_0; default native). */
int pn_llama_gpu_upload_fmt(pn_model *model, pn_llama_gpu_format fmt);

/* 1 if the model has a live GPU-resident weight handle attached. */
int pn_llama_model_gpu_loaded(const pn_model *model);

/* 1 if the model's attention runs on the die (the on-die arm), 0 on the host arm. */
int pn_llama_cuda_attention_on_die(const pn_model *model);

/* The decoder's CUDA context (an fc_cuda_ctx *), NULL when not loaded: other parts of the model
 * (the Qwen3-ASR encoder) run on the same die and stream. */
void *pn_llama_cuda_ctx(const pn_model *model);

/* Free the GPU handle + all its device buffers (detaches from the model). */
void pn_llama_gpu_free(pn_model *model);

/* The die's KV now: states whose KV is resident (*resident), sequences handed back to a host ring for another
 * state's so far (*handbacks), and the device bytes those KV caches hold (*bytes). Any pointer may be NULL. */
void pn_llama_cuda_kv_stats(const pn_model *model, int *resident, long *handbacks, uint64_t *bytes);

/* pn_llama_kv_sets on the CUDA forward. 0, or -1. */
int pn_llama_cuda_kv_sets(pn_model *model, int n);

/* pn_llama_kv_drop on the CUDA forward. 0, or -1. */
int pn_llama_cuda_kv_drop(pn_model *model);

/* The head over its rows [row0, row0 + n) only (n 0: every row): the step's head matvec and the logits it returns
 * (n floats, row row0 first), for a caller that reads no other row. Drops the decode graphs. 0, or -1. */
int pn_llama_cuda_head_rows(pn_model *model, int row0, int n);

/* Keys per decode split (a multiple of 16; the default 128): a smaller one splits a short context over more blocks
 * (the cap of splits stays). Drops the decode graphs. 0, or -1 (attention not on the die). */
int pn_llama_cuda_decode_kps(pn_model *model, int kps);

/* One decode step for two sequences at once (tokens[r] at states[r]->pos), each row's logits (n floats: the head's
 * rows, pn_llama_cuda_head_rows) into out0 / out1, bit for bit a one-row step's; each weight read once. Needs
 * attention on the die and pn_llama_kv_sets >= 2; states without embd_override or hidden_out. 0, or -1 with
 * nothing advanced (step each row alone then). */
int pn_llama_forward_cuda_pair(pn_model *model, const uint32_t tokens[2], pn_state *states[2], float *out0,
                               float *out1, int n);

/**
 * Single-die GPU forward for one token. Requires pn_llama_gpu_upload() to have
 * attached a GPU handle. Returns a freshly-allocated logits tm_tensor [n_vocab]
 * (caller owns it), or NULL on failure / no GPU handle. Advances state->pos.
 *
 * Thread-safe: no  Reentrant: no  Signal-safe: no
 */
tm_tensor* pn_llama_forward_cuda(pn_model *model, uint32_t token,
                                 pn_state *state);

/**
 * Batched prompt prefill on the die (the on-die attention arm): rows as pn_llama_prefill
 * (embd_rows[i] non-NULL overrides tokens[i]). Advances state->pos by n_tokens and returns
 * the last position's logits, or NULL with the state unchanged when this model does not
 * run attention on the die (the caller runs the per-token loop). pn_llama_prefill routes
 * here for a model on this forward.
 *
 * Thread-safe: no  Reentrant: no  Signal-safe: no
 */
tm_tensor *pn_llama_prefill_cuda(pn_model *model, const uint32_t *tokens,
                                 const float *const *embd_rows, int n_tokens, pn_state *state);

/**
 * Upload for hidden rows only (an encoder use of a decoder, e.g. a text encoder): every layer and
 * its norms on the die, no LM head and no final norm; the lookups read token_embd on the host. The
 * model's forward and prefill then refuse (no logits); pn_llama_hidden_rows runs on the die. ctx:
 * an fc_cuda_ctx another part of the model owns on the same die (shared, not freed here), or NULL
 * for the model's own on its die. Each layer's tensors are acquired, uploaded and released, so a
 * coded file or a lazy view holds one layer on the host. Needs the on-die attention arm.
 * @return 0, or -1 (nothing attached)
 *
 * Thread-safe: no  Reentrant: no  Signal-safe: no
 */
int pn_llama_gpu_upload_rows(pn_model *model, pn_llama_gpu_format fmt, void *ctx);

/**
 * pn_llama_gpu_upload_fmt on a context another part of the model owns on the same die (an fc_cuda_ctx; shared,
 * not freed here): the whole model, head included, on that context's stream.
 * @return 0, or -1 (NULL ctx, or nothing attached)
 *
 * Thread-safe: no  Reentrant: no  Signal-safe: no
 */
int pn_llama_gpu_upload_on(pn_model *model, pn_llama_gpu_format fmt, void *ctx);

/**
 * pn_llama_hidden_rows on the die (pn_llama_hidden_rows routes here for a model on the CUDA
 * forward): the batched on-die prefill through layers [0, n_layers), every row's residual stream
 * out, before the final norm. Commits state->pos.
 * @return 0, or -1 (state untouched) without the on-die arm
 *
 * Thread-safe: no  Reentrant: no  Signal-safe: no
 */
int pn_llama_hidden_rows_cuda(pn_model *model, const uint32_t *tokens, int n_tokens, int n_layers,
                              pn_state *state, float *out_rows);

/**
 * n token rows on the die (the contract of pn_llama_prefill_argmax), or -1 when this model does not run
 * attention on the die.
 *
 * Thread-safe: no  Reentrant: no  Signal-safe: no
 */
int pn_llama_prefill_argmax_cuda(pn_model *model, const uint32_t *tokens, const float *const *embd_rows,
                                 int n_tokens, int from, pn_state *state, int *argmax);
/* pn_llama_prefill_argmax_until on the die. */
int pn_llama_prefill_argmax_until_cuda(pn_model *model, const uint32_t *tokens, const float *const *embd_rows,
                                       int n_tokens, int from, const int *expect, int n_expect, pn_state *state,
                                       int *argmax);
/**
 * The KL tool's prefill (tools/kld): one sequence of n_tokens from position 0 (state->pos must be 0) through the
 * batched prefill on the die, and the logits of rows [from, n_tokens) into out ((n_tokens - from) * n_vocab floats,
 * row-major). Qwen2 and Qwen3 dense: attention biases added, q/k RMSNorm when the model has it, NEOX RoPE (llama.cpp's
 * rope type for both). The head is the row-invariant GEMM in rows mode, else the batched matvec. Attention need not
 * run on the die for decode (Qwen2 keeps the host arm there). 0, or -1 (no such forward for this model).
 *
 * Thread-safe: no  Reentrant: no  Signal-safe: no
 */
int pn_llama_prefill_logits_cuda(pn_model *model, const uint32_t *tokens, int n_tokens, int from, pn_state *state,
                                 float *out);
/**
 * Every layer weight and the LM head on the die read back and compared bit for bit with the model file's values (a
 * weak die bit shows as a differing row): the number of rows that differ, or -1 when a weight is not held as exact
 * dense rows (F32 / F16 / BF16 on both sides).
 *
 * Thread-safe: no  Reentrant: no  Signal-safe: no
 */
long pn_llama_cuda_verify_weights(pn_model *model);
#endif /* USE_CUDA */

/**
 * Keep up to n states' KV on the accelerator at once (1-16; default 1): with n > 1 a switch between
 * those states moves no KV (the CUDA dense forward on the die; the CPU and Metal paths read each
 * state's host ring already, so there it is a no-op). A live-session server sets n to its session
 * count. Call with no forward running on the model.
 * @return 0, or -1 (n out of range, out of memory)
 *
 * Thread-safe: no (the model's lock)  Reentrant: no  Signal-safe: no
 */
int pn_llama_kv_sets(pn_model *model, int n);

/**
 * Give the accelerator's KV room back: every state's KV handed back to its host ring, the device caches and
 * decode graphs freed (the next forward allocates and captures them again; the pn_llama_kv_sets count stays).
 * For a model that sits idle while another part uses the die. No-op on the CPU and Metal paths. Call with no
 * forward running on the model.
 * @return 0, or -1
 *
 * Thread-safe: no (the model's lock)  Reentrant: no  Signal-safe: no
 */
int pn_llama_kv_drop(pn_model *model);

#ifdef USE_TT
/* ============================================================
 * Tenstorrent Blackhole forward (plain-Llama arch)
 *
 * Same shape as the CUDA path — the device does the matrices, the host keeps
 * RoPE, KV append and GQA-softmax for bit-parity with the CPU oracle — with two
 * differences. Weights come from a converted FTTW artifact resident in the
 * card's GDDR6 and NOT from the GGUF directly; and the norms, residual adds and
 * SwiGLU gate stay on the host as well. src/accel/tt/pn_tt_device.h states which
 * capability gaps force that and what closes them.
 *
 * THE ARTIFACT IS PRODUCED AND CACHED FROM THE `.gguf`, NOT ASKED FOR. Tensix
 * eats 32x32 tiles in four 16x16 faces and the matmul kernels read a block-float
 * the unpacker decodes natively, so a GGUF can never be uploaded as it stands —
 * but that conversion is a shader cache, not a question. `--model x.gguf` on its
 * own converts once, caches beside the checkpoint, and is instant thereafter.
 * PN_TT_ARTIFACT still names an artifact to use INSTEAD, as an override.
 * ============================================================ */

/**
 * Open the card, make the checkpoint's matmul weights resident, and attach the
 * handle to the model.
 *
 * Converts the model's `.gguf` into a card-ready artifact if no valid cached one
 * is beside it, choosing the precision rung from what fits — never asking. A
 * first load of a large model prints a progress bar; later loads print one line
 * naming the rung and the fit.
 *
 * Refuses — leaving the model CPU-resident — when the weights are F32 or MoE,
 * the card is absent, or the model does not fit at any rung the card can load.
 * A refusal for not fitting carries the arithmetic; it is never a silent
 * fallback to a cheaper rung than the one it reports.
 *
 * @param model  Loaded pn_model whose weights are pn_llama_qweights and whose
 *               `path` is the source checkpoint.
 * @return       0 on success, -1 on refusal or failure.
 *
 * Thread-safe: no  Reentrant: no  Signal-safe: no
 */
int pn_llama_tt_upload(pn_model *model);

/* 1 if the model has a live Tenstorrent residency attached. */
int pn_llama_model_tt_loaded(const pn_model *model);

/* Release the residency and detach from the model. Never parks the core. */
void pn_llama_tt_free(pn_model *model);

/**
 * One decode step with every projection on the card. Returns a freshly
 * allocated logits tm_tensor [n_vocab] (caller owns it), or NULL on failure — a
 * failed matmul is never absorbed into a plausible answer. Advances state->pos.
 *
 * Thread-safe: no  Reentrant: no  Signal-safe: no
 */
tm_tensor* pn_llama_forward_tt(pn_model *model, uint32_t token, pn_state *state);

/**
 * BATCHED multi-token prefill on the card — the same contract as pn_llama_prefill, on the
 * TT route.
 *
 * Ingests n_tokens positions starting at state->pos, advances state->pos by n_tokens and
 * returns the LAST position's logits (caller owns the tm_tensor), or NULL — WITHOUT having
 * mutated state — when the batched path refuses, in which case the caller runs its ordinary
 * per-token loop. Refusals: fewer than 2 tokens, PN_TT_PREFILL=0, on-card attention (its
 * rotary, KV append and flash decode each take ONE position), any of the diagnostic arms
 * (PN_TT_TRACE / ATTN_CHECK / ROPE_CHECK / ROW_CENSUS, all of which read row 0 as if the
 * other 31 were padding), or a prompt that would wrap the KV ring.
 *
 * A tile is 32 rows and a matvec is Mt=1, so the card already multiplies 32 rows against
 * every weight tile it reads and 31 of them are zero padding. This fills them with prompt
 * positions: same descriptor, same weight traffic, same reader floor, 32 tokens. The LAST
 * token is deliberately NOT batched — it goes through pn_llama_forward_tt, so the LM head,
 * the on-card top-N and the sparse-logit presentation are the shipping code unmodified.
 *
 * Thread-safe: no  Reentrant: no  Signal-safe: no
 */
tm_tensor* pn_llama_prefill_tt(pn_model *model, const uint32_t *tokens,
                               const float *const *embd_rows, int n_tokens, pn_state *state);
#endif /* USE_TT */

/* Batched multi-token prefill (quantized, non-MoE Llama/Qwen path).
 *
 * Processes n_tokens positions in one shot using GEMM projections, producing
 * exactly the same KV-cache state and final-token logits as running n_tokens
 * sequential pn_llama_forward() calls. Advances state->pos by n_tokens and
 * returns the logits for the LAST position (caller owns the tm_tensor).
 *
 * For each position i: if embd_rows && embd_rows[i] != NULL, that [n_embd]
 * vector is used as the input embedding (image-token override); otherwise
 * tokens[i] is looked up in the token-embedding table.
 *
 * Returns NULL (without mutating state) if the model is not supported by the
 * batched path (e.g. MoE, F32 legacy weights, ternary). Callers should fall
 * back to the per-token loop in that case. When state->hidden_out is set, the last
 * position's final-RMSNorm hidden state (n_embd floats) is written there too. */
tm_tensor* pn_llama_prefill(pn_model *model, const uint32_t *tokens,
                            const float *const *embd_rows, int n_tokens,
                            pn_state *state);

/**
 * Embedding pass: run the batched prefill over `tokens` from state->pos and
 * write the LAST position's final-RMSNorm hidden state (n_embd floats) to
 * out_hidden. The LM head is skipped. Commits state->pos like pn_llama_prefill.
 * The caller keeps state->pos + n_tokens within the KV ring.
 *
 * @return 0, or -1 (state untouched) when the model is outside the batched
 *         path's envelope (MoE, F32 legacy weights, ternary, a GPU forward)
 *
 * Thread-safe: no (mutates state; one caller per state)  Reentrant: no
 * Signal-safe: no
 */
int pn_llama_last_hidden(pn_model *model, const uint32_t *tokens, int n_tokens,
                         pn_state *state, float *out_hidden);

/**
 * Hidden-rows pass (an encoder use of a decoder, e.g. a text encoder that reads an inner layer):
 * run the batched prefill over `tokens` from state->pos through layers [0, n_layers) only
 * (n_layers <= 0 or >= the model's: all), and write EVERY position's residual stream after the
 * last layer run, before the final RMSNorm, to out_rows[n_tokens * n_embd] (row-major). The
 * final norm and LM head never run. Commits state->pos like pn_llama_prefill.
 *
 * @return 0, or -1 (state untouched) when the model is outside the batched path's envelope
 *
 * Thread-safe: no (mutates state; one caller per state)  Reentrant: no
 * Signal-safe: no
 */
int pn_llama_hidden_rows(pn_model *model, const uint32_t *tokens, int n_tokens, int n_layers,
                         pn_state *state, float *out_rows);

/**
 * Finish one position's q/k/v projections for layer `l`, before RoPE: add the
 * optional attention biases (Qwen2) and apply the per-head Q/K RMSNorm (Qwen3).
 * A no-op for plain Llama. Every forward (CPU, CUDA, Tenstorrent) calls THIS, so
 * a backend that reads q/k/v back to the host cannot skip a step the CPU oracle
 * takes. `q` is [n_head*head_dim], `k`/`v` are [n_kv_head*head_dim], in place.
 *
 * Thread-safe: yes (touches only its arguments)  Reentrant: yes  Signal-safe: no
 */
void pn_llama_qkv_finish(const pn_llama_qlayer *l, const pn_config *cfg,
                         float *q, float *k, float *v);

/* Batched single-token decode across B independent sequences (quantized,
 * non-MoE Llama/Qwen path).
 *
 * Decodes ONE token for each of `batch` sequences in a single M=batch GEMM
 * pass, so every weight is dequantized once and applied to all B rows — the
 * same amortization prefill uses, now for autoregressive decode. Each
 * states[b] supplies sequence b's own KV cache and position (the sequences are
 * fully independent: different lengths and positions are fine, and each
 * attends only its own cache). For row b: if embd_rows && embd_rows[b], that
 * [n_embd] vector is the input embedding; otherwise tokens[b] is looked up.
 *
 * Writes [batch, n_vocab] row-major logits into out_logits (caller-allocated)
 * and advances each states[b]->pos by one. Returns 0 on success, or -1 without
 * mutating any state if the model/quant is unsupported (caller falls back to
 * per-sequence pn_llama_forward). */
int pn_llama_forward_batch(pn_model *model, const uint32_t *tokens,
                           const float *const *embd_rows, pn_state **states,
                           int batch, float *out_logits);

/* Ragged batched speculative-decode verify (multi-sequence, quantized non-MoE
 * path). Verifies n_seqs INDEPENDENT sequences in one forward pass: block b is
 * n_tok[b] candidate tokens for sequence states[b], starting at states[b]->pos.
 * `tokens` is the concatenation of all blocks (M = sum n_tok[b] rows, grouped by
 * sequence, block b occupying rows off[b]..off[b]+n_tok[b]-1).
 *
 * Structured as pn_llama_forward_batch's body with P = M: every projection, FFN
 * and the LM head is a single M=P pn_qmm (each weight row dequantized once and
 * dotted against every activation row independently), so a given output row's
 * logits are bit-identical whether it is verified alone or alongside any other
 * rows or sequences. Only the attention pre-processing (bias, per-head QK-norm,
 * RoPE at each row's true position, KV write into that row's own cache) and the
 * per-query causal attention are ragged: row r uses sequence row_seq[r]'s cache,
 * position row_pos[r] = states[b]->pos + (r - off[b]), and attends exactly its
 * committed prefix 0..states[b]->pos-1 plus its block's rows 0..(r-off[b]) via a
 * seq_len = states[b]->pos + (r-off[b]) + 1 mask. It therefore never sees any
 * other sequence's cache or any row after it. K/V for every row IS written into
 * its sequence's cache at its position, but NO states[b]->pos is advanced (free
 * per-slot rollback: the caller commits accepted rows by advancing pos, and the
 * uncommitted slots are overwritten by the next real write and never read).
 *
 * Writes [M, n_vocab] row-major logits into out_logits (caller-owned); row r
 * predicts the token AFTER candidate r. Returns 0 on success, or -1 (without
 * mutating any state) if the model/quant is unsupported, M > PN_QMM_MAX_B, or any
 * block would wrap its cache (states[b]->pos + n_tok[b] > that state's kv
 * max_seq). Callers fall back to per-sequence pn_llama_verify in that case. */
int pn_llama_verify_batch(pn_model *model, const uint32_t *tokens,
                          pn_state **states, const int *n_tok, int n_seqs,
                          float *out_logits);

/* Speculative-decode verify pass (single sequence, quantized non-MoE path).
 *
 * Runs ONE batched forward over n_tokens candidate tokens starting at the
 * sequence's current position state->pos, using the exact same M=P machinery as
 * pn_llama_prefill (panel-path projections + FFN GEMMs, causal flash attention
 * for the P queries over the existing cache, and the batched LM head), but:
 *
 *   1. it computes the LM head for EVERY one of the P positions and writes the
 *      full [n_tokens, n_vocab] row-major logits into out_logits (caller-owned),
 *      so the caller can verify each drafted token against its own prediction;
 *   2. it does NOT advance state->pos. The K/V for the P positions ARE written
 *      into the cache at slots pos..pos+P-1 (position-indexed), but because pos
 *      is left untouched those slots are uncommitted: rejected drafts are undone
 *      for free by simply not advancing pos, and the stale slots are overwritten
 *      by the next real write and never read (seq_len derives from pos).
 *
 * Row i's logits depend only on tokens 0..i (causal), so the prediction used to
 * accept/reject token i is exactly the logits the model produces for the prefix
 * ending at candidate i, independent of the candidates after it. This is what
 * makes greedy speculative decode lossless: the accepted stream is always the
 * plain-greedy stream, whatever the draft quality.
 *
 * Returns 0 on success, or -1 (without mutating state) if the model/quant is
 * unsupported (caller falls back to plain decode). */
int pn_llama_verify(pn_model *model, const uint32_t *tokens,
                    const float *const *embd_rows, int n_tokens,
                    pn_state *state, float *out_logits);

/* Greedy rows: n_tokens rows appended at state->pos in one batched forward (as pn_llama_prefill; row i is
 * embd_rows[i] when embd_rows and it are non-NULL, else tokens[i]'s embedding), with argmax[i - from] = the
 * greedy token after row i (the first largest logit) for every row i in [from, n_tokens); state->pos advances by
 * n_tokens. So one pass both prefills a prompt and checks a draft appended to it. A drafted continuation is checked in one pass: the caller keeps the rows whose next row matches
 * argmax and sets state->pos back to the last kept row (the rows past it are overwritten later and never read).
 * The batched rows are the prefill's arithmetic, not the step's, so a near tie may come out the other way.
 * The Metal and CUDA dense forwards run it on the GPU, the quantized CPU path in blocks of 16 rows.
 * Returns 0, or -1 when the forward has no such pass (state->pos may have moved: the caller sets it back). */
int pn_llama_prefill_argmax(pn_model *model, const uint32_t *tokens, const float *const *embd_rows, int n_tokens,
                            int from, pn_state *state, int *argmax);

/* pn_llama_prefill_argmax where only the leading run of argmax[0, n_expect) equal to expect[] is wanted: the CUDA
 * dense forward stops computing those rows' head at the first that differs (the ones after it in [0, n_expect) may
 * be -1); every argmax from n_expect on, and every one up to and including the first difference, is
 * pn_llama_prefill_argmax's. expect NULL or n_expect 0: pn_llama_prefill_argmax. */
int pn_llama_prefill_argmax_until(pn_model *model, const uint32_t *tokens, const float *const *embd_rows,
                                  int n_tokens, int from, const int *expect, int n_expect, pn_state *state,
                                  int *argmax);

/* One sequence's part of pn_llama_rows_multi. */
#define PN_LLAMA_MULTI_MAX 16
typedef struct pn_llama_seq {
    pn_state *state;
    const uint32_t *tokens;          /* n rows at state->pos (row i = embd_rows[i] when that is non-NULL) */
    const float *const *embd_rows;
    int n;
    int from;                        /* >= 0: pn_llama_prefill_argmax's rows from `from` into argmax; -1: as
                                      * pn_llama_prefill (n == 1: one decode step), the last row's logits */
    int *argmax;
    const int *expect;               /* with from >= 0: as pn_llama_prefill_argmax_until (NULL: every row) */
    int n_expect;
    float *logits;                   /* n_vocab floats, when from < 0 */
    int rc;                          /* out: 0, or -1 */
} pn_llama_seq;

/* Several sequences' calls at once: each seqs[i] as its own pn_llama_prefill / pn_llama_prefill_argmax, with the
 * same bits and the same state->pos after it. On the die (the CUDA dense forward, row-invariant prefill, a KV set
 * each) the rows run stacked in one forward and the one-row steps in one batched step; elsewhere, one at a time.
 * Returns 0 when every seqs[i].rc is 0. At most PN_LLAMA_MULTI_MAX, no state twice. */
int pn_llama_rows_multi(pn_model *model, pn_llama_seq *seqs, int n);
/* 1 when pn_llama_rows_multi stacks this model's sequences (on the die, row-invariant prefill), else 0. */
int pn_llama_rows_multi_ready(const pn_model *model);
#ifdef USE_CUDA
int pn_llama_rows_multi_cuda(pn_model *model, pn_llama_seq *seqs, int n);
int pn_llama_rows_multi_ready_cuda(const pn_model *model);
#endif

/* ============================================================
 * Weight loading
 * ============================================================ */

/* Load quantized weights from GGUF (zero-copy mmap).
 * Only dequants tok_embd and norms to F32. Returns NULL if unsupported quant type. */
pn_llama_qweights* pn_llama_load_gguf_quantized(pn_gguf_file *gguf, pn_config *config);

/* Load F32 weights from GGUF (dequants everything). Legacy loader. */
pn_llama_weights* pn_llama_load_gguf(pn_gguf_file *gguf, pn_config *config);

/* Load from HuggingFace safetensors format (BF16 or ternarized).
 * Detects format automatically. Loads tokenizer from vocab.json+merges.txt
 * in the same directory as config_path. */
pn_llama_qweights* pn_llama_load_safetensors(const char *model_path,
                                              const char *config_path,
                                              pn_config *config);

/* Load BPE tokenizer from HuggingFace directory (vocab.json + merges.txt).
 * dir_path: directory containing vocab.json and merges.txt.
 * config: parsed config (used for bos/eos token IDs). */
ft_tokenizer* pn_llama_load_hf_tokenizer(const char *dir_path, const pn_config *config);

/* Token `token`'s embedding row (n_embd floats) into out: from tok_embd, or embd_row when the host keeps no
 * table. 0, or -1 (out zeroed). */
int pn_llama_embd_row(const pn_llama_qweights *qw, uint32_t token, float *out);

/* Free */
void pn_llama_weights_free(pn_llama_weights *w);
void pn_llama_qweights_free(pn_llama_qweights *qw);

/* KV cache */
pn_llama_kv_cache* pn_llama_kv_cache_new(int n_layers, int n_kv_head, int max_seq, int head_dim);
void pn_llama_kv_cache_free(pn_llama_kv_cache *cache);
/* The same ring as zero-on-demand pages (llama_kv_lazy.c): for a state whose attention runs on
 * a die, where the host ring is only a hand-back target. */
pn_llama_kv_cache* pn_llama_kv_cache_new_lazy(int n_layers, int n_kv_head, int max_seq, int head_dim);
/* Zero every row: a lazy ring gives its written pages back (zero again on the next read), an
 * eager one is memset. 0, or -1 when the remap fails (the ring is then memset). */
int pn_llama_kv_cache_zero(pn_llama_kv_cache *cache);

/* ============================================================
 * Session snapshot — llama-family KV cache at a token position
 * (llama_state_snapshot.c). Pure host memory: this family's whole per-session
 * state IS the KV cache, and on every backend Pantheon has today — CPU, CUDA
 * and Tenstorrent — those rows live in host RAM, so there is no device readback
 * to arrange. Reached through core/session_snapshot.h, which picks this family
 * or the qwen35moe dual-state one from the model's arch; call that, not these.
 * ============================================================ */

/**
 * Deep-copy rows [0, pos) of every layer out of a live KV cache.
 *
 * @param cache_v  pn_llama_kv_cache * (pn_state::kv_cache on this family)
 * @param pos      committed length; must be > 0 and <= the cache's max_seq,
 *                 because the live cache is a RING and a wrapped one no longer
 *                 holds rows [0, pos)
 * @return         Opaque snapshot (free with pn_llama_kv_snapshot_free), or NULL
 *
 * Thread-safe: no (caller serializes against the generation that owns `cache`)
 * Reentrant: yes
 * Signal-safe: no
 */
void *pn_llama_kv_snapshot(const void *cache_v, int pos);

/**
 * Copy a snapshot back into a live KV cache. Validates n_layers / n_kv_head /
 * head_dim exactly and bounds pos against THIS cache's ring; max_seq itself
 * need not match, since the rows are repacked on the way in. The caller sets
 * pn_state::pos to pn_llama_kv_snapshot_pos() afterwards.
 *
 * @return 0 on success, -1 if the snapshot does not fit this cache
 *
 * Thread-safe: no (same discipline as the capture)
 * Reentrant: yes
 * Signal-safe: no
 */
int pn_llama_kv_restore(void *cache_v, const void *snap);

/** The position a snapshot was taken at, or -1. */
int pn_llama_kv_snapshot_pos(const void *snap);

/** Free a snapshot. NULL-safe. */
void pn_llama_kv_snapshot_free(void *snap);

/**
 * Serialize a snapshot into ONE contiguous little-endian blob (magic "PNLK").
 *
 * @param snap             Snapshot from pn_llama_kv_snapshot()
 * @param weights_version  Opaque model-identity tag, echoed in the header
 * @param bytes_out        Receives a malloc'd buffer (caller frees)
 * @param len_out          Receives its length
 * @return                 0 on success, -1 on failure
 *
 * Thread-safe: yes (reads the snapshot only)
 * Reentrant: yes
 * Signal-safe: no
 */
int pn_llama_kv_snap_serialize(const void *snap, uint64_t weights_version,
                               unsigned char **bytes_out, size_t *len_out);

/**
 * Parse a blob back into an opaque snapshot (free with
 * pn_llama_kv_snapshot_free). Validates magic, version, framing, every derived
 * size, and that the blob is consumed EXACTLY — trailing bytes are a refusal.
 *
 * @return Opaque snapshot, or NULL on any validation failure.
 *
 * Thread-safe: yes
 * Reentrant: yes
 * Signal-safe: no
 */
void *pn_llama_kv_snap_deserialize(const unsigned char *bytes, size_t len,
                                   uint64_t *weights_version_out);

#endif /* PN_LLAMA_H */
