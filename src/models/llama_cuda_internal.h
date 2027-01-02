/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file llama_cuda_internal.h
 * @brief The single-die CUDA dense forward's shared state (llama_forward_cuda.c,
 *        llama_cuda_weights.c, llama_cuda_attn.c, llama_cuda_prefill.c). Not public.
 * @status complete
 * @issues None
 * @todo None
 *
 * Two attention arms. The HOST arm reads q/k/v back each layer and runs RoPE and the GQA
 * softmax on the host, bit-identical to the CPU oracle (the original path, kept as the
 * debug arm and the only arm for interleaved-RoPE models). The ON-DIE arm (Qwen3: NEOX
 * RoPE + per-head q/k RMSNorm, no attention biases) keeps the fp32 KV cache on the die:
 * fused q/k-norm + RoPE, KV append and split flash decode per token, batched flash
 * prefill for prompts, and a CUDA graph of the whole decode step.
 */
#ifndef PN_LLAMA_CUDA_INTERNAL_H
#define PN_LLAMA_CUDA_INTERNAL_H

#ifdef USE_CUDA

#include "llama.h"

#include "../core/engine.h"
#include "../core/qweight.h"
#include "gpu_graph_capture_tracker.h"
#include "cuda/fc_cuda.h"

/* One GPU-resident weight: device bytes in a kernel's layout + shape. */
typedef struct {
    fc_buffer *bytes;       /* device bytes (NULL => host fallback) */
    int type;               /* GGUF type of the DEVICE bytes (after any conversion) */
    int rows;
    int cols;
    int row_stride;         /* device row stride in bytes */
    const pn_qweight *cpu;  /* host weight (fallback) */
    int warp_rows;          /* a dense weight a model opted into fc_cuda_rows.h (other rounding) */
} llama_gpu_weight;

/* Per-layer GPU weights; norms are uploaded so RMSNorm runs on the die. */
typedef struct {
    fc_buffer *attn_norm;   /* [n_embd] */
    llama_gpu_weight wq, wk, wv, wo;
    fc_buffer *ffn_norm;    /* [n_embd] */
    llama_gpu_weight w_gate, w_up, w_down;
    fc_buffer *q_norm;      /* [head_dim] (on-die arm) */
    fc_buffer *k_norm;      /* [head_dim] (on-die arm) */
    fc_buffer *bq, *bk, *bv;/* Qwen2 attention biases [q_rows] / [k_rows] (pn_llama_prefill_logits_cuda only) */
    fc_buffer *k_cache;     /* [n_kv_head][kv_cap][head_dim] fp32 (on-die arm) */
    fc_buffer *v_cache;
} llama_gpu_layer;

/* Batched-prefill scratch, sized for `rows` tokens. */
typedef struct {
    int rows;
    fc_buffer *x, *normed, *q, *k, *v, *attn, *proj, *gate, *up;
    fc_buffer *wf32;        /* one projection widened to f32 for the GEMM (largest weight) */
    fc_buffer *head_x, *head_y;   /* pn_llama_prefill_argmax_cuda: HEAD_ROWS normed rows, their logits */
    float *h_head;          /* those logits on the host */
    fc_buffer *eval_x, *eval_y;   /* pn_llama_prefill_logits_cuda: eval_rows normed rows, their logits */
    int eval_rows;
} llama_gpu_batch;

#define LLAMA_CUDA_KV_SETS_MAX 16   /* pn_llama_kv_sets' limit */

/* A state's device KV kept on the die while another state's is active (pn_llama_kv_sets): the
 * active one lives in pn_llama_gpu's own fields, so every kernel call reads those unchanged. */
typedef struct {
    void *gpu;              /* the pn_llama_gpu it belongs to */
    pn_llama_kv_cache *kv;  /* its owner; NULL = a free slot */
    fc_buffer **k, **v;     /* [n_layers]: the owner's k_cache / v_cache */
    int cap, valid, max;    /* its kv_cap, kv_valid, kv_max */
    fc_graph *graph;        /* the decode graph captured on these buffers (or NULL) */
    int graph_kv_cap;
    unsigned long used;     /* when it stopped being active: the oldest is handed back first */
} llama_gpu_kvset;

typedef struct {
    fc_cuda_ctx *ctx;
    int n_layers;
    llama_gpu_layer *layers;
    fc_buffer *output_norm; /* [n_embd] */
    llama_gpu_weight output;/* LM head */
    int n_embd;
    int n_vocab;
    int loaded;             /* 1 once every required weight is device-resident */
    int rows_only;          /* pn_llama_gpu_upload_rows: the layers only (hidden rows; no head, no logits) */
    int ctx_borrowed;       /* ctx is another part's on the same die: not freed with this */
    pn_llama_gpu_format format;
    /* Persistent per-token scratch. */
    fc_buffer *d_hidden;    /* [n_embd] running residual stream */
    fc_buffer *d_normed;    /* [n_embd] */
    fc_buffer *d_q;         /* [n_head*head_dim] */
    fc_buffer *d_k;         /* [n_kv_head*head_dim] */
    fc_buffer *d_v;         /* [n_kv_head*head_dim] */
    fc_buffer *d_attn;      /* [n_head*head_dim] attention output */
    fc_buffer *d_attn_proj; /* [n_embd] */
    fc_buffer *d_gate;      /* [n_ff] */
    fc_buffer *d_up;        /* [n_ff] */
    fc_buffer *d_ffn_out;   /* [n_embd] */
    fc_buffer *d_logits;    /* [n_vocab] */
    /* Host staging for the host arm's RoPE + attention round-trip. */
    float *h_q, *h_k, *h_v, *h_attn;
    float *h_embd;          /* [n_embd] an embedding row read on the die (qw->embd_row) */
    unsigned char *h_embd_raw; /* [n_embd * 2] its stored 16-bit values */
    int q_rows, k_rows, v_rows;

    /* ---- on-die arm ---- */
    int on_die;             /* attention runs on the die for this model */
    int head_dim, n_head, n_kv_head, n_ff;
    int kv_cap;             /* positions each device cache holds (0 = none yet) */
    pn_llama_kv_cache *kv_bound; /* the host cache whose sequence the device KV holds */
    int kv_valid;           /* positions [0, kv_valid) of it are on the device */
    int kv_max;             /* its max_seq: kv_cap grows up to this */
    int kv_sets;            /* states whose KV stays on the die (0/1: one, handed back on a switch) */
    llama_gpu_kvset *parked;/* [kv_sets - 1] the inactive ones */
    unsigned long kv_clock; /* counts switches (llama_gpu_kvset.used) */
    long kv_handbacks;      /* a sequence's rows copied back to its host ring for another's */
    fc_buffer *d_pos;       /* int32 [1]: the decode position (graph input) */
    fc_buffer *d_pos_multi; /* int32 [PN_LLAMA_MULTI_MAX]: each stacked step's position (llama_cuda_multi.c) */
    fc_buffer *m_scr, *l_scr, *acc_scr;   /* flash-decode split scratch */
    int kps, splits_cap;    /* decode split plan (fixed grid: graph-stable) */
    llama_gpu_batch batch;  /* prefill scratch (grown on demand) */
    float *h_rows;          /* host staging for prefill input rows */
    int h_rows_cap;
    /* decode graph */
    int graph_on;           /* PN_LLAMA_CUDA_GRAPH != 0 */
    fc_graph *graph;
    int graph_kv_cap;       /* kv_cap the graph was captured with */
    pn_graph_capture_tracker graph_track;
    int graph_logged;
    /* head rows (pn_llama_cuda_head_rows): the head's matvec and the logits over rows [head_row0, +head_n) */
    int head_row0, head_n;      /* head_n 0: every row */
    llama_gpu_weight head_sub;  /* those rows of output (bytes: an offset view of output.bytes) */
    struct llama_gpu_pair *pair;   /* two-row decode scratch (llama_cuda_pair.c), made on first use */
    long pair_steps;            /* two-row steps taken (pn_llama_forward_cuda_pair) */
} pn_llama_gpu;

/* The head the step runs: those rows of the tied head, or all of it. */
static inline const llama_gpu_weight *llama_cuda_head(const pn_llama_gpu *g)
{
    return g->head_n > 0 ? &g->head_sub : &g->output;
}

/* llama_cuda_weights.c */
int  llama_gpu_weight_upload(fc_cuda_ctx *ctx, llama_gpu_weight *g, const pn_qweight *w,
                             pn_llama_gpu_format fmt);
fc_buffer *llama_gpu_vec_upload(fc_cuda_ctx *ctx, const float *src, int n);
void llama_gpu_matvec(fc_cuda_ctx *ctx, const llama_gpu_weight *w, fc_buffer *x, fc_buffer *y,
                      float *x_host, float *y_host);
/* out[n][rows] = W x[n][cols]; 0, or -1 when the weight has no batched device kernel. */
int  llama_gpu_matvec_nx(fc_cuda_ctx *ctx, const llama_gpu_weight *w, fc_buffer *x,
                         fc_buffer *y, int n);
int  llama_gpu_weight_has_nx(const llama_gpu_weight *w);
/* Whether w's device rows are its dense values as stored (F32, F16, BF16): a row read back is exact. */
int  llama_gpu_weight_row_exact(const llama_gpu_weight *w);
/* Host row r of a dense (F32, F16, BF16) weight as f32 into out (cols floats). 0, or -1. */
int  llama_gpu_host_row_f32(const pn_qweight *w, int r, float *out);
/* Device row r of such a weight as f32 into out (cols floats); raw: cols * 2 bytes of scratch. 0, or -1. */
int  llama_gpu_weight_row_f32(const llama_gpu_weight *w, int r, unsigned char *raw, float *out);
pn_llama_gpu_format llama_gpu_format_from_env(void);

/* llama_cuda_attn.c */
int  llama_cuda_on_die_eligible(const pn_model *model, const pn_llama_gpu *g);
int  llama_cuda_on_die_setup(pn_model *model, pn_llama_gpu *g);
void llama_cuda_on_die_free(pn_llama_gpu *g);
/* Make the device KV hold state's positions [0, pos) with room for `need` positions.
 * 0, or -1 (the caller takes the host arm). */
int  llama_cuda_kv_bind(pn_model *model, pn_llama_gpu *g, pn_state *state, int need);
/* Hand the device KV back to its state's host tensors and stop using it. */
int  llama_cuda_kv_release(pn_model *model, pn_llama_gpu *g);
/* Keep up to n states' KV on the die (1..LLAMA_CUDA_KV_SETS_MAX); fewer hands the extra back. 0, or -1. */
int  llama_cuda_kv_sets(pn_llama_gpu *g, int n);
int  llama_cuda_kv_drop(pn_llama_gpu *g);
/* Every decode graph freed, the active one's and each parked set's (the next step captures again). */
void llama_cuda_graphs_drop(pn_llama_gpu *g);
/* The parked set holding kv's rows, or NULL. */
llama_gpu_kvset *llama_cuda_parked_of(pn_llama_gpu *g, const pn_llama_kv_cache *kv);
/* The set holding kv (active or parked) now has positions [0, valid) on the die. */
void llama_cuda_kv_mark_valid(pn_llama_gpu *g, pn_llama_kv_cache *kv, int valid);
/* d_pos_multi allocated (n <= PN_LLAMA_MULTI_MAX). 0, or -1. */
int  llama_cuda_multi_pos(pn_llama_gpu *g, int n);
/* The decode attention scale (the red build's wrong one included). */
float llama_cuda_decode_scale(int head_dim);

/* llama_cuda_pair.c */
typedef struct llama_gpu_pair llama_gpu_pair;
void llama_cuda_pair_free(pn_llama_gpu *g);
/* One decode step on the die (embedding already in d_hidden, pos in d_pos): every layer,
 * the final norm and the LM head into d_logits. Async; no host sync inside. */
void llama_cuda_decode_step(pn_model *model, pn_llama_gpu *g);
/* The decode step through the CUDA graph when it can (capture or replay), else direct. */
void llama_cuda_decode_step_graph(pn_model *model, pn_llama_gpu *g, int pos);

/* llama_cuda_prefill.c (pn_llama_prefill_cuda is declared in llama.h) */
void llama_cuda_batch_free(llama_gpu_batch *b);
/* Prefill scratch (and h_rows) for `rows` rows. 0, or -1. */
int  llama_cuda_batch_reserve(pn_llama_gpu *g, int rows);
/* The row-invariant prefill is on (gemm_rows loaded, PN_LLAMA_CUDA_PREFILL_ROWS not 0). */
int  llama_cuda_rows_mode(const pn_llama_gpu *g);
/* Rows per prefill chunk (PN_LLAMA_CUDA_PREFILL_CHUNK, default 256). */
int  llama_cuda_prefill_chunk(void);
/* Prompt rows [i0, i0 + n) (token embeddings, or the override rows) into host h_rows from row `at`. */
void llama_cuda_stage_rows(pn_model *model, pn_llama_gpu *g, const uint32_t *tokens, const float *const *embd_rows,
                           int i0, int n, int at);
/* Rows rows[0, n) of batch.normed through the LM head: am[k] gets row k's argmax, or lg[k] (when set) its logits
 * (row-invariant mode: the argmax rows by the row-invariant GEMM). 0, or -1. */
int  llama_cuda_head_rows(pn_llama_gpu *g, const int *rows, int n, int **am, float **lg);
int  llama_cuda_head_rows_until(pn_llama_gpu *g, const int *rows, int n, int **am, float **lg, const int *seq,
                                const int *idx, const int *const *expect, const int *n_expect, int *missed);
/* Layers a stacked call holds KV pointers for (llama_cuda_multi.c). */
#define LLAMA_CUDA_MULTI_LAYERS 64

/* llama_forward_cuda.c */
tm_tensor *llama_cuda_logits_out(pn_llama_gpu *g);
/* Token's embedding row on the host (valid until the next call). */
const float *llama_cuda_embd_of(pn_model *model, pn_llama_gpu *g, uint32_t token);
/* state->hidden_out (when set) <- the final-normed row; after llama_cuda_logits_out. */
void llama_cuda_hidden_out(pn_llama_gpu *g, const pn_state *state);

#endif /* USE_CUDA */
#endif /* PN_LLAMA_CUDA_INTERNAL_H */
