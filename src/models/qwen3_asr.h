/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr.h
 * @brief  Qwen3-ASR (audio encoder + Qwen3 dense decoder) shared core: hyper-parameters, weights, the op table the
 *         encoder runs on (one C reference backend, one CUDA backend; the orchestration code never branches on the
 *         backend), and the decoder interface (prefill rows with audio embeddings, decode step, reset).
 *
 * Buffers are pn_asr_buf handles: a host pointer on the CPU backend, a device pointer on CUDA. Every op works on
 * f32 activations; weights carry their storage type (BF16 as converted, or F16 / F32 / Q8_0 made at load by the
 * profile). Matrix weights are row-major [out][in] like the checkpoint (conv weights [out][in * 3 * 3]).
 *
 * @status Interface; the CPU backend and the encoder land with it.
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN3_ASR_H
#define PN_QWEN3_ASR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PN_ASR_MAX_ENC_LAYERS 32
#define PN_ASR_CHUNK_TOKENS 13   /* encoder tokens per full 100-frame chunk */

/** Encoder / front-end / prompt hyper-parameters (GGUF qwen3asr.audio.* and qwen3asr.token.*). */
typedef struct {
    int sample_rate, n_fft, hop, n_mels;
    int chunk_frames;          /* 100: mel frames per conv chunk */
    int window_frames;         /* 800: frames per attention window (window_frames / chunk_frames chunks) */
    int conv_ch;               /* 480 */
    int d_model, n_layer, n_head, ffn, out_dim, max_source_positions;
    float ln_eps;              /* 1e-5 (PyTorch LayerNorm default) */
    uint32_t tok_audio_start, tok_audio_end, tok_audio_pad, tok_asr_text, tok_im_start, tok_im_end;
    uint32_t tok_stop[2];
} pn_asr_hparams;

/** A device- or host-side f32 buffer of `n` floats. */
typedef struct {
    void *p;
    size_t n;
} pn_asr_buf;

typedef enum {
    PN_ASR_W_F32 = 0,
    PN_ASR_W_BF16,
    PN_ASR_W_F16,
    PN_ASR_W_Q8_0,
} pn_asr_wtype;

/** A matrix weight [rows = out][cols = in]: host bytes and, once a backend uploaded it, its device copy. */
typedef struct {
    const void *host;
    void *dev;
    pn_asr_wtype type;
    int rows, cols;
} pn_asr_weight;

typedef struct {
    pn_asr_buf ln1_g, ln1_b, ln2_g, ln2_b;   /* self_attn_layer_norm, final_layer_norm */
    pn_asr_weight wq, wk, wv, wo, w1, w2;
    pn_asr_buf bq, bk, bv, bo, b1, b2;
} pn_asr_enc_layer;

/** The audio tower. */
typedef struct pn_asr_encoder_weights {
    pn_asr_weight conv[3];        /* [480][c_in * 9] */
    pn_asr_buf conv_b[3];
    pn_asr_weight conv_out;       /* [1024][7680], no bias */
    pn_asr_enc_layer layer[PN_ASR_MAX_ENC_LAYERS];
    pn_asr_buf ln_post_g, ln_post_b;
    pn_asr_weight proj1, proj2;
    pn_asr_buf proj1_b, proj2_b;
} pn_asr_encoder_weights;

/**
 * The encoder's op table. Every op returns 0 or -1; shapes are in elements; `rows` = tokens. Each op has a C
 * reference with a fixed reduction order (qwen3_asr_ops_cpu.c), which a backend matches bit for bit or within a
 * named ULP bound.
 */
typedef struct pn_asr_ops {
    const char *name;   /* "cpu", "cuda" */
    void *ctx;
    int (*alloc)(void *ctx, pn_asr_buf *b, size_t n);
    void (*release)(void *ctx, pn_asr_buf *b);
    int (*upload)(void *ctx, pn_asr_buf *dst, const float *src, size_t n);
    int (*download)(void *ctx, float *dst, const pn_asr_buf *src, size_t n);
    int (*upload_weight)(void *ctx, pn_asr_weight *w);   /* sets w->dev (no-op on the CPU) */
    /* y[r][o] = sum_i W[o][i] x[r][i] + b[o] (b may be NULL) */
    int (*gemm_bias)(void *ctx, pn_asr_buf *y, const pn_asr_buf *x, const pn_asr_weight *w, const pn_asr_buf *b,
                     int rows);
    /* y = (x - mean) / sqrt(var + eps) * g + b per row of d */
    int (*layer_norm_bias)(void *ctx, pn_asr_buf *y, const pn_asr_buf *x, const pn_asr_buf *g, const pn_asr_buf *b,
                           int rows, int d, float eps);
    int (*gelu_erf)(void *ctx, pn_asr_buf *x, size_t n);              /* in place, 0.5 x (1 + erf(x / sqrt 2)) */
    int (*add)(void *ctx, pn_asr_buf *y, const pn_asr_buf *a, size_t n); /* y += a */
    /* The conv stem on n chunks: mel = n zero-padded chunks [n_mels][chunk_frames] (chunk-major), y = [n * 13][d_model]
     * chunk-major rows = 3 x (conv 3x3 stride 2 pad 1 + bias + GELU) then conv_out over the (channel, freq) flatten
     * index c * f3 + f. The layout inside is the backend's. */
    int (*stem)(void *ctx, pn_asr_buf *y, const pn_asr_buf *mel, const struct pn_asr_encoder_weights *w, int n,
                int n_mels, int chunk_frames);
    /* Bidirectional attention of n_tok tokens within windows: win[k] .. win[k + 1] (n_win windows, win[n_win] =
     * n_tok). q / k / v / out are [n_tok][n_head * head_dim]; scale 1 / sqrt(head_dim). */
    int (*attn_window_bidir)(void *ctx, pn_asr_buf *out, const pn_asr_buf *q, const pn_asr_buf *k,
                             const pn_asr_buf *v, int n_tok, int n_head, int head_dim, const int *win, int n_win);
    /* x[t][c] += pe[p][c], p = t - chunk_start[k] (positions restart every chunk); pe[p] = [sin(p * f_i) | cos(p * f_i)],
     * f_i = exp(-ln(10000) * i / (d / 2 - 1)), i < d / 2 (the reference SinusoidsPositionEmbedding) */
    int (*sinusoid_pe_add)(void *ctx, pn_asr_buf *x, int n_tok, int d, const int *chunk_start, int n_chunks);
    /* 1: every op gives a row (a window, for the attention) the bits it gets in any other call, so windows of
     * several clips may share the layers' calls (pn_asr_encode_multi). */
    int rows_invariant;
} pn_asr_ops;

/** The C reference backend (host buffers). */
const pn_asr_ops *pn_asr_ops_cpu(void);

/** The fast CPU backend (USE_BLAS: cblas GEMMs and stem; else the reference), qwen3_asr_ops_blas.c. */
const pn_asr_ops *pn_asr_ops_cpu_fast(void);

/** The host backend a CPU load uses: the fast one, or the reference when PN_ASR_REF=1 (the oracle for parity runs). */
const pn_asr_ops *pn_asr_ops_host(void);

/** Rows r0 .. r0 + n - 1 of a weight as f32 into dst[n][cols] (any stored type). */
void pn_asr_cpu_weight_rows(const pn_asr_weight *w, int r0, int n, float *dst);

/** The reference stem layer (tests): x [n][c_in][h][w] -> y [n][c_out][(h + 1) / 2][(w + 1) / 2] + bias + GELU. */
int pn_asr_cpu_conv3x3s2_gelu(pn_asr_buf *y, const pn_asr_buf *x, const pn_asr_weight *w, const pn_asr_buf *b, int n,
                              int c_in, int h, int w_in);

/**
 * The decoder the ASR core drives: the Qwen3 dense LM with embedding-override rows. Backed by the CPU path
 * (llama.c) or the on-die path. Every call returns 0, or -1 with the reason logged.
 */
typedef struct pn_asr_decoder {
    void *ctx;
    int n_vocab, d_model;
    /* Forget every position (the next prefill starts at 0). */
    int (*reset)(void *ctx);
    /* Append n prompt positions: row r is tokens[r]'s embedding, or, when use_embd[r], the next row of embd (packed:
     * the k-th flagged row is embd[k * d_model ..]; embd and use_embd may be NULL: tokens only). Writes the logits
     * after the last row (n_vocab floats) and, when hidden_out is not NULL, the last row's final-normed hidden
     * state (d_model floats, the LM head's input). */
    int (*prefill)(void *ctx, const uint32_t *tokens, const float *embd, const unsigned char *use_embd, int n,
                   float *logits, float *hidden_out);
    /* Append one token; its logits out and, when hidden_out is not NULL, its final-normed hidden state. */
    int (*step)(void *ctx, uint32_t token, float *logits, float *hidden_out);
    /* Append n rows (as prefill: embd and use_embd may be NULL) in one batched pass; argmax[i - from] = the greedy
     * token after row i for i in [from, n). With expect (n_expect of them; NULL: none) only the leading run of
     * argmax[0, n_expect) equal to expect is wanted: after the first that differs, the rest of [0, n_expect) may be
     * -1 (pn_llama_prefill_argmax_until). 0, or -1 (NULL or -1: none; the caller rewinds state->pos and steps). */
    int (*verify)(void *ctx, const uint32_t *tokens, const float *embd, const unsigned char *use_embd, int n,
                  int from, const int *expect, int n_expect, int *argmax);
} pn_asr_decoder;

struct pn_model;
struct pn_state;
struct pn_llama_seq;

/**
 * A thread's device hook (pn_asr_set_device_hook): while one is set, the ASR core on that thread hands its
 * decoder's prefill, step and verify to rows() (a pn_llama_seq each, pn_llama_rows_multi's contract) and runs its
 * other device work (the encoder, a state reset) through exclusive(fn, arg), which returns fn(arg). A caller that
 * stacks several threads' passes (the serve's pass rounds) runs their rows in one forward. NULL: direct calls.
 */
typedef struct pn_asr_encode_call {
    const pn_asr_ops *ops;
    const pn_asr_hparams *hp;
    const struct pn_asr_encoder_weights *w;
    const float *mel;
    int n_frames;
    float *out;
    int *n_tok;
} pn_asr_encode_call;

typedef struct pn_asr_device_hook {
    void *ctx;
    int (*rows)(void *ctx, struct pn_llama_seq *seq);
    int (*exclusive)(void *ctx, int (*fn)(void *), void *arg);
    int (*encode)(void *ctx, pn_asr_encode_call *call);   /* NULL: the encoder through exclusive() */
} pn_asr_device_hook;

/** This thread's hook (NULL clears it). The hook must outlive its use. */
void pn_asr_set_device_hook(const pn_asr_device_hook *h);
/** This thread's hook, or NULL. */
const pn_asr_device_hook *pn_asr_device_hook_get(void);
/** fn(arg) through this thread's hook, or directly without one. */
int pn_asr_device_run(int (*fn)(void *), void *arg);
/** pn_asr_encode through this thread's device hook (the mel and the rest of the host work stay on the thread). */
int pn_asr_encode_dev(const pn_asr_ops *ops, const pn_asr_hparams *hp, const struct pn_asr_encoder_weights *w,
                      const float *mel, int n_frames, float *out, int *n_tok);
/** Several clips' pn_asr_encode in one pass through the layers: each clip's windows stemmed alone, then every
 * window of every clip through the layers' calls at once. With ops->rows_invariant each out[i] is clip i's
 * pn_asr_encode bit for bit; without it the clips run one at a time. 0, or -1. */
int pn_asr_encode_multi(const pn_asr_ops *ops, const pn_asr_hparams *hp, const struct pn_asr_encoder_weights *w,
                        const float *const *mel, const int *n_frames, int n, float *const *out, int *n_tok);
/** Seconds this thread spent in pn_asr_encode_dev (waits included) since the last call (the trace). */
double pn_asr_encode_dev_take(void);

/**
 * The CPU decoder on a loaded dense Qwen3 / Llama model and a state of it (both stay the caller's and must outlive
 * the decoder): the batched prefill, per token when the model is outside it, then the model's forward per step.
 * 0, or -1 (also for a Qwen3 model on the all-F32 llama path, which has no q/k norm). Free with
 * pn_asr_decoder_close.
 *
 * Thread-safe: no (one caller per state)  Reentrant: no  Signal-safe: no
 */
int pn_asr_decoder_cpu(pn_asr_decoder *d, struct pn_model *model, struct pn_state *state);
void pn_asr_decoder_close(pn_asr_decoder *d);

/**
 * Run the encoder on a log-mel [n_mels][n_frames] (host). `out` (host) receives n_tok x out_dim floats, where
 * n_tok follows the reference: 13 per full chunk, a tail chunk by its valid frames. 0, or -1.
 */
int pn_asr_encode(const pn_asr_ops *ops, const pn_asr_hparams *hp, const pn_asr_encoder_weights *w,
                  const float *mel, int n_frames, float *out, int *n_tok);

/** Starts of the pieces a long clip is cut into (the reference split_audio_into_chunks: near every max_sec, at
 * the quietest 100 ms within 5 s of the cut, its quietest sample). Returns the count (at most cap). */
size_t pn_asr_split_points(const float *x, size_t n, int sr, double max_sec, size_t *starts, size_t cap);

/** Encoder tokens for n_frames mel frames (the reference _get_feat_extract_output_lengths). */
int pn_asr_encoder_tokens(int n_frames);

#ifdef __cplusplus
}
#endif

#endif /* PN_QWEN3_ASR_H */
