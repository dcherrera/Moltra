/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file llama_cuda_prefill.c
 * @brief Batched prompt prefill on the die for the single-die CUDA dense forward (the
 *        on-die arm): pn_llama_prefill routes here.
 * @status complete
 * @issues None
 * @todo None
 *
 * A chunk of n rows at positions pos0 .. pos0+n-1 (each row a token's embedding, or the
 * caller's embedding-override row, e.g. audio or image features) runs every layer at once:
 * batched RMSNorm, batched q/k/v matvecs, per-head q/k RMSNorm, batched NEOX RoPE, KV
 * append, causal flash prefill, batched o projection, residual, batched SwiGLU FFN. Only
 * the last row goes through the final norm and the LM head. Chunks of
 * PN_LLAMA_CUDA_PREFILL_CHUNK rows (default 256) bound the scratch.
 *
 * Projections: a chunk of at least PN_LLAMA_CUDA_PREFILL_GEMM rows (default 8; 0 = never) runs
 * each F32 or BF16 weight through cuBLAS SGEMM, a BF16 one widened to f32 first (bit-exact,
 * fc_widen_bf16) into one scratch the size of the largest projection. The batched matvec reads
 * the weight once per 4 rows, the GEMM once per chunk. cuBLAS sums in its own order, so the
 * GEMM's rows are not bit-identical to the matvec's (G1c gates the model on it). Other types,
 * shorter chunks, and a PTX header without fc_widen_bf16 keep the batched matvec.
 *
 * Row-invariant mode (the default when the die has Foundry's gemm_rows kernels; PN_LLAMA_CUDA_PREFILL_ROWS=0 off):
 * every chunk runs its F32 / BF16 projections through fc_gemm_nt (the weight read as stored, no
 * widen pass) and, at head_dim 128, its attention through fc_attn_prefill_qt (QT query rows a block). Each output
 * row is then a function of that row's inputs alone, whatever else shares the chunk: the rows of several sequences
 * can share one launch and keep each sequence's bits.
 */
#include "llama_cuda_internal.h"

#ifdef USE_CUDA

#include "cuda/fc_cuda_encoder.h"
#include "llama_cuda_prof.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LLAMA_CUDA_PREFILL_CHUNK 256
#define LLAMA_CUDA_PREFILL_GEMM 8
#if defined(PN_LLAMA_CUDA_RED) && PN_LLAMA_CUDA_RED == 2   /* red: prefill RoPE one position off */
#define LLAMA_CUDA_ROPE_POS0(p) ((p) + 1)
#else
#define LLAMA_CUDA_ROPE_POS0(p) (p)
#endif
#if defined(PN_LLAMA_CUDA_RED) && PN_LLAMA_CUDA_RED == 6   /* red: prefill attention scale wrong */
#define LLAMA_CUDA_PREFILL_SCALE(hd) (1.0f / sqrtf((float)(hd) * 1.5f))
#else
#define LLAMA_CUDA_PREFILL_SCALE(hd) (1.0f / sqrtf((float)(hd)))
#endif

int llama_cuda_prefill_chunk(void)
{
    const char *v = getenv("PN_LLAMA_CUDA_PREFILL_CHUNK");
    int n = v ? atoi(v) : LLAMA_CUDA_PREFILL_CHUNK;
    return n > 0 ? n : LLAMA_CUDA_PREFILL_CHUNK;
}

/* Rows at or above which a chunk's projections take the GEMM (0: never). */
static int prefill_gemm_rows(void)
{
    const char *v = getenv("PN_LLAMA_CUDA_PREFILL_GEMM");
    int n = v ? atoi(v) : LLAMA_CUDA_PREFILL_GEMM;
    return n >= 0 ? n : LLAMA_CUDA_PREFILL_GEMM;
}

/* Row-invariant mode (the file comment): on when the kernels are there, unless PN_LLAMA_CUDA_PREFILL_ROWS=0. */
int llama_cuda_rows_mode(const pn_llama_gpu *g)
{
    const char *v = getenv("PN_LLAMA_CUDA_PREFILL_ROWS");
    return (!v || v[0] != '0') && fc_gemm_rows_available_ctx(g->ctx);
}

static int gemm_takes(const llama_gpu_weight *w)
{
    return w->bytes && ((w->type == GGUF_QUANT_F32 && w->row_stride == w->cols * 4) ||
                        w->type == GGUF_QUANT_BF16);
}

/* y[n][rows] = x[n][cols] . W^T for one projection: SGEMM when `gemm` (the chunk is long enough,
 * the scratch and the widen kernel are there) and the weight takes it, else the batched matvec. */
static void proj(pn_llama_gpu *g, int gemm, const llama_gpu_weight *w, fc_buffer *x, fc_buffer *y,
                 int n)
{
    if (gemm == 2 && gemm_takes(w) &&
        fc_gemm_nt_ctx(g->ctx, x, w->bytes, y, n, w->rows, w->cols, w->row_stride, w->type == GGUF_QUANT_BF16) == 0)
        return;
    fc_buffer *wf = w->type == GGUF_QUANT_F32 ? w->bytes : g->batch.wf32;
    if (gemm && gemm_takes(w) &&
        (w->type == GGUF_QUANT_F32 || fc_widen_bf16_ctx(g->ctx, w->bytes, wf, w->rows, w->cols, w->row_stride) == 0) &&
        fc_sgemm_nt_ctx(g->ctx, x, wf, y, n, w->rows, w->cols) == 0)
        return;
    llama_gpu_matvec_nx(g->ctx, w, x, y, n);
}

/* The widen scratch for the largest BF16 projection, once. 1 when the GEMM can run. */
static int gemm_ready(pn_llama_gpu *g)
{
    if (g->batch.wf32)
        return 1;
    if (!fc_widen_bf16_available_ctx(g->ctx))
        return 0;
    size_t most = 0;
    for (int i = 0; i < g->n_layers; i++) {
        const llama_gpu_layer *d = &g->layers[i];
        const llama_gpu_weight *ws[] = { &d->wq, &d->wk, &d->wv, &d->wo, &d->w_gate, &d->w_up, &d->w_down };
        for (int j = 0; j < 7; j++)
            if (ws[j]->type == GGUF_QUANT_BF16 && (size_t)ws[j]->rows * ws[j]->cols > most)
                most = (size_t)ws[j]->rows * ws[j]->cols;
    }
    if (most == 0)
        return 1;   /* F32 weights only: no scratch */
    g->batch.wf32 = fc_buffer_alloc_ctx(g->ctx, most * sizeof(float));
    return g->batch.wf32 != NULL;
}

void llama_cuda_batch_free(llama_gpu_batch *b)
{
    fc_buffer *all[] = { b->x, b->normed, b->q, b->k, b->v, b->attn, b->proj, b->gate, b->up, b->wf32, b->head_x,
                         b->head_y, b->eval_x, b->eval_y };
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++)
        fc_buffer_free(all[i]);
    free(b->h_head);
    memset(b, 0, sizeof *b);
}

/* Scratch for `rows` rows (kept, grown on demand). */
int llama_cuda_batch_reserve(pn_llama_gpu *g, int rows)
{
    llama_gpu_batch *b = &g->batch;
    if (b->rows >= rows)
        return 0;
    llama_cuda_batch_free(b);
    size_t r = (size_t)rows * sizeof(float);
    b->x = fc_buffer_alloc_ctx(g->ctx, r * g->n_embd);
    b->normed = fc_buffer_alloc_ctx(g->ctx, r * g->n_embd);
    b->q = fc_buffer_alloc_ctx(g->ctx, r * g->q_rows);
    b->k = fc_buffer_alloc_ctx(g->ctx, r * g->k_rows);
    b->v = fc_buffer_alloc_ctx(g->ctx, r * g->v_rows);
    b->attn = fc_buffer_alloc_ctx(g->ctx, r * g->q_rows);
    b->proj = fc_buffer_alloc_ctx(g->ctx, r * g->n_embd);
    b->gate = fc_buffer_alloc_ctx(g->ctx, r * g->n_ff);
    b->up = fc_buffer_alloc_ctx(g->ctx, r * g->n_ff);
    if (!b->x || !b->normed || !b->q || !b->k || !b->v || !b->attn || !b->proj || !b->gate || !b->up) {
        llama_cuda_batch_free(b);
        return -1;
    }
    b->rows = rows;
    if (g->h_rows_cap < rows) {
        free(g->h_rows);
        g->h_rows = malloc(r * g->n_embd);
        g->h_rows_cap = g->h_rows ? rows : 0;
    }
    return g->h_rows ? 0 : -1;
}

/* How a chunk of n rows runs its projections: 2 row-invariant, 1 widen + SGEMM, 0 the batched matvec. */
static int chunk_mode(pn_llama_gpu *g, int n, int gemm_rows)
{
    if (llama_cuda_rows_mode(g))
        return 2;
    return gemm_rows > 0 && n >= gemm_rows && gemm_ready(g);
}

/* Every projection has a batched device kernel. */
static int all_have_nx(const pn_llama_gpu *g)
{
    for (int i = 0; i < g->n_layers; i++) {
        const llama_gpu_layer *d = &g->layers[i];
        if (!llama_gpu_weight_has_nx(&d->wq) || !llama_gpu_weight_has_nx(&d->wk) ||
            !llama_gpu_weight_has_nx(&d->wv) || !llama_gpu_weight_has_nx(&d->wo) ||
            !llama_gpu_weight_has_nx(&d->w_gate) || !llama_gpu_weight_has_nx(&d->w_up) ||
            !llama_gpu_weight_has_nx(&d->w_down))
            return 0;
    }
    return 1;
}

/* One layer over n rows at pos0 (gemm: 1 the projections take the widen + SGEMM, 2 the row-invariant mode). 0, or
 * -1 when flash prefill refused the shape. */
static int prefill_layer(pn_model *model, pn_llama_gpu *g, int layer, int pos0, int n, int gemm)
{
    const pn_config *cfg = &model->config;
    llama_gpu_layer *d = &g->layers[layer];
    llama_gpu_batch *b = &g->batch;
    fc_cuda_ctx *ctx = g->ctx;
    float eps = cfg->rms_norm_eps;

    fc_rms_norm_nx_ctx(ctx, b->x, d->attn_norm, b->normed, g->n_embd, eps, n);
    pn_cuda_prof_mark(ctx, PF_NORM);
    proj(g, gemm, &d->wq, b->normed, b->q, n);
    proj(g, gemm, &d->wk, b->normed, b->k, n);
    proj(g, gemm, &d->wv, b->normed, b->v, n);
    if (d->bq)   /* Qwen2's attention biases (only the logits prefill uploads them) */
        fc_bias_add_nx_ctx(ctx, b->q, d->bq, n, g->q_rows, 1);
    if (d->bk)
        fc_bias_add_nx_ctx(ctx, b->k, d->bk, n, g->k_rows, 1);
    if (d->bv)
        fc_bias_add_nx_ctx(ctx, b->v, d->bv, n, g->v_rows, 1);
    pn_cuda_prof_mark(ctx, PF_QKV);
    if (d->q_norm)
        fc_qk_rms_norm_ctx(ctx, b->q, d->q_norm, n * g->n_head, g->head_dim, eps);
    if (d->k_norm)
        fc_qk_rms_norm_ctx(ctx, b->k, d->k_norm, n * g->n_kv_head, g->head_dim, eps);
    int rope_pos0 = LLAMA_CUDA_ROPE_POS0(pos0);
    fc_rope_neox_partial_nx_ctx(ctx, b->q, g->n_head, g->head_dim, cfg->rope_dim, rope_pos0,
                                cfg->rope_theta, n);
    fc_rope_neox_partial_nx_ctx(ctx, b->k, g->n_kv_head, g->head_dim, cfg->rope_dim, rope_pos0,
                                cfg->rope_theta, n);
    pn_cuda_prof_mark(ctx, PF_QKROPE);
    fc_attn_kv_append_ctx(ctx, b->k, b->v, d->k_cache, d->v_cache, g->n_kv_head, g->head_dim,
                          g->kv_cap, pos0, n);
    pn_cuda_prof_mark(ctx, PF_KVAPP);
    if ((gemm != 2 || fc_attn_prefill_qt_ctx(ctx, b->q, d->k_cache, d->v_cache, b->attn, g->n_head, g->n_kv_head,
                                             g->head_dim, g->kv_cap, pos0, n,
                                             LLAMA_CUDA_PREFILL_SCALE(g->head_dim)) != 0) &&
        fc_attn_flash_prefill_ctx(ctx, b->q, d->k_cache, d->v_cache, b->attn, g->n_head,
                                  g->n_kv_head, g->head_dim, g->kv_cap, pos0, n, 0, 0,
                                  LLAMA_CUDA_PREFILL_SCALE(g->head_dim)) != 0)
        return -1;
    pn_cuda_prof_mark(ctx, PF_ATTN);
    proj(g, gemm, &d->wo, b->attn, b->proj, n);
    pn_cuda_prof_mark(ctx, PF_O);
    fc_add_ctx(ctx, b->x, b->proj, b->x, n * g->n_embd);
    pn_cuda_prof_mark(ctx, PF_ADD);

    fc_rms_norm_nx_ctx(ctx, b->x, d->ffn_norm, b->normed, g->n_embd, eps, n);
    pn_cuda_prof_mark(ctx, PF_NORM);
    proj(g, gemm, &d->w_gate, b->normed, b->gate, n);
    proj(g, gemm, &d->w_up, b->normed, b->up, n);
    pn_cuda_prof_mark(ctx, PF_GATEUP);
    fc_moe_silu_mul_ctx(ctx, b->gate, b->up, b->gate, n * g->n_ff);
    pn_cuda_prof_mark(ctx, PF_SILU);
    proj(g, gemm, &d->w_down, b->gate, b->proj, n);
    pn_cuda_prof_mark(ctx, PF_DOWN);
    fc_add_ctx(ctx, b->x, b->proj, b->x, n * g->n_embd);
    pn_cuda_prof_mark(ctx, PF_ADD);
    return 0;
}

void llama_cuda_stage_rows(pn_model *model, pn_llama_gpu *g, const uint32_t *tokens, const float *const *embd_rows,
                           int i0, int n, int at)
{
    const pn_llama_qweights *qw = (const pn_llama_qweights *)model->weights;
    size_t row = (size_t)g->n_embd * sizeof(float);
    for (int i = 0; i < n; i++) {
        float *dst = g->h_rows + (size_t)(at + i) * g->n_embd;
        if (embd_rows && embd_rows[i0 + i])
            memcpy(dst, embd_rows[i0 + i], row);
        else
            pn_llama_embd_row(qw, tokens[i0 + i], dst);
    }
}

/* Rows [i0, i0+n) of the prompt into the batch input. */
static void stage_rows(pn_model *model, pn_llama_gpu *g, const uint32_t *tokens,
                       const float *const *embd_rows, int i0, int n)
{
    pn_cuda_prof_begin(g->ctx);
    llama_cuda_stage_rows(model, g, tokens, embd_rows, i0, n, 0);
    fc_buffer_from_cpu_n(g->batch.x, g->h_rows, (size_t)n * g->n_embd * sizeof(float));
    pn_cuda_prof_mark(g->ctx, PF_STAGE);
}

tm_tensor *pn_llama_prefill_cuda(pn_model *model, const uint32_t *tokens,
                                 const float *const *embd_rows, int n_tokens, pn_state *state)
{
    pn_llama_gpu *g = (pn_llama_gpu *)model->gpu;
    if (!g || !g->on_die || g->rows_only || n_tokens <= 0 || !all_have_nx(g))
        return NULL;
    if (n_tokens == 1) {   /* one row: the decode step (one captured graph) does it in far fewer launches */
        const float *had = state->embd_override;
        state->embd_override = embd_rows && embd_rows[0] ? embd_rows[0] : NULL;
        tm_tensor *t = pn_llama_forward_cuda(model, tokens[0], state);
        state->embd_override = had;
        return t;
    }
    int chunk = llama_cuda_prefill_chunk(), gemm_rows = prefill_gemm_rows(), pos0 = state->pos;
    if (chunk > n_tokens)
        chunk = n_tokens;
    if (llama_cuda_batch_reserve(g, chunk) != 0 ||
        llama_cuda_kv_bind(model, g, state, pos0 + n_tokens) != 0)
        return NULL;
    for (int i0 = 0; i0 < n_tokens; i0 += chunk) {
        int n = n_tokens - i0 < chunk ? n_tokens - i0 : chunk;
        stage_rows(model, g, tokens, embd_rows, i0, n);
        int gemm = chunk_mode(g, n, gemm_rows);
        for (int layer = 0; layer < g->n_layers; layer++)
            if (prefill_layer(model, g, layer, pos0 + i0, n, gemm) != 0) {
                fprintf(stderr, "llama: flash prefill refused (pos %d, %d rows)\n", pos0 + i0, n);
                return NULL;   /* device rows past kv_valid are unused; state unchanged */
            }
        g->kv_valid = pos0 + i0 + n;
        if (i0 + n == n_tokens)   /* the last row: final norm + LM head */
            fc_buffer_copy_d2d_ctx(g->ctx, g->d_hidden, 0, g->batch.x,
                                   (size_t)(n - 1) * g->n_embd * sizeof(float),
                                   (size_t)g->n_embd * sizeof(float));
    }
    fc_rms_norm_ctx(g->ctx, g->d_hidden, g->output_norm, g->d_normed, g->n_embd,
                    model->config.rms_norm_eps);
    llama_gpu_matvec(g->ctx, llama_cuda_head(g), g->d_normed, g->d_logits, g->h_q, g->h_q);
    state->pos = pos0 + n_tokens;
    tm_tensor *logits = llama_cuda_logits_out(g);
    pn_cuda_prof_mark(g->ctx, PF_HEAD);
    if (logits)
        llama_cuda_hidden_out(g, state);
    return logits;
}

#if defined(PN_LLAMA_CUDA_RED) && PN_LLAMA_CUDA_RED == 7   /* red: the exit layer ignored (every layer runs) */
#define LLAMA_CUDA_EXIT(n, all) (all)
#else
#define LLAMA_CUDA_EXIT(n, all) ((n) > 0 && (n) < (all) ? (n) : (all))
#endif
#if defined(PN_LLAMA_CUDA_RED) && PN_LLAMA_CUDA_RED == 8   /* red: every chunk's rows written at row 0 */
#define LLAMA_CUDA_ROWS_AT(i0) 0
#else
#define LLAMA_CUDA_ROWS_AT(i0) (i0)
#endif

int pn_llama_hidden_rows_cuda(pn_model *model, const uint32_t *tokens, int n_tokens, int n_layers,
                              pn_state *state, float *out_rows)
{
    pn_llama_gpu *g = model ? (pn_llama_gpu *)model->gpu : NULL;
    if (!g || !g->loaded || !g->on_die || !state || !tokens || !out_rows || n_tokens <= 0 || !all_have_nx(g))
        return -1;
    int layers = LLAMA_CUDA_EXIT(n_layers, g->n_layers);
    int chunk = llama_cuda_prefill_chunk(), gemm_rows = prefill_gemm_rows(), pos0 = state->pos;
    if (chunk > n_tokens)
        chunk = n_tokens;
    if (llama_cuda_batch_reserve(g, chunk) != 0 || llama_cuda_kv_bind(model, g, state, pos0 + n_tokens) != 0)
        return -1;
    const size_t row = (size_t)g->n_embd * sizeof(float);
    for (int i0 = 0; i0 < n_tokens; i0 += chunk) {
        int n = n_tokens - i0 < chunk ? n_tokens - i0 : chunk;
        stage_rows(model, g, tokens, NULL, i0, n);
        int gemm = chunk_mode(g, n, gemm_rows);
        for (int layer = 0; layer < layers; layer++)
            if (prefill_layer(model, g, layer, pos0 + i0, n, gemm) != 0) {
                fprintf(stderr, "llama: flash prefill refused (pos %d, %d rows)\n", pos0 + i0, n);
                return -1;
            }
        g->kv_valid = pos0 + i0 + n;   /* layers past the exit hold no rows for these positions (as the CPU) */
        fc_buffer_to_cpu_n(g->batch.x, out_rows + (size_t)LLAMA_CUDA_ROWS_AT(i0) * g->n_embd, (size_t)n * row);
    }
    state->pos = pos0 + n_tokens;
    return 0;
}

#define HEAD_ROWS 64   /* rows per LM-head batch in pn_llama_prefill_argmax_cuda: one whole GEMM row tile */

/* The head scratch: HEAD_ROWS normed rows, their logits on the die and on the host. 0, or -1. */
static int head_scratch(pn_llama_gpu *g)
{
    llama_gpu_batch *b = &g->batch;
    size_t row = (size_t)g->n_embd * sizeof(float), vrow = (size_t)g->n_vocab * sizeof(float);
    if (b->head_x && b->head_y && b->h_head)
        return 0;
    fc_buffer_free(b->head_x);
    fc_buffer_free(b->head_y);
    free(b->h_head);
    b->head_x = fc_buffer_alloc_ctx(g->ctx, HEAD_ROWS * row);
    b->head_y = fc_buffer_alloc_ctx(g->ctx, HEAD_ROWS * vrow);
    b->h_head = malloc(HEAD_ROWS * vrow);
    return b->head_x && b->head_y && b->h_head ? 0 : -1;
}

/* The first largest logit of a host row (the one argmax over the row picks). */
static int host_argmax(const float *v, int n)
{
    int best = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[best])
            best = i;
    return best;
}

/* Rows rows[0, n) of b->normed (final-normed) through the head, HEAD_ROWS at a time: am[k] (when set) gets row k's
 * first largest logit, lg[k] (when set) its logits. Logits rows take the batched matvec (each row the one-row
 * matvec's bits); in row-invariant mode the argmax rows take the row-invariant GEMM and the device top-1 (the host
 * argmax's pick; a row holding a NaN is scanned on the host as before), else the batched matvec and the host.
 * 0, or -1. */
int llama_cuda_head_rows(pn_llama_gpu *g, const int *rows, int n, int **am, float **lg)
{
    llama_gpu_batch *b = &g->batch;
    size_t row = (size_t)g->n_embd * sizeof(float), vrow = (size_t)g->n_vocab * sizeof(float);
    if (head_scratch(g) != 0)
        return -1;
    int rows_mode = llama_cuda_rows_mode(g) && (g->output.type == GGUF_QUANT_BF16 || g->output.type == GGUF_QUANT_F32);
    for (int pass = 0; pass < 2; pass++) {   /* the logits rows, then the argmax rows */
        int sel[HEAD_ROWS], k = 0;
        for (int r = 0; r <= n; r++) {
            int want = r < n && (pass == 0 ? lg[r] != NULL : lg[r] == NULL);
            if (want) {
                fc_buffer_copy_d2d_ctx(g->ctx, b->head_x, (size_t)k * row, b->normed, (size_t)rows[r] * row, row);
                sel[k++] = r;
            }
            if (k == 0 || (k < HEAD_ROWS && r < n))
                continue;
            int idx[HEAD_ROWS], nan[HEAD_ROWS];
            float val[HEAD_ROWS];
            int dev = pass == 1 && rows_mode &&
                      fc_gemm_nt_ctx(g->ctx, b->head_x, g->output.bytes, b->head_y, k, g->output.rows, g->output.cols,
                                     g->output.row_stride, g->output.type == GGUF_QUANT_BF16) == 0;
            if (!dev && llama_gpu_matvec_nx(g->ctx, &g->output, b->head_x, b->head_y, k) != 0)
                return -1;
            int top = dev && fc_topk_logits_slots_nan_ctx(g->ctx, b->head_y, k, g->n_vocab, 1, idx, val, nan) == 0;
            if (!top) {
                fc_sync_ctx(g->ctx);
                fc_buffer_to_cpu_n(b->head_y, b->h_head, (size_t)k * vrow);
            }
            for (int j = 0; j < k; j++) {
                const float *v = b->h_head + (size_t)j * (size_t)g->n_vocab;
                if (pass == 0) {
                    memcpy(lg[sel[j]], v, vrow);
                } else if (top && nan[j] == 0) {
                    *am[sel[j]] = idx[j];
                } else {
                    if (top)   /* a NaN (or unknown): the host scan of that row */
                        fc_buffer_to_cpu_at(b->head_y, b->h_head + (size_t)j * (size_t)g->n_vocab, (size_t)j * vrow,
                                            vrow);
                    *am[sel[j]] = host_argmax(v, g->n_vocab);
                }
            }
            k = 0;
        }
    }
    return 0;
}

/* Head rows rows[0, n) of b->normed (llama_cuda_head_rows), HEAD_ROWS at a time, with an early stop: row i is of
 * sequence seq[i] (an index into expect / n_expect / missed) at its argmax index idx[i] (-1: a logits row, or no
 * expect). A row with idx < that sequence's n_expect is skipped (*am = -1) once the sequence has missed: an
 * earlier such row's argmax differed from expect[idx]. The rows always wanted go first (with the first expected rows
 * in the same batch), then the expected rows in order, so every row up to a sequence's first miss, and every row
 * past its n_expect, gets its argmax. 0, or -1. */
int llama_cuda_head_rows_until(pn_llama_gpu *g, const int *rows, int n, int **am, float **lg, const int *seq,
                               const int *idx, const int *const *expect, const int *n_expect, int *missed)
{
    int sel[HEAD_ROWS], *sam[HEAD_ROWS], sseq[HEAD_ROWS], sidx[HEAD_ROWS];
    float *slg[HEAD_ROWS];
    int *order = malloc((size_t)(n > 0 ? n : 1) * sizeof(int)), no = 0;
    if (!order)
        return -1;
    for (int pass = 0; pass < 2; pass++)   /* the rows always wanted first, then the expected ones in order */
        for (int r = 0; r < n; r++) {
            int q = seq ? seq[r] : 0, j = idx ? idx[r] : -1;
            int lazy = j >= 0 && expect && expect[q] && j < n_expect[q];
            if (lazy == pass)
                order[no++] = r;
        }
    for (int o = 0; o < n;) {
        int k = 0;
        for (; o < n && k < HEAD_ROWS; o++) {
            int r = order[o], q = seq ? seq[r] : 0, j = idx ? idx[r] : -1;
            int lazy = j >= 0 && expect && expect[q] && j < n_expect[q];
            if (lazy && missed[q]) {
                *am[r] = -1;
                continue;
            }
            sel[k] = rows[r];
            sam[k] = am[r];
            slg[k] = lg[r];
            sseq[k] = lazy ? q : -1;
            sidx[k++] = j;
        }
        if (k == 0)
            continue;
        if (llama_cuda_head_rows(g, sel, k, sam, slg) != 0) {
            free(order);
            return -1;
        }
        for (int i = 0; i < k; i++) {
            int q = sseq[i];
#if defined(PN_LLAMA_CUDA_RED) && PN_LLAMA_CUDA_RED == 14   /* red: a sequence stops after its first batch */
            if (q >= 0)
                missed[q] = 1;
#endif
            if (q >= 0 && !missed[q] && *sam[i] != expect[q][sidx[i]])
                missed[q] = 1;
        }
    }
    free(order);
    return 0;
}

/* b->normed's n final-normed rows from row lo through the head: each row's argmax, row i at argmax index i0 + i
 * (the early stop of llama_cuda_head_rows_until: expect NULL for none). */
static int head_argmax(pn_llama_gpu *g, int lo, int n, int *argmax, int i0, const int *expect, int n_expect,
                       int *missed)
{
    int *rows = malloc((size_t)n * sizeof(int)), **am = malloc((size_t)n * sizeof(int *));
    int *idx = malloc((size_t)n * sizeof(int));
    float **lg = calloc((size_t)n, sizeof(float *));
    const int *const ex[1] = { expect };
    int rc = rows && am && idx && lg ? 0 : -1;
    for (int r = 0; rc == 0 && r < n; r++) {
        rows[r] = lo + r;
        am[r] = &argmax[r];
        idx[r] = i0 + r;
    }
    if (rc == 0)
        rc = llama_cuda_head_rows_until(g, rows, n, am, lg, NULL, idx, ex, &n_expect, missed);
    free(rows);
    free(am);
    free(idx);
    free(lg);
    return rc;
}

int pn_llama_prefill_argmax_cuda(pn_model *model, const uint32_t *tokens, const float *const *embd_rows,
                                 int n_tokens, int from, pn_state *state, int *argmax)
{
    return pn_llama_prefill_argmax_until_cuda(model, tokens, embd_rows, n_tokens, from, NULL, 0, state, argmax);
}

int pn_llama_prefill_argmax_until_cuda(pn_model *model, const uint32_t *tokens, const float *const *embd_rows,
                                       int n_tokens, int from, const int *expect, int n_expect, pn_state *state,
                                       int *argmax)
{
    int missed = 0;
    pn_llama_gpu *g = (pn_llama_gpu *)model->gpu;
    if (!g || !g->on_die || !state || !tokens || !argmax || n_tokens <= 0 || from < 0 || from >= n_tokens ||
        !all_have_nx(g) || !llama_gpu_weight_has_nx(&g->output))
        return -1;
    int chunk = llama_cuda_prefill_chunk(), gemm_rows = prefill_gemm_rows(), pos0 = state->pos;
    if (chunk > n_tokens)
        chunk = n_tokens;
    if (llama_cuda_batch_reserve(g, chunk) != 0 || llama_cuda_kv_bind(model, g, state, pos0 + n_tokens) != 0)
        return -1;
    for (int i0 = 0; i0 < n_tokens; i0 += chunk) {
        int n = n_tokens - i0 < chunk ? n_tokens - i0 : chunk;
        stage_rows(model, g, tokens, embd_rows, i0, n);
        int gemm = chunk_mode(g, n, gemm_rows);
        for (int layer = 0; layer < g->n_layers; layer++)
            if (prefill_layer(model, g, layer, pos0 + i0, n, gemm) != 0)
                return -1;
        g->kv_valid = pos0 + i0 + n;
        state->pos = pos0 + i0 + n;
        int lo = from > i0 ? from - i0 : 0;   /* the chunk's first row that wants its greedy token */
        if (lo >= n)
            continue;
        fc_rms_norm_nx_ctx(g->ctx, g->batch.x, g->output_norm, g->batch.normed, g->n_embd,
                           model->config.rms_norm_eps, n);
        pn_cuda_prof_mark(g->ctx, PF_NORM);
        if (head_argmax(g, lo, n - lo, argmax + i0 + lo - from, i0 + lo - from, expect, n_expect, &missed) != 0)
            return -1;
        pn_cuda_prof_mark(g->ctx, PF_HEAD);
    }
    return 0;
}

/* The logits prefill's per-layer extras, once: Qwen2's q/k/v biases, and the q/k norms when the on-die arm did not
 * upload them. 0, or -1 (a shape it does not run: an output bias, or interleaved RoPE). */
static int logits_setup(pn_model *model, pn_llama_gpu *g)
{
    const pn_config *cfg = &model->config;
    const pn_llama_qweights *qw = (const pn_llama_qweights *)model->weights;
    if (cfg->arch != PN_ARCH_QWEN2 && cfg->arch != PN_ARCH_QWEN3)
        return -1;   /* NEOX RoPE only: llama.cpp's rope type for both (interleaved models keep the host arm) */
    for (int i = 0; i < g->n_layers; i++) {
        const pn_llama_qlayer *l = &qw->layers[i];
        llama_gpu_layer *d = &g->layers[i];
        if (l->bo)
            return -1;
        struct { fc_buffer **dev; const float *host; int n; } up[] = {
            { &d->bq, l->bq, g->q_rows }, { &d->bk, l->bk, g->k_rows }, { &d->bv, l->bv, g->v_rows },
            { &d->q_norm, l->attn_q_norm, g->head_dim }, { &d->k_norm, l->attn_k_norm, g->head_dim },
        };
        for (size_t j = 0; j < sizeof up / sizeof up[0]; j++)
            if (up[j].host && !*up[j].dev && !(*up[j].dev = llama_gpu_vec_upload(g->ctx, up[j].host, up[j].n)))
                return -1;
    }
    return 0;
}

/* Head scratch for `rows` normed rows and their logits. 0, or -1. */
static int eval_scratch(pn_llama_gpu *g, int rows)
{
    llama_gpu_batch *b = &g->batch;
    if (b->eval_rows >= rows)
        return 0;
    fc_buffer_free(b->eval_x);
    fc_buffer_free(b->eval_y);
    b->eval_x = fc_buffer_alloc_ctx(g->ctx, (size_t)rows * g->n_embd * sizeof(float));
    b->eval_y = fc_buffer_alloc_ctx(g->ctx, (size_t)rows * g->n_vocab * sizeof(float));
    b->eval_rows = b->eval_x && b->eval_y ? rows : 0;
    return b->eval_rows ? 0 : -1;
}

/* Rows [lo, lo + k) of b->normed (final-normed) through the LM head into out (k rows of n_vocab): the row-invariant
 * GEMM in rows mode, else llama_cuda_head_rows (the batched matvec). 0, or -1. */
static int head_logits(pn_llama_gpu *g, int lo, int k, float *out)
{
    llama_gpu_batch *b = &g->batch;
    const llama_gpu_weight *w = &g->output;
    size_t row = (size_t)g->n_embd * sizeof(float), vrow = (size_t)g->n_vocab * sizeof(float);
    if (llama_cuda_rows_mode(g) && gemm_takes(w) && eval_scratch(g, k) == 0) {
        fc_buffer_copy_d2d_ctx(g->ctx, b->eval_x, 0, b->normed, (size_t)lo * row, (size_t)k * row);
        if (fc_gemm_nt_ctx(g->ctx, b->eval_x, w->bytes, b->eval_y, k, w->rows, w->cols, w->row_stride,
                           w->type == GGUF_QUANT_BF16) == 0) {
            fc_sync_ctx(g->ctx);
            fc_buffer_to_cpu_n(b->eval_y, out, (size_t)k * vrow);
            return 0;
        }
    }
    int *rows = malloc((size_t)k * sizeof(int));
    int **am = calloc((size_t)k, sizeof(int *));
    float **lg = malloc((size_t)k * sizeof(float *));
    int rc = rows && am && lg ? 0 : -1;
    for (int r = 0; rc == 0 && r < k; r++) {
        rows[r] = lo + r;
        lg[r] = out + (size_t)r * g->n_vocab;
    }
    if (rc == 0)
        rc = llama_cuda_head_rows(g, rows, k, am, lg);
    free(rows);
    free(am);
    free(lg);
    return rc;
}

int pn_llama_prefill_logits_cuda(pn_model *model, const uint32_t *tokens, int n_tokens, int from, pn_state *state,
                                 float *out)
{
    pn_llama_gpu *g = model ? (pn_llama_gpu *)model->gpu : NULL;
    if (!g || !g->loaded || g->rows_only || !state || !tokens || !out || n_tokens <= 0 || from < 0 ||
        from >= n_tokens || state->pos != 0 || !all_have_nx(g) || !g->output.bytes || logits_setup(model, g) != 0)
        return -1;
    int chunk = llama_cuda_prefill_chunk(), gemm_rows = prefill_gemm_rows();
    if (chunk > n_tokens)
        chunk = n_tokens;
    if (llama_cuda_batch_reserve(g, chunk) != 0 || llama_cuda_kv_bind(model, g, state, n_tokens) != 0)
        return -1;
    for (int i0 = 0; i0 < n_tokens; i0 += chunk) {
        int n = n_tokens - i0 < chunk ? n_tokens - i0 : chunk;
        stage_rows(model, g, tokens, NULL, i0, n);
        int gemm = chunk_mode(g, n, gemm_rows);
        for (int layer = 0; layer < g->n_layers; layer++)
            if (prefill_layer(model, g, layer, i0, n, gemm) != 0)
                return -1;
        g->kv_valid = i0 + n;
        state->pos = i0 + n;
        int lo = from > i0 ? from - i0 : 0;   /* the chunk's first row whose logits are wanted */
        if (lo >= n)
            continue;
        fc_rms_norm_nx_ctx(g->ctx, g->batch.x, g->output_norm, g->batch.normed, g->n_embd,
                           model->config.rms_norm_eps, n);
        if (head_logits(g, lo, n - lo, out + (size_t)(i0 + lo - from) * g->n_vocab) != 0)
            return -1;
    }
    return 0;
}

#endif /* USE_CUDA */
