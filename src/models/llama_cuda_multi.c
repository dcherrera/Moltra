/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file llama_cuda_multi.c
 * @brief Several sequences in one batched forward on the die (pn_llama_rows_multi, llama.h): their prompt rows
 *        stacked through the row-invariant prefill kernels, or one decode step each stacked through the step's
 *        matvecs. Each sequence gets the bits it gets alone.
 * @status complete
 * @issues None
 * @todo None
 *
 * Rows (a sequence with n > 1 rows, or a verify): the stacked rows run every layer at once in chunks: RMSNorm,
 * the q/k/v, o and FFN GEMMs (fc_gemm_nt) and q/k norms over all rows; RoPE, KV append and the query-tiled
 * attention (fc_attn_prefill_qt; fc_attn_flash_prefill at a head size it does not take) per sequence segment on
 * that sequence's own KV set. Every one of those kernels
 * gives a row the bits it gets in any other launch (fc_cuda_gemm.h), and the single-sequence prefill runs the same
 * kernels (llama_cuda_prefill.c, row-invariant mode), so the stacked result is each sequence's own, bit for bit.
 * The head: final-normed rows through the batched matvec (each row the one-row matvec's bits).
 *
 * Steps (one new token each, no verify): the decode step's own kernels (llama_cuda_attn.c decode_layer) with the
 * N rows' projections in one batched matvec (fc_matvec_*_nx: each row the one-row matvec's bits) and RMSNorm over
 * the rows (fc_rms_norm_nx: each row fc_rms_norm's); q/k norm + RoPE, KV append and split flash decode per
 * sequence at its own device position. A lone step takes the captured decode graph (the same kernels).
 *
 * Each sequence's KV set is bound in turn (pn_llama_kv_sets must hold them all: a hand-back during the binds
 * makes the call run the sequences one at a time instead).
 */
#include "llama_cuda_internal.h"
#include "llama_cuda_prof.h"

#ifdef USE_CUDA

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MULTI_MAX PN_LLAMA_MULTI_MAX
#define MULTI_HEAD_ROWS 64     /* rows a head launch: one whole GEMM row tile */

typedef struct {
    fc_buffer *k[LLAMA_CUDA_MULTI_LAYERS], *v[LLAMA_CUDA_MULTI_LAYERS];
    int cap, pos0;
} seq_kv;

/* Bind every sequence's KV with room for its rows; each set's buffers and cap into kv[]. 0, or -1 when a set
 * could not be bound or one went back to its host ring meanwhile (the caller runs them one at a time). */
static int bind_all(pn_model *model, pn_llama_gpu *g, pn_llama_seq *s, int n, seq_kv *kv)
{
    long hb = g->kv_handbacks;
    if (g->n_layers > LLAMA_CUDA_MULTI_LAYERS || n > g->kv_sets)
        return -1;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < i; j++)
            if (s[j].state == s[i].state)
                return -1;
        pn_llama_kv_cache *c = (pn_llama_kv_cache *)s[i].state->kv_cache;
        if (!c || s[i].state->pos + s[i].n > c->max_seq ||
            llama_cuda_kv_bind(model, g, s[i].state, s[i].state->pos + s[i].n) != 0)
            return -1;
        for (int l = 0; l < g->n_layers; l++) {
            kv[i].k[l] = g->layers[l].k_cache;
            kv[i].v[l] = g->layers[l].v_cache;
        }
        kv[i].cap = g->kv_cap;
        kv[i].pos0 = s[i].state->pos;
    }
#if defined(PN_LLAMA_CUDA_RED) && PN_LLAMA_CUDA_RED == 12   /* red: every sequence attends the first one's KV */
    for (int i = 1; i < n && s[0].n > 1; i++) {
        memcpy(kv[i].k, kv[0].k, sizeof kv[i].k);
        memcpy(kv[i].v, kv[0].v, sizeof kv[i].v);
    }
#endif
    return g->kv_handbacks == hb ? 0 : -1;
}

/* Rows rows[0, n) of the normed chunk through the head (llama_cuda_head_rows), any number of rows. 0, or -1. */
static int head_rows(pn_model *model, pn_llama_gpu *g, const int *rows, int n, int **am, float **lg)
{
    (void)model;
    for (int r0 = 0; r0 < n; r0 += MULTI_HEAD_ROWS) {
        int k = n - r0 < MULTI_HEAD_ROWS ? n - r0 : MULTI_HEAD_ROWS;
        if (llama_cuda_head_rows(g, rows + r0, k, am + r0, lg + r0) != 0)
            return -1;
    }
    return 0;
}

/* A segment: sequence `seq`'s rows [j0, j0 + n) at chunk rows [c0, c0 + n). */
typedef struct {
    int seq, j0, c0, n;
} segment;

static fc_buffer *view(fc_buffer *b, size_t off)
{
    return fc_buffer_offset_view(b, off);
}

/* One layer over a chunk of c stacked rows made of segments sg[0, ns). 0, or -1. */
static int rows_layer(pn_model *model, pn_llama_gpu *g, int layer, int c, const segment *sg, int ns,
                      const seq_kv *kv)
{
    const pn_config *cfg = &model->config;
    llama_gpu_layer *d = &g->layers[layer];
    llama_gpu_batch *b = &g->batch;
    fc_cuda_ctx *ctx = g->ctx;
    float eps = cfg->rms_norm_eps, scale = 1.0f / sqrtf((float)g->head_dim);
    const llama_gpu_weight *qkv[3] = { &d->wq, &d->wk, &d->wv };
    fc_buffer *out3[3] = { b->q, b->k, b->v };
    fc_rms_norm_nx_ctx(ctx, b->x, d->attn_norm, b->normed, g->n_embd, eps, c);
    pn_cuda_prof_mark(ctx, PF_NORM);
    for (int i = 0; i < 3; i++)
        if (fc_gemm_nt_ctx(ctx, b->normed, qkv[i]->bytes, out3[i], c, qkv[i]->rows, qkv[i]->cols, qkv[i]->row_stride,
                           qkv[i]->type == GGUF_QUANT_BF16) != 0)
            return -1;
    pn_cuda_prof_mark(ctx, PF_QKV);
    fc_qk_rms_norm_ctx(ctx, b->q, d->q_norm, c * g->n_head, g->head_dim, eps);
    fc_qk_rms_norm_ctx(ctx, b->k, d->k_norm, c * g->n_kv_head, g->head_dim, eps);
    pn_cuda_prof_mark(ctx, PF_QKROPE);
    size_t qrow = (size_t)g->q_rows * sizeof(float), krow = (size_t)g->k_rows * sizeof(float);
    for (int s = 0; s < ns; s++) {
        const seq_kv *q = &kv[sg[s].seq];
        int pos = q->pos0 + sg[s].j0, n = sg[s].n;
        fc_buffer *vq = view(b->q, sg[s].c0 * qrow), *vk = view(b->k, sg[s].c0 * krow);
        fc_buffer *vv = view(b->v, sg[s].c0 * krow), *va = view(b->attn, sg[s].c0 * qrow);
        int rc = vq && vk && vv && va ? 0 : -1;
        if (rc == 0) {
            fc_rope_neox_partial_nx_ctx(ctx, vq, g->n_head, g->head_dim, cfg->rope_dim, pos, cfg->rope_theta, n);
            fc_rope_neox_partial_nx_ctx(ctx, vk, g->n_kv_head, g->head_dim, cfg->rope_dim, pos, cfg->rope_theta, n);
            pn_cuda_prof_mark(ctx, PF_QKROPE);
            fc_attn_kv_append_ctx(ctx, vk, vv, q->k[layer], q->v[layer], g->n_kv_head, g->head_dim, q->cap, pos, n);
            pn_cuda_prof_mark(ctx, PF_KVAPP);
            rc = fc_attn_prefill_qt_ctx(ctx, vq, q->k[layer], q->v[layer], va, g->n_head, g->n_kv_head, g->head_dim,
                                        q->cap, pos, n, scale);
            if (rc != 0)   /* a shape it does not take: the one-row-a-block kernel (also a row's own bits) */
                rc = fc_attn_flash_prefill_ctx(ctx, vq, q->k[layer], q->v[layer], va, g->n_head, g->n_kv_head,
                                               g->head_dim, q->cap, pos, n, 0, 0, scale);
        }
        fc_buffer_free_view(vq);
        fc_buffer_free_view(vk);
        fc_buffer_free_view(vv);
        fc_buffer_free_view(va);
        if (rc != 0)
            return -1;
        pn_cuda_prof_mark(ctx, PF_ATTN);
    }
    const llama_gpu_weight *ff[3] = { &d->w_gate, &d->w_up, &d->w_down };
    if (fc_gemm_nt_ctx(ctx, b->attn, d->wo.bytes, b->proj, c, d->wo.rows, d->wo.cols, d->wo.row_stride,
                       d->wo.type == GGUF_QUANT_BF16) != 0)
        return -1;
    pn_cuda_prof_mark(ctx, PF_O);
    fc_add_ctx(ctx, b->x, b->proj, b->x, c * g->n_embd);
    pn_cuda_prof_mark(ctx, PF_ADD);
    fc_rms_norm_nx_ctx(ctx, b->x, d->ffn_norm, b->normed, g->n_embd, eps, c);
    pn_cuda_prof_mark(ctx, PF_NORM);
    if (fc_gemm_nt_ctx(ctx, b->normed, ff[0]->bytes, b->gate, c, ff[0]->rows, ff[0]->cols, ff[0]->row_stride,
                       ff[0]->type == GGUF_QUANT_BF16) != 0 ||
        fc_gemm_nt_ctx(ctx, b->normed, ff[1]->bytes, b->up, c, ff[1]->rows, ff[1]->cols, ff[1]->row_stride,
                       ff[1]->type == GGUF_QUANT_BF16) != 0)
        return -1;
    pn_cuda_prof_mark(ctx, PF_GATEUP);
    fc_moe_silu_mul_ctx(ctx, b->gate, b->up, b->gate, c * g->n_ff);
    pn_cuda_prof_mark(ctx, PF_SILU);
    if (fc_gemm_nt_ctx(ctx, b->gate, ff[2]->bytes, b->proj, c, ff[2]->rows, ff[2]->cols, ff[2]->row_stride,
                       ff[2]->type == GGUF_QUANT_BF16) != 0)
        return -1;
    pn_cuda_prof_mark(ctx, PF_DOWN);
    fc_add_ctx(ctx, b->x, b->proj, b->x, c * g->n_embd);
    pn_cuda_prof_mark(ctx, PF_ADD);
    return 0;
}

/* Every projection takes the row-invariant GEMM (F32 / BF16 stored, gemm_rows loaded). */
static int rows_ok(const pn_llama_gpu *g)
{
    if (!fc_gemm_rows_available_ctx(g->ctx) || !llama_gpu_weight_has_nx(&g->output))
        return 0;
    for (int i = 0; i < g->n_layers; i++) {
        const llama_gpu_layer *d = &g->layers[i];
        const llama_gpu_weight *ws[] = { &d->wq, &d->wk, &d->wv, &d->wo, &d->w_gate, &d->w_up, &d->w_down };
        for (int j = 0; j < 7; j++)
            if (!ws[j]->bytes || (ws[j]->type != GGUF_QUANT_BF16 && ws[j]->type != GGUF_QUANT_F32))
                return 0;
    }
    return 1;
}

/* The stacked-rows call (the file comment). 0, or -1 (each state's pos unchanged: run them one at a time). */
static int rows_multi(pn_model *model, pn_llama_gpu *g, pn_llama_seq *s, int n)
{
    int total = 0, chunk = llama_cuda_prefill_chunk(), rc = -1;
    for (int i = 0; i < n; i++)
        total += s[i].n;
    chunk = chunk < total ? chunk : total;
    seq_kv *kv = calloc((size_t)n, sizeof(*kv));
    int *hr = malloc((size_t)chunk * sizeof(int));
    int **am = malloc((size_t)chunk * sizeof(int *));
    float **lg = malloc((size_t)chunk * sizeof(float *));
    int *hs = malloc((size_t)chunk * sizeof(int)), *hi = malloc((size_t)chunk * sizeof(int));
    int missed[PN_LLAMA_MULTI_MAX] = { 0 }, n_expect[PN_LLAMA_MULTI_MAX];
    const int *expect[PN_LLAMA_MULTI_MAX];
    segment sg[MULTI_MAX + 1];
    for (int i = 0; i < n; i++) {   /* a verify's expected leading tokens: its head stops at the first miss */
        expect[i] = s[i].from >= 0 ? s[i].expect : NULL;
        n_expect[i] = expect[i] ? s[i].n_expect : 0;
    }
    if (!kv || !hr || !am || !lg || !hs || !hi || llama_cuda_batch_reserve(g, chunk) != 0 ||
        bind_all(model, g, s, n, kv) != 0)
        goto out;
    int si = 0, sj = 0;   /* the next row to stage: sequence si, its row sj */
    for (int r0 = 0; r0 < total; r0 += chunk) {
        int c = total - r0 < chunk ? total - r0 : chunk, ns = 0, at = 0;
        pn_cuda_prof_begin(g->ctx);
        while (at < c) {   /* this chunk's segments */
            int take = s[si].n - sj < c - at ? s[si].n - sj : c - at;
            sg[ns++] = (segment){ si, sj, at, take };
            llama_cuda_stage_rows(model, g, s[si].tokens, s[si].embd_rows, sj, take, at);
            at += take;
            sj += take;
            if (sj == s[si].n) {
                si++;
                sj = 0;
            }
        }
        fc_buffer_from_cpu_n(g->batch.x, g->h_rows, (size_t)c * g->n_embd * sizeof(float));
        pn_cuda_prof_mark(g->ctx, PF_STAGE);
        for (int l = 0; l < g->n_layers; l++)
            if (rows_layer(model, g, l, c, sg, ns, kv) != 0) {
                fprintf(stderr, "llama: stacked prefill refused (layer %d, %d rows)\n", l, c);
                goto out;   /* device rows past each set's valid are unused */
            }
        int nh = 0;   /* the rows that want the head: a verify's from the first asked on, a prefill's last */
        for (int k = 0; k < ns; k++) {
            pn_llama_seq *q = &s[sg[k].seq];
            for (int j = sg[k].j0; j < sg[k].j0 + sg[k].n; j++)
                if (q->from >= 0 ? j >= q->from : j == q->n - 1) {
                    hr[nh] = sg[k].c0 + (j - sg[k].j0);
                    am[nh] = q->from >= 0 ? &q->argmax[j - q->from] : NULL;
                    hs[nh] = sg[k].seq;
                    hi[nh] = q->from >= 0 ? j - q->from : -1;
                    lg[nh++] = q->from >= 0 ? NULL : q->logits;
                }
        }
        if (nh > 0) {
            fc_rms_norm_nx_ctx(g->ctx, g->batch.x, g->output_norm, g->batch.normed, g->n_embd,
                               model->config.rms_norm_eps, c);
            if (llama_cuda_head_rows_until(g, hr, nh, am, lg, hs, hi, expect, n_expect, missed) != 0)
                goto out;
            pn_cuda_prof_mark(g->ctx, PF_HEAD);
        }
        for (int k = 0; k < ns; k++)
            llama_cuda_kv_mark_valid(g, (pn_llama_kv_cache *)s[sg[k].seq].state->kv_cache,
                                     kv[sg[k].seq].pos0 + sg[k].j0 + sg[k].n);
    }
    for (int i = 0; i < n; i++) {
        s[i].state->pos = kv[i].pos0 + s[i].n;
        s[i].rc = 0;
    }
    rc = 0;
out:
    free(kv);
    free(hr);
    free(am);
    free(lg);
    free(hs);
    free(hi);
    return rc;
}

/* The stacked-steps call (the file comment). 0, or -1 (each state's pos unchanged). */
static int steps_multi(pn_model *model, pn_llama_gpu *g, pn_llama_seq *s, int n)
{
    seq_kv *kv = calloc((size_t)n, sizeof(*kv));
    fc_buffer *pv[MULTI_MAX] = { 0 }, *x1[MULTI_MAX] = { 0 }, *q1[MULTI_MAX] = { 0 }, *k1[MULTI_MAX] = { 0 };
    fc_buffer *v1[MULTI_MAX] = { 0 }, *a1[MULTI_MAX] = { 0 };
    int rc = -1;
    if (!kv || llama_cuda_batch_reserve(g, n) != 0 || llama_cuda_multi_pos(g, n) != 0 ||
        bind_all(model, g, s, n, kv) != 0)
        goto out;
    llama_gpu_batch *b = &g->batch;
    fc_cuda_ctx *ctx = g->ctx;
    const pn_config *cfg = &model->config;
    int32_t pos[MULTI_MAX];
    size_t row = (size_t)g->n_embd * sizeof(float), qrow = (size_t)g->q_rows * sizeof(float);
    size_t krow = (size_t)g->k_rows * sizeof(float);
    for (int i = 0; i < n; i++) {
        llama_cuda_stage_rows(model, g, s[i].tokens, s[i].embd_rows, 0, 1, i);
        pos[i] = kv[i].pos0;
#if defined(PN_LLAMA_CUDA_RED) && PN_LLAMA_CUDA_RED == 13   /* red: every step at the first one's position */
        pv[i] = view(g->d_pos_multi, 0);
#else
        pv[i] = view(g->d_pos_multi, (size_t)i * sizeof(int32_t));
#endif
        x1[i] = view(b->x, i * row);
        q1[i] = view(b->q, i * qrow);
        k1[i] = view(b->k, i * krow);
        v1[i] = view(b->v, i * krow);
        a1[i] = view(b->attn, i * qrow);
        if (!pv[i] || !x1[i] || !q1[i] || !k1[i] || !v1[i] || !a1[i])
            goto out;
    }
    fc_buffer_from_cpu_n(b->x, g->h_rows, (size_t)n * row);
    fc_buffer_from_cpu_n(g->d_pos_multi, pos, (size_t)n * sizeof(int32_t));
    float eps = cfg->rms_norm_eps;
    for (int l = 0; l < g->n_layers; l++) {
        llama_gpu_layer *d = &g->layers[l];
        fc_rms_norm_nx_ctx(ctx, b->x, d->attn_norm, b->normed, g->n_embd, eps, n);
        if (llama_gpu_matvec_nx(ctx, &d->wq, b->normed, b->q, n) || llama_gpu_matvec_nx(ctx, &d->wk, b->normed, b->k, n) ||
            llama_gpu_matvec_nx(ctx, &d->wv, b->normed, b->v, n))
            goto out;
        for (int i = 0; i < n; i++) {
            fc_attn_qknorm_rope_dpos_ctx(ctx, q1[i], k1[i], d->q_norm, d->k_norm, g->n_head, g->n_kv_head,
                                         g->head_dim, eps, cfg->rope_dim, pv[i], cfg->rope_theta);
            fc_attn_kv_append_dev_ctx(ctx, k1[i], v1[i], kv[i].k[l], kv[i].v[l], g->n_kv_head, g->head_dim,
                                      kv[i].cap, pv[i]);
            fc_attn_flash_decode_dev_ctx(ctx, q1[i], kv[i].k[l], kv[i].v[l], g->m_scr, g->l_scr, g->acc_scr, a1[i],
                                         g->n_head, g->n_kv_head, g->head_dim, kv[i].cap, pv[i], g->kps,
                                         g->splits_cap, 0, 0, llama_cuda_decode_scale(g->head_dim));
        }
        if (llama_gpu_matvec_nx(ctx, &d->wo, b->attn, b->proj, n))
            goto out;
        fc_add_ctx(ctx, b->x, b->proj, b->x, n * g->n_embd);
        fc_rms_norm_nx_ctx(ctx, b->x, d->ffn_norm, b->normed, g->n_embd, eps, n);
        if (llama_gpu_matvec_nx(ctx, &d->w_gate, b->normed, b->gate, n) ||
            llama_gpu_matvec_nx(ctx, &d->w_up, b->normed, b->up, n))
            goto out;
        fc_moe_silu_mul_ctx(ctx, b->gate, b->up, b->gate, n * g->n_ff);
        if (llama_gpu_matvec_nx(ctx, &d->w_down, b->gate, b->proj, n))
            goto out;
        fc_add_ctx(ctx, b->x, b->proj, b->x, n * g->n_embd);
    }
    fc_rms_norm_nx_ctx(ctx, b->x, g->output_norm, b->normed, g->n_embd, eps, n);
    int hr[MULTI_MAX];
    int *am[MULTI_MAX] = { 0 };
    float *lg[MULTI_MAX];
    for (int i = 0; i < n; i++) {
        hr[i] = i;
        lg[i] = s[i].logits;
    }
    if (head_rows(model, g, hr, n, am, lg) != 0)
        goto out;
    for (int i = 0; i < n; i++) {
        llama_cuda_kv_mark_valid(g, (pn_llama_kv_cache *)s[i].state->kv_cache, kv[i].pos0 + 1);
        s[i].state->pos = kv[i].pos0 + 1;
        s[i].rc = 0;
    }
    rc = 0;
out:
    for (int i = 0; i < n; i++) {
        fc_buffer_free_view(pv[i]);
        fc_buffer_free_view(x1[i]);
        fc_buffer_free_view(q1[i]);
        fc_buffer_free_view(k1[i]);
        fc_buffer_free_view(v1[i]);
        fc_buffer_free_view(a1[i]);
    }
    free(kv);
    return rc;
}

/* One sequence alone, the single-sequence calls. */
static void one(pn_model *model, pn_llama_seq *s)
{
    if (s->from >= 0) {
        s->rc = pn_llama_prefill_argmax_until(model, s->tokens, s->embd_rows, s->n, s->from, s->expect, s->n_expect,
                                              s->state, s->argmax);
        return;
    }
    tm_tensor *t = pn_llama_prefill(model, s->tokens, s->embd_rows, s->n, s->state);
    s->rc = t && t->shape[0] == model->config.n_vocab ? 0 : -1;
    if (t && s->rc == 0 && s->logits)
        memcpy(s->logits, t->data, (size_t)model->config.n_vocab * sizeof(float));
    if (t)
        tm_free(t);
}

int pn_llama_rows_multi_ready_cuda(const pn_model *model)
{
    const pn_llama_gpu *g = model ? (const pn_llama_gpu *)model->gpu : NULL;
    return g && g->loaded && g->on_die && !g->rows_only && rows_ok(g) && llama_cuda_rows_mode(g);
}

int pn_llama_rows_multi_cuda(pn_model *model, pn_llama_seq *s, int n)
{
    pn_llama_gpu *g = model ? (pn_llama_gpu *)model->gpu : NULL;
    if (!g || !g->loaded || !g->on_die || g->rows_only || n <= 0 || n > MULTI_MAX)
        return -1;
    pn_llama_seq *step[MULTI_MAX], *rows[MULTI_MAX];
    int ns = 0, nr = 0;
    for (int i = 0; i < n; i++) {
        s[i].rc = -1;
        if (s[i].n <= 0 || !s[i].state || !s[i].tokens || (s[i].from >= 0 ? !s[i].argmax : !s[i].logits))
            continue;
        if (s[i].state->hidden_out) {   /* a caller that wants the normed row: the one-sequence call */
            one(model, &s[i]);
            continue;
        }
        if (s[i].n == 1 && s[i].from < 0)
            step[ns++] = &s[i];
        else
            rows[nr++] = &s[i];
    }
    pn_llama_seq tmp[MULTI_MAX];
    int ok = rows_ok(g) && llama_cuda_rows_mode(g);
    for (int pass = 0; pass < 2; pass++) {   /* the rows, then the steps */
        pn_llama_seq **p = pass ? step : rows;
        int k = pass ? ns : nr;
        if (k == 0)
            continue;
        for (int i = 0; i < k; i++)
            tmp[i] = *p[i];
        int done = k > 1 && ok && (pass ? steps_multi(model, g, tmp, k) : rows_multi(model, g, tmp, k)) == 0;
        for (int i = 0; i < k; i++) {
            if (done)
                *p[i] = tmp[i];
            else
                one(model, p[i]);
        }
    }
    int all = 0;
    for (int i = 0; i < n; i++)
        all |= s[i].rc;
    return all ? -1 : 0;
}

#endif /* USE_CUDA */
