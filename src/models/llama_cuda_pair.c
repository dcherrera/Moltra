/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   llama_cuda_pair.c
 * @brief  One decode step for two sequences at once on the die (pn_llama_forward_cuda_pair): both KV caches
 *         resident (the first active, the second parked: pn_llama_kv_sets >= 2), every dense matvec one two-row
 *         warp-per-row launch (each weight read once; fc_matvec_*_wr2, else two one-row launches), the norms,
 *         RoPE, KV append and flash decode once per row on its own cache and position. Each row's logits are bit
 *         for bit a one-row step's (the same kernels in the same order per row). For CFG: the conditional and the
 *         unconditional row of one sampler.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "llama.h"

#ifdef USE_CUDA

#include <stdlib.h>
#include <string.h>

#include "llama_cuda_internal.h"
#include "cuda/fc_cuda_rows.h"

/* [2][n] device rows, row 1 as a view (the per-row kernels take it). */
typedef struct {
    fc_buffer *all, *row1;
} pair_buf;

struct llama_gpu_pair {
    pair_buf hidden, normed, q, k, v, attn, attn_proj, gate, up, ffn_out, pos;
    fc_buffer *logits;   /* [2][head rows] */
    size_t logits_cap;   /* floats it holds */
    float *h_logits;     /* host staging for both rows */
};

static void buf_free(pair_buf *b)
{
    if (b->row1)
        fc_buffer_free_view(b->row1);
    fc_buffer_free(b->all);
    b->all = b->row1 = NULL;
}

static int buf_alloc(fc_cuda_ctx *ctx, pair_buf *b, size_t n, size_t esize)
{
    b->all = fc_buffer_alloc_ctx(ctx, 2 * n * esize);
    b->row1 = b->all ? fc_buffer_offset_view(b->all, n * esize) : NULL;
    return b->row1 ? 0 : -1;
}

void llama_cuda_pair_free(pn_llama_gpu *g)
{
    llama_gpu_pair *p = g ? g->pair : NULL;
    if (!p)
        return;
    pair_buf *all[] = { &p->hidden, &p->normed, &p->q, &p->k, &p->v, &p->attn, &p->attn_proj, &p->gate, &p->up,
                        &p->ffn_out, &p->pos };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++)
        buf_free(all[i]);
    fc_buffer_free(p->logits);
    free(p->h_logits);
    free(p);
    g->pair = NULL;
}

static llama_gpu_pair *pair_get(pn_llama_gpu *g)
{
    if (g->pair)
        return g->pair;
    llama_gpu_pair *p = calloc(1, sizeof(*p));
    if (!p)
        return NULL;
    g->pair = p;
    const size_t qd = (size_t)g->n_head * g->head_dim, kd = (size_t)g->n_kv_head * g->head_dim;
    fc_cuda_ctx *c = g->ctx;
    const size_t f = sizeof(float);
    if (buf_alloc(c, &p->hidden, g->n_embd, f) || buf_alloc(c, &p->normed, g->n_embd, f) ||
        buf_alloc(c, &p->q, qd, f) || buf_alloc(c, &p->k, kd, f) || buf_alloc(c, &p->v, kd, f) ||
        buf_alloc(c, &p->attn, qd, f) ||
        buf_alloc(c, &p->attn_proj, g->n_embd, f) || buf_alloc(c, &p->gate, g->n_ff, f) ||
        buf_alloc(c, &p->up, g->n_ff, f) || buf_alloc(c, &p->ffn_out, g->n_embd, f) ||
        buf_alloc(c, &p->pos, 1, sizeof(int32_t))) {
        llama_cuda_pair_free(g);
        return NULL;
    }
    return p;
}

/* y = W x for both rows: one two-row launch, else (no _wr2 kernel, or a weight not on warp-per-row) two launches
 * of llama_gpu_matvec, row 1 through the views. */
static void matvec2(fc_cuda_ctx *ctx, pn_llama_gpu *g, const llama_gpu_weight *w, pair_buf *x, fc_buffer *y_all,
                    fc_buffer *y_row1)
{
    static int one_row = -1;   /* PN_LLAMA_PAIR_NO_WR2=1: always two one-row launches (a diagnosis arm) */
    if (one_row < 0)
        one_row = getenv("PN_LLAMA_PAIR_NO_WR2") && getenv("PN_LLAMA_PAIR_NO_WR2")[0] == '1';
    if (!one_row && w->warp_rows && w->bytes && fc_matvec_rows2_available_ctx(ctx)) {
        int rc = -1;
        if (w->type == GGUF_QUANT_BF16)
            rc = fc_matvec_bf16_wr2_ctx(ctx, w->bytes, x->all, y_all, w->rows, w->cols, w->row_stride);
        else if (w->type == GGUF_QUANT_F16)
            rc = fc_matvec_f16_wr2_ctx(ctx, w->bytes, x->all, y_all, w->rows, w->cols, w->row_stride);
        else if (w->type == GGUF_QUANT_F32)
            rc = fc_matvec_f32_wr2_ctx(ctx, w->bytes, x->all, y_all, w->rows, w->cols, w->row_stride);
        if (rc == 0)
            return;
    }
    llama_gpu_matvec(ctx, w, x->all, y_all, g->h_q, g->h_q);
    llama_gpu_matvec(ctx, w, x->row1, y_row1, g->h_q, g->h_q);
}

static void norm2(fc_cuda_ctx *ctx, pair_buf *x, fc_buffer *w, pair_buf *out, int n, float eps)
{
    fc_rms_norm_ctx(ctx, x->all, w, out->all, n, eps);
    fc_rms_norm_ctx(ctx, x->row1, w, out->row1, n, eps);
}

/* Both rows through every layer: row 0 on the active caches (cap0), row 1 on the parked set's (cap1). */
static void pair_layers(pn_model *model, pn_llama_gpu *g, llama_gpu_pair *p, const llama_gpu_kvset *s)
{
    const pn_config *cfg = &model->config;
    fc_cuda_ctx *ctx = g->ctx;
    const float eps = cfg->rms_norm_eps, scale = llama_cuda_decode_scale(g->head_dim);
    fc_buffer *pos[2] = { p->pos.all, p->pos.row1 };
#if defined(PN_LLAMA_CUDA_RED) && PN_LLAMA_CUDA_RED == 13   /* red: row 1 ropes at row 0's position */
    fc_buffer *rope_pos[2] = { p->pos.all, p->pos.all };
#else
    fc_buffer *const *rope_pos = pos;
#endif
    pair_buf *qs = &p->q, *ks = &p->k, *vs = &p->v, *as = &p->attn;
    for (int layer = 0; layer < g->n_layers; layer++) {
        llama_gpu_layer *d = &g->layers[layer];
        fc_buffer *kc[2] = { d->k_cache, s->k[layer] }, *vc[2] = { d->v_cache, s->v[layer] };
        const int cap[2] = { g->kv_cap, s->cap };
        norm2(ctx, &p->hidden, d->attn_norm, &p->normed, g->n_embd, eps);
        matvec2(ctx, g, &d->wq, &p->normed, qs->all, qs->row1);
        matvec2(ctx, g, &d->wk, &p->normed, ks->all, ks->row1);
        matvec2(ctx, g, &d->wv, &p->normed, vs->all, vs->row1);
        for (int r = 0; r < 2; r++) {
            fc_buffer *q = r ? qs->row1 : qs->all, *k = r ? ks->row1 : ks->all, *v = r ? vs->row1 : vs->all;
            fc_buffer *a = r ? as->row1 : as->all;
            fc_attn_qknorm_rope_dpos_ctx(ctx, q, k, d->q_norm, d->k_norm, g->n_head, g->n_kv_head, g->head_dim, eps,
                                         cfg->rope_dim, rope_pos[r], cfg->rope_theta);
            fc_attn_kv_append_dev_ctx(ctx, k, v, kc[r], vc[r], g->n_kv_head, g->head_dim, cap[r], pos[r]);
            fc_attn_flash_decode_dev_ctx(ctx, q, kc[r], vc[r], g->m_scr, g->l_scr, g->acc_scr, a, g->n_head,
                                         g->n_kv_head, g->head_dim, cap[r], pos[r], g->kps, g->splits_cap, 0, 0,
                                         scale);
        }
        matvec2(ctx, g, &d->wo, &p->attn, p->attn_proj.all, p->attn_proj.row1);
        fc_add_ctx(ctx, p->hidden.all, p->attn_proj.all, p->hidden.all, 2 * g->n_embd);
        norm2(ctx, &p->hidden, d->ffn_norm, &p->normed, g->n_embd, eps);
        matvec2(ctx, g, &d->w_gate, &p->normed, p->gate.all, p->gate.row1);
        matvec2(ctx, g, &d->w_up, &p->normed, p->up.all, p->up.row1);
        fc_moe_silu_mul_ctx(ctx, p->gate.all, p->up.all, p->gate.all, 2 * g->n_ff);
        matvec2(ctx, g, &d->w_down, &p->gate, p->ffn_out.all, p->ffn_out.row1);
        fc_add_ctx(ctx, p->hidden.all, p->ffn_out.all, p->hidden.all, 2 * g->n_embd);
    }
}

/* Both states' KV resident with room for one more position each: the first active, the second parked (its set
 * returned). NULL when it cannot (the caller steps each row alone). */
static llama_gpu_kvset *pair_bind(pn_model *model, pn_llama_gpu *g, pn_state *st[2])
{
    pn_llama_kv_cache *kv0 = st[0]->kv_cache, *kv1 = st[1]->kv_cache;
    llama_gpu_kvset *s = llama_cuda_parked_of(g, kv1);
    if (g->kv_bound != kv0 || !s || s->cap < st[1]->pos + 1) {
        if (llama_cuda_kv_bind(model, g, st[1], st[1]->pos + 1) != 0)
            return NULL;
        if (llama_cuda_kv_bind(model, g, st[0], st[0]->pos + 1) != 0)
            return NULL;
        s = llama_cuda_parked_of(g, kv1);
    } else if (llama_cuda_kv_bind(model, g, st[0], st[0]->pos + 1) != 0) {
        return NULL;
    }
    return s && g->kv_bound == kv0 && s->cap >= st[1]->pos + 1 && s->valid == st[1]->pos ? s : NULL;
}

int pn_llama_forward_cuda_pair(pn_model *model, const uint32_t tokens[2], pn_state *states[2], float *out0,
                               float *out1, int n)
{
    pn_llama_gpu *g = model ? (pn_llama_gpu *)model->gpu : NULL;
    const int rows = g ? llama_cuda_head(g)->rows : 0;
    if (!g || !g->loaded || g->rows_only || !g->on_die || g->kv_sets < 2 || !states || !states[0] || !states[1] ||
        states[0] == states[1] || !states[0]->kv_cache || !states[1]->kv_cache ||
        states[0]->kv_cache == states[1]->kv_cache || states[0]->embd_override || states[1]->embd_override ||
        states[0]->hidden_out || states[1]->hidden_out || n != rows)
        return -1;
    for (int r = 0; r < 2; r++) {
        const pn_llama_kv_cache *kv = states[r]->kv_cache;
        if (states[r]->pos + 1 > kv->max_seq)
            return -1;
    }
    llama_gpu_pair *p = pair_get(g);
    const size_t need = 2 * (size_t)n;
    if (!p)
        return -1;
    if (p->logits_cap < need) {
        fc_buffer_free(p->logits);
        free(p->h_logits);
        p->logits = fc_buffer_alloc_ctx(g->ctx, need * sizeof(float));
        p->h_logits = malloc(need * sizeof(float));
        p->logits_cap = p->logits && p->h_logits ? need : 0;
        if (!p->logits_cap)
            return -1;
    }
    llama_gpu_kvset *s = pair_bind(model, g, states);
    if (!s)
        return -1;
    fc_cuda_ctx *ctx = g->ctx;
    for (int r = 0; r < 2; r++) {
        const float *row = llama_cuda_embd_of(model, g, tokens[r]);
        fc_buffer_from_cpu_at(p->hidden.all, (size_t)r * g->n_embd * sizeof(float), row,
                              (size_t)g->n_embd * sizeof(float));
    }
    const int32_t pos[2] = { states[0]->pos, states[1]->pos };
    fc_buffer_from_cpu_at(p->pos.all, 0, pos, sizeof(pos));
    pair_layers(model, g, p, s);
    norm2(ctx, &p->hidden, g->output_norm, &p->normed, g->n_embd, model->config.rms_norm_eps);
    fc_buffer *row1 = fc_buffer_offset_view(p->logits, (size_t)n * sizeof(float));
    if (!row1)
        return -1;   /* nothing committed: the rows' device KV past pos is unused */
    matvec2(ctx, g, llama_cuda_head(g), &p->normed, p->logits, row1);
    fc_buffer_free_view(row1);
    fc_sync_ctx(ctx);
    fc_buffer_to_cpu_at(p->logits, p->h_logits, 0, need * sizeof(float));
    memcpy(out0, p->h_logits, (size_t)n * sizeof(float));
    memcpy(out1, p->h_logits + n, (size_t)n * sizeof(float));
    g->kv_valid = pos[0] + 1;
    s->valid = pos[1] + 1;
    states[0]->pos++;
    states[1]->pos++;
    g->pair_steps++;
    return 0;
}

#endif /* USE_CUDA */
