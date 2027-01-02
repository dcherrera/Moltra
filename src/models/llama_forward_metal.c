/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   llama_forward_metal.c
 * @brief  The dense Qwen3 forward on the Apple GPU (see llama_metal.h): the layer of pn_llama_forward with every op
 *         on Metal (RMSNorm, BF16 projections, q/k RMSNorm, NEOX RoPE, KV append into the state's host ring, flash
 *         decode or prefill, SwiGLU, the head), one command buffer per step, prompt rows in blocks of PREFILL_BLOCK.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "llama_metal.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/engine.h"
#include "../core/pn_log.h"
#include "llama.h"

#ifdef USE_METAL

#include "metal/fm_metal.h"

#define PREFILL_BLOCK 512   /* prompt rows per pass: bounds the scratch (~60 MB at 1.7B) */
#define HEAD_SLICE 16384    /* vocabulary rows per head GEMM in pn_llama_prefill_argmax_metal (its widen scratch) */
#define MAX_METAL_MODELS 8

typedef struct {
    fm_bufref wq, wk, wv, wo, wg, wu, wd;
    fm_buffer *attn_norm, *ffn_norm, *q_norm, *k_norm;
} metal_layer;

/* Growable scratch, `rows` rows of every activation. */
typedef struct {
    int rows;
    fm_buffer *x, *xn, *q, *k, *v, *att, *g, *u, *pos;
} metal_scratch;

typedef struct {
    pn_forward_fn cpu_forward;   /* what pn_llama_metal_unload puts back */
    fm_region *region;
    int n_layer, d, n_head, n_kv, hd, n_ff, n_vocab, rope_dim;
    float eps, theta;
    metal_layer *L;
    fm_buffer *out_norm;
    fm_bufref head;
    metal_scratch s;
    fm_buffer *logits, *m_part, *l_part, *acc_part;
    fm_buffer *head_rows;        /* pn_llama_prefill_argmax_metal: rows x HEAD_SLICE logits */
    size_t head_rows_floats;
    size_t part_floats, acc_floats;
    const void *kv_bound;        /* the pn_llama_kv_cache whose rings kw / vw view */
    fm_buffer **kw, **vw;
    long rows_run;               /* rows (prompt rows and steps) this forward has run */
} llama_metal;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static llama_metal *g_live[MAX_METAL_MODELS];

static fm_bufref at(fm_buffer *b, size_t floats)
{
    return fm_bufref_at(b, floats * sizeof(float));
}

static fm_buffer *vec_copy(const float *v, int n)
{
    fm_buffer *b = v && n > 0 ? fm_buffer_alloc((size_t)n * sizeof(float)) : NULL;
    if (b)
        memcpy(fm_buffer_data(b), v, (size_t)n * sizeof(float));
    return b;
}

/* A BF16 matrix inside the mapping, as a bindable range. */
static int bind_bf16(llama_metal *c, const pn_gguf_file *g, const pn_qweight *w, int rows, int cols, fm_bufref *out)
{
    const uint8_t *base = g->mmap_base, *p = w->data;
    size_t bytes = (size_t)rows * (size_t)cols * 2;
    if (w->type != GGUF_QUANT_BF16 || w->rows != rows || w->cols != cols || !p || p < base ||
        (size_t)(p - base) + bytes > g->mmap_size || (w->row_stride && w->row_stride != (size_t)cols * 2))
        return -1;
    return fm_region_bind(c->region, (size_t)(p - base), bytes, out);
}

static void drop_kv(llama_metal *c)
{
    if (!c->kw)
        return;
    fm_sync();
    for (int l = 0; l < c->n_layer; l++) {
        fm_buffer_free(c->kw[l]);
        fm_buffer_free(c->vw[l]);
        c->kw[l] = c->vw[l] = NULL;
    }
    c->kv_bound = NULL;
}

static void scratch_free(metal_scratch *s)
{
    fm_buffer *b[] = { s->x, s->xn, s->q, s->k, s->v, s->att, s->g, s->u, s->pos };
    for (size_t i = 0; i < sizeof b / sizeof b[0]; i++)
        fm_buffer_free(b[i]);
    memset(s, 0, sizeof(*s));
}

static void ctx_free(llama_metal *c)
{
    if (!c)
        return;
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < MAX_METAL_MODELS; i++)
        if (g_live[i] == c)
            g_live[i] = NULL;
    pthread_mutex_unlock(&g_lock);
    drop_kv(c);
    free(c->kw);
    free(c->vw);
    for (int l = 0; c->L && l < c->n_layer; l++) {
        fm_buffer_free(c->L[l].attn_norm);
        fm_buffer_free(c->L[l].ffn_norm);
        fm_buffer_free(c->L[l].q_norm);
        fm_buffer_free(c->L[l].k_norm);
    }
    free(c->L);
    scratch_free(&c->s);
    fm_buffer_free(c->out_norm);
    fm_buffer_free(c->logits);
    fm_buffer_free(c->head_rows);
    fm_buffer_free(c->m_part);
    fm_buffer_free(c->l_part);
    fm_buffer_free(c->acc_part);
    fm_region_close(c->region);
    free(c);
}

static int grow_scratch(llama_metal *c, int rows)
{
    if (c->s.rows >= rows)
        return 0;
    fm_sync();
    scratch_free(&c->s);
    size_t r = (size_t)rows, qd = (size_t)c->n_head * c->hd, kd = (size_t)c->n_kv * c->hd;
    metal_scratch *s = &c->s;
    s->x = fm_buffer_alloc(r * c->d * 4);
    s->xn = fm_buffer_alloc(r * c->d * 4);
    s->q = fm_buffer_alloc(r * qd * 4);
    s->k = fm_buffer_alloc(r * kd * 4);
    s->v = fm_buffer_alloc(r * kd * 4);
    s->att = fm_buffer_alloc(r * qd * 4);
    s->g = fm_buffer_alloc(r * c->n_ff * 4);
    s->u = fm_buffer_alloc(r * c->n_ff * 4);
    s->pos = fm_buffer_alloc(r * 4);
    if (!s->x || !s->xn || !s->q || !s->k || !s->v || !s->att || !s->g || !s->u || !s->pos) {
        scratch_free(s);
        return -1;
    }
    s->rows = rows;
    return 0;
}

/* Views of the state's host KV rings (no copy); re-made when another state's cache comes in. */
static int bind_kv(llama_metal *c, const pn_state *st, int *max_seq)
{
    const pn_llama_kv_cache *kv = st->kv_cache;
    if (!kv || kv->n_layers != c->n_layer || kv->kv_device)
        return -1;
    *max_seq = kv->max_seq;
    if (c->kv_bound == kv)
        return 0;
    drop_kv(c);
    size_t bytes = (size_t)c->n_kv * (size_t)kv->max_seq * (size_t)c->hd * sizeof(float);
    for (int l = 0; l < c->n_layer; l++) {
        c->kw[l] = fm_buffer_map_no_copy(kv->k_cache[l]->data, bytes);
        c->vw[l] = fm_buffer_map_no_copy(kv->v_cache[l]->data, bytes);
        if (!c->kw[l] || !c->vw[l]) {
            pn_logf("llama metal: the KV ring is not page aligned (no zero-copy view)\n");
            drop_kv(c);
            return -1;
        }
    }
    c->kv_bound = kv;
    return 0;
}

/* The decode split's scratch for seq_len keys. */
static int decode_plan(llama_metal *c, int seq_len, int *split_len)
{
    int splits = fm_attn_decode_plan(seq_len, c->n_kv, 0, split_len);
    size_t mf = 0, af = 0;
    fm_attn_decode_scratch_floats(c->n_head, c->hd, splits, &mf, &af);
    if (splits <= 0)
        return -1;
    if (mf > c->part_floats || af > c->acc_floats) {
        fm_sync();
        fm_buffer_free(c->m_part);
        fm_buffer_free(c->l_part);
        fm_buffer_free(c->acc_part);
        c->m_part = fm_buffer_alloc(mf * 4);
        c->l_part = fm_buffer_alloc(mf * 4);
        c->acc_part = fm_buffer_alloc(af * 4);
        c->part_floats = c->m_part && c->l_part && c->acc_part ? mf : 0;
        c->acc_floats = c->part_floats ? af : 0;
        if (!c->part_floats)
            return -1;
    }
    return splits;
}

/* One layer over n rows at positions pos0 .. pos0 + n - 1 (s->x in, s->x out). n == 1 = the decode form. */
static int layer(llama_metal *c, int l, int n, int pos0, int max_seq)
{
    metal_layer *L = &c->L[l];
    metal_scratch *s = &c->s;
    int qd = c->n_head * c->hd, kd = c->n_kv * c->hd, groups = c->n_head / c->n_kv;
    float scale = 1.0f / sqrtf((float)c->hd);
    fm_bufref x = at(s->x, 0), xn = at(s->xn, 0), q = at(s->q, 0), k = at(s->k, 0), v = at(s->v, 0);
    fm_bufref att = at(s->att, 0), g = at(s->g, 0), u = at(s->u, 0), kc = at(c->kw[l], 0), vc = at(c->vw[l], 0);
    fm_rms_norm_nx(s->x, L->attn_norm, s->xn, n, c->d, c->eps);
    if (n == 1) {
        fm_matvec_bf16(L->wq, xn, xn, q, qd, c->d, 0);
        fm_matvec_bf16(L->wk, xn, xn, k, kd, c->d, 0);
        fm_matvec_bf16(L->wv, xn, xn, v, kd, c->d, 0);
    } else {
        fm_gemm_bf16(xn, L->wq, xn, q, n, qd, c->d, 0);
        fm_gemm_bf16(xn, L->wk, xn, k, n, kd, c->d, 0);
        fm_gemm_bf16(xn, L->wv, xn, v, n, kd, c->d, 0);
    }
    fm_qk_rms_norm(s->q, L->q_norm, s->q, n * c->n_head, c->hd, c->eps);
    fm_qk_rms_norm(s->k, L->k_norm, s->k, n * c->n_kv, c->hd, c->eps);
    fm_rope_neox_partial_pos(s->q, s->pos, n, c->n_head, c->hd, c->rope_dim, c->theta);
    fm_rope_neox_partial_pos(s->k, s->pos, n, c->n_kv, c->hd, c->rope_dim, c->theta);
    fm_attn_kv_append_at(k, v, kc, vc, n, c->n_kv, c->hd, max_seq, pos0);
    if (n == 1) {
        int split_len = 0, seq_len = pos0 + 1 < max_seq ? pos0 + 1 : max_seq;
        int splits = decode_plan(c, seq_len, &split_len);
        if (splits <= 0)
            return -1;
        fm_attn_flash_decode_at(q, kc, vc, at(c->m_part, 0), at(c->l_part, 0), at(c->acc_part, 0), groups, c->n_kv,
                                c->hd, max_seq, seq_len, splits, split_len, scale);
        fm_attn_flash_decode_reduce_at(at(c->m_part, 0), at(c->l_part, 0), at(c->acc_part, 0), att, c->n_head, c->hd,
                                       splits);
        fm_matvec_bf16(L->wo, att, att, x, c->d, qd, FM_BF16_ACCUMULATE);
    } else {
        fm_attn_flash_prefill_at(q, kc, vc, att, n, groups, c->n_kv, c->hd, max_seq, pos0, scale);
        fm_gemm_bf16(att, L->wo, att, x, n, c->d, qd, FM_BF16_ACCUMULATE);
    }
    fm_rms_norm_nx(s->x, L->ffn_norm, s->xn, n, c->d, c->eps);
    if (n == 1) {
        fm_matvec_bf16(L->wg, xn, xn, g, c->n_ff, c->d, 0);
        fm_matvec_bf16(L->wu, xn, xn, u, c->n_ff, c->d, 0);
    } else {
        fm_gemm_bf16(xn, L->wg, xn, g, n, c->n_ff, c->d, 0);
        fm_gemm_bf16(xn, L->wu, xn, u, n, c->n_ff, c->d, 0);
    }
    if (fm_swiglu(g, u, g, (size_t)n * (size_t)c->n_ff) != 0)
        return -1;
    if (n == 1)
        fm_matvec_bf16(L->wd, g, g, x, c->d, c->n_ff, FM_BF16_ACCUMULATE);
    else
        fm_gemm_bf16(g, L->wd, g, x, n, c->d, c->n_ff, FM_BF16_ACCUMULATE);
    return 0;
}

/* Rows [0, n) of the input in s->x: row r = embd_rows[r] or the token's embedding. */
static void load_rows(const llama_metal *c, const pn_llama_qweights *qw, const uint32_t *tokens,
                      const float *const *embd_rows, int n, int pos0)
{
    float *x = fm_buffer_data(c->s.x);
    int32_t *pos = fm_buffer_data(c->s.pos);
    for (int r = 0; r < n; r++) {
        if (embd_rows && embd_rows[r])
            memcpy(x + (size_t)r * c->d, embd_rows[r], (size_t)c->d * sizeof(float));
        else
            pn_llama_embd_row(qw, tokens[r], x + (size_t)r * c->d);
        pos[r] = pos0 + r;
    }
}

/* n rows at state->pos through every layer; with `logits` the last row's final norm + head. 0, or -1. */
static int run_rows(pn_model *m, llama_metal *c, const uint32_t *tokens, const float *const *embd_rows, int n,
                    pn_state *st, int want_logits)
{
    int max_seq = 0, pos0 = st->pos;
    if (n <= 0 || bind_kv(c, st, &max_seq) != 0 || grow_scratch(c, n) != 0 || (n > 1 && pos0 + n > max_seq))
        return -1;
    fm_sync();   /* the previous pass no longer reads the inputs */
    load_rows(c, m->weights, tokens, embd_rows, n, pos0);
    for (int l = 0; l < c->n_layer; l++)
        if (layer(c, l, n, pos0, max_seq) != 0) {
            fm_sync();
            return -1;
        }
    if (want_logits) {
        size_t last = (size_t)(n - 1) * (size_t)c->d;
        fm_rms_norm_nx(c->s.x, c->out_norm, c->s.xn, n, c->d, c->eps);
        fm_matvec_bf16(c->head, at(c->s.xn, last), at(c->s.xn, last), at(c->logits, 0), c->n_vocab, c->d, 0);
    }
    fm_sync();
    st->pos = pos0 + n;
    c->rows_run += n;
    return 0;
}

static tm_tensor *logits_out(llama_metal *c, int n, pn_state *st)
{
    if (st->hidden_out)
        memcpy(st->hidden_out, (const float *)fm_buffer_data(c->s.xn) + (size_t)(n - 1) * c->d,
               (size_t)c->d * sizeof(float));
    int64_t shape[] = { c->n_vocab };
    tm_tensor *view = tm_from_data(fm_buffer_data(c->logits), shape, 1, TM_F32);
    tm_tensor *t = view ? tm_clone(view) : NULL;
    tm_free(view);
    return t;
}

static llama_metal *ctx_of(const pn_model *m)
{
    return m ? (llama_metal *)m->metal : NULL;
}

tm_tensor *pn_llama_forward_metal(pn_model *model, uint32_t token, pn_state *state)
{
    llama_metal *c = ctx_of(model);
    if (!c || !state)
        return NULL;
    const float *row = state->embd_override;
    if (run_rows(model, c, &token, row ? &row : NULL, 1, state, 1) != 0)
        return NULL;
    return logits_out(c, 1, state);
}

tm_tensor *pn_llama_prefill_metal(pn_model *model, const uint32_t *tokens, const float *const *embd_rows, int n_tokens,
                                  pn_state *state)
{
    llama_metal *c = ctx_of(model);
    if (!c || !state || !tokens || n_tokens <= 0)
        return NULL;
    for (int r0 = 0; r0 < n_tokens; r0 += PREFILL_BLOCK) {
        int nb = n_tokens - r0 < PREFILL_BLOCK ? n_tokens - r0 : PREFILL_BLOCK, last = r0 + nb == n_tokens;
        if (run_rows(model, c, tokens + r0, embd_rows ? embd_rows + r0 : NULL, nb, state, last) != 0)
            return NULL;
        if (last)
            return logits_out(c, nb, state);
    }
    return NULL;
}

/* The head over s->xn's n rows from row r0 in slices of HEAD_SLICE vocabulary rows (one GEMM each, so the widen
 * scratch stays small): each row's first largest logit, the one argmax over the whole row picks. 0, or -1. */
static int head_argmax(llama_metal *c, int r0, int n, int *argmax)
{
    size_t need = (size_t)n * HEAD_SLICE;
    if (need > c->head_rows_floats) {
        fm_sync();
        fm_buffer_free(c->head_rows);
        c->head_rows = fm_buffer_alloc(need * sizeof(float));
        c->head_rows_floats = c->head_rows ? need : 0;
        if (!c->head_rows)
            return -1;
    }
    float *best = malloc((size_t)n * sizeof(float));
    if (!best)
        return -1;
    const float *y = fm_buffer_data(c->head_rows);
    for (int v0 = 0; v0 < c->n_vocab; v0 += HEAD_SLICE) {
        int vn = c->n_vocab - v0 < HEAD_SLICE ? c->n_vocab - v0 : HEAD_SLICE;
        fm_bufref w = c->head;
        w.offset += (size_t)v0 * (size_t)c->d * 2;   /* BF16 rows */
        fm_bufref xr = at(c->s.xn, (size_t)r0 * (size_t)c->d);
        fm_gemm_bf16(xr, w, xr, at(c->head_rows, 0), n, vn, c->d, 0);
        fm_sync();
        for (int r = 0; r < n; r++) {
            const float *row = y + (size_t)r * (size_t)vn;
            int bi = v0 == 0 ? 0 : argmax[r];
            float bv = v0 == 0 ? row[0] : best[r];
            for (int i = 0; i < vn; i++)
                if (row[i] > bv) {
                    bv = row[i];
                    bi = v0 + i;
                }
            argmax[r] = bi;
            best[r] = bv;
        }
    }
    free(best);
    return 0;
}

int pn_llama_prefill_argmax_metal(pn_model *model, const uint32_t *tokens, const float *const *embd_rows,
                                  int n_tokens, int from, pn_state *state, int *argmax)
{
    llama_metal *c = ctx_of(model);
    if (!c || !state || !tokens || !argmax || n_tokens <= 0 || from < 0 || from >= n_tokens)
        return -1;
    for (int r0 = 0; r0 < n_tokens; r0 += PREFILL_BLOCK) {
        int nb = n_tokens - r0 < PREFILL_BLOCK ? n_tokens - r0 : PREFILL_BLOCK;
        if (run_rows(model, c, tokens + r0, embd_rows ? embd_rows + r0 : NULL, nb, state, 0) != 0)
            return -1;
        int lo = from > r0 ? from - r0 : 0;   /* the block's first row that wants its greedy token */
        if (lo >= nb)
            continue;
        fm_rms_norm_nx(c->s.x, c->out_norm, c->s.xn, nb, c->d, c->eps);
        if (head_argmax(c, lo, nb - lo, argmax + r0 + lo - from) != 0)
            return -1;
    }
    return 0;
}

int pn_llama_metal_upload(pn_model *model, char *err, size_t err_cap)
{
    const char *off = getenv("PN_METAL_DISABLE");
    pn_llama_qweights *qw = model ? model->weights : NULL;
    pn_config *cfg = model ? &model->config : NULL;
    if (off && strcmp(off, "1") == 0) {
        snprintf(err, err_cap, "disabled by PN_METAL_DISABLE=1");
        return -1;
    }
    if (!qw || !qw->is_quantized || model->metal || cfg->arch != PN_ARCH_QWEN3 ||
        pn_arch_rope_type(cfg->arch) != PN_ROPE_NEOX || !cfg->qk_norm ||   /* the Metal RoPE is NEOX only */
        cfg->n_experts > 0 || !qw->gguf || !qw->gguf->mmap_base || model->forward != pn_llama_forward) {
        snprintf(err, err_cap, "the decoder is not a dense Qwen3 on the CPU path");
        return -1;
    }
    if (fm_init() != 0 || !fm_available() || !fm_shaders_available()) {
        snprintf(err, err_cap, "no Metal device, or its shaders did not build");
        return -1;
    }
    fm_set_auto_batch(true);
    llama_metal *c = calloc(1, sizeof(*c));
    int hd = pn_head_dim(cfg), rc = -1;
    if (!c)
        return -1;
    *c = (llama_metal){ .cpu_forward = model->forward, .n_layer = cfg->n_layer, .d = cfg->n_embd, .n_head = cfg->n_head,
                        .n_kv = cfg->n_kv_head, .hd = hd, .n_ff = cfg->n_ff, .n_vocab = cfg->n_vocab,
                        .rope_dim = cfg->rope_dim, .eps = cfg->rms_norm_eps, .theta = cfg->rope_theta };
    c->region = fm_region_open(qw->gguf->mmap_base, qw->gguf->mmap_size, 0);
    c->L = calloc((size_t)c->n_layer, sizeof(*c->L));
    c->kw = calloc((size_t)c->n_layer, sizeof(*c->kw));
    c->vw = calloc((size_t)c->n_layer, sizeof(*c->vw));
    if (!c->region || !c->L || !c->kw || !c->vw || hd % 32 != 0 || c->n_head % c->n_kv != 0 ||
        c->n_head / c->n_kv > FM_ATTN_MAX_GROUPS) {
        snprintf(err, err_cap, "the model's shapes or mapping do not fit the Metal kernels");
        goto out;
    }
    const pn_gguf_file *g = qw->gguf;
    int qd = c->n_head * hd, kd = c->n_kv * hd;
    for (int l = 0; l < c->n_layer; l++) {
        const pn_llama_qlayer *q = &qw->layers[l];
        metal_layer *L = &c->L[l];
        if (q->bq || q->bk || q->bv || q->bo || !q->attn_q_norm || !q->attn_k_norm ||
            bind_bf16(c, g, &q->wq, qd, c->d, &L->wq) || bind_bf16(c, g, &q->wk, kd, c->d, &L->wk) ||
            bind_bf16(c, g, &q->wv, kd, c->d, &L->wv) || bind_bf16(c, g, &q->wo, c->d, qd, &L->wo) ||
            bind_bf16(c, g, &q->w_gate, c->n_ff, c->d, &L->wg) || bind_bf16(c, g, &q->w_up, c->n_ff, c->d, &L->wu) ||
            bind_bf16(c, g, &q->w_down, c->d, c->n_ff, &L->wd)) {
            snprintf(err, err_cap, "layer %d: a projection is not BF16 in the mapping, or the layer has biases", l);
            goto out;
        }
        if (!(L->attn_norm = vec_copy(q->attn_norm, c->d)) || !(L->ffn_norm = vec_copy(q->ffn_norm, c->d)) ||
            !(L->q_norm = vec_copy(q->attn_q_norm, hd)) || !(L->k_norm = vec_copy(q->attn_k_norm, hd))) {
            snprintf(err, err_cap, "out of memory copying the norms");
            goto out;
        }
    }
    if (bind_bf16(c, g, &qw->output, c->n_vocab, c->d, &c->head) != 0) {
        snprintf(err, err_cap, "the LM head is not BF16 in the mapping");
        goto out;
    }
    if (!(c->out_norm = vec_copy(qw->output_norm, c->d)) ||
        !(c->logits = fm_buffer_alloc((size_t)c->n_vocab * sizeof(float))) || grow_scratch(c, 1) != 0) {
        snprintf(err, err_cap, "out of memory");
        goto out;
    }
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < MAX_METAL_MODELS && rc != 0; i++)
        if (!g_live[i]) {
            g_live[i] = c;
            rc = 0;
        }
    pthread_mutex_unlock(&g_lock);
    if (rc != 0)
        snprintf(err, err_cap, "too many models on Metal");
out:
    if (rc != 0) {
        ctx_free(c);
        return -1;
    }
    model->metal = c;
    model->forward = pn_llama_forward_metal;
    return 0;
}

void pn_llama_metal_unload(pn_model *model)
{
    llama_metal *c = ctx_of(model);
    if (!c)
        return;
    model->forward = c->cpu_forward;
    model->metal = NULL;
    ctx_free(c);
}

int pn_llama_model_metal_loaded(const pn_model *model)
{
    return model && model->metal && model->forward == pn_llama_forward_metal;
}

long pn_llama_metal_rows(const pn_model *model)
{
    const llama_metal *c = ctx_of(model);
    return c ? c->rows_run : 0;
}

void pn_llama_metal_kv_forget(const void *kv_cache)
{
    if (!kv_cache)
        return;
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < MAX_METAL_MODELS; i++)
        if (g_live[i] && g_live[i]->kv_bound == kv_cache)
            drop_kv(g_live[i]);
    pthread_mutex_unlock(&g_lock);
}

#else /* !USE_METAL */

int pn_llama_metal_upload(pn_model *model, char *err, size_t err_cap)
{
    (void)model;
    snprintf(err, err_cap, "this build has no Metal (USE_METAL=1)");
    return -1;
}

void pn_llama_metal_unload(pn_model *model)
{
    (void)model;
}

int pn_llama_model_metal_loaded(const pn_model *model)
{
    (void)model;
    return 0;
}

long pn_llama_metal_rows(const pn_model *model)
{
    (void)model;
    return 0;
}

tm_tensor *pn_llama_forward_metal(pn_model *model, uint32_t token, pn_state *state)
{
    (void)model;
    (void)token;
    (void)state;
    return NULL;
}

tm_tensor *pn_llama_prefill_metal(pn_model *model, const uint32_t *tokens, const float *const *embd_rows, int n_tokens,
                                  pn_state *state)
{
    (void)model;
    (void)tokens;
    (void)embd_rows;
    (void)n_tokens;
    (void)state;
    return NULL;
}

void pn_llama_metal_kv_forget(const void *kv_cache)
{
    (void)kv_cache;
}


int pn_llama_prefill_argmax_metal(pn_model *model, const uint32_t *tokens, const float *const *embd_rows,
                                  int n_tokens, int from, pn_state *state, int *argmax)
{
    (void)model;
    (void)tokens;
    (void)embd_rows;
    (void)n_tokens;
    (void)from;
    (void)state;
    (void)argmax;
    return -1;
}

#endif /* USE_METAL */
