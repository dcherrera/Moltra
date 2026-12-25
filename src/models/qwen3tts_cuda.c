/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_cuda.c
 * @brief  The Qwen3-TTS code predictor on the talker's CUDA die (qwen3tts_cp_dev.h): a second, small Qwen3
 *         stack (5 x 1024, GQA 16/8 x 128, q/k norm, SwiGLU) with its own fp32 device KV of 16 positions, new
 *         each frame.
 *
 * One step = one row: small_to_mtp_projection (+ bias) of the row, every layer (RMSNorm, q/k/v, fused q/k norm +
 * NEOX RoPE at the device position, KV append, flash decode, o + residual, SwiGLU + residual), the final norm;
 * then lm_head[k] of that row outside the step. The step reads its row and its position from fixed device
 * buffers, so the same launches form one CUDA graph for every step of every frame (captured on the first step at
 * position 1). Frame start (k = 0) runs two steps (positions 0 and 1) and the head of the second.
 *
 * Weights are uploaded from the attachment's f32 host copies (exact widenings of the BF16 checkpoint) in the
 * talker's format through the dense forward's uploader: f16 (per-tensor f32 when a value does not fit), q8_0, or
 * f32 (for f32 and native). Inputs are host rows (the caller sums the codec embeddings on the host).
 *
 * PN_Q3T_CP_CUDA_RED (build flag, gate only): 1 = attention scale wrong, 2 = no projection bias.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "qwen3tts_cp_dev.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/engine.h"
#include "qwen3tts_model.h"

#ifdef USE_CUDA

#include <math.h>

#include "llama_cuda_internal.h"

#define CP_KV_CAP Q3T_CODEBOOKS   /* 2 frame-start rows + 14 steps */
#define CP_KPS Q3T_CODEBOOKS      /* one decode split holds every position */

#if defined(PN_Q3T_CP_CUDA_RED) && PN_Q3T_CP_CUDA_RED == 1
#define CP_SCALE(hd) (1.0f / sqrtf((float)(hd) * 1.5f))
#else
#define CP_SCALE(hd) (1.0f / sqrtf((float)(hd)))
#endif

typedef struct {
    fc_buffer *in_norm, *post_norm, *q_norm, *k_norm, *k_cache, *v_cache;
    llama_gpu_weight q, k, v, o, gate, up, down;
    pn_qweight hq, hk, hv, ho, hgate, hup, hdown;   /* host views the uploads keep pointers to */
} cp_layer;

typedef struct {
    fc_cuda_ctx *ctx;
    const pn_voc_ops *ops;   /* the attachment's table (where its copies live) */
    int layers, d, td, heads, kv_heads, hd, ffn, vocab;
    float eps, theta;
    cp_layer L[Q3T_MAX_CP_LAYERS];
    llama_gpu_weight proj, head[Q3T_CODEBOOKS - 1];
    pn_qweight hproj, hhead[Q3T_CODEBOOKS - 1];
    fc_buffer *proj_b, *norm;
    fc_buffer *in, *x, *xn, *q, *k, *v, *a, *ao, *g, *u, *f, *logits, *pos, *m_scr, *l_scr, *acc_scr;
    float *host;      /* matvec host-fallback scratch (never used: every weight is on the die) */
    fc_graph *graph;
    int graph_tried;
    int pos_host;
} cp_cuda;

static fc_buffer *alloc_f(cp_cuda *c, size_t n)
{
    return fc_buffer_alloc_ctx(c->ctx, n * sizeof(float));
}

static void cp_cuda_free(void *vc)
{
    cp_cuda *c = vc;
    if (!c)
        return;
    for (int i = 0; i < c->layers; i++) {
        cp_layer *L = &c->L[i];
        fc_buffer *b[] = { L->in_norm, L->post_norm, L->q_norm, L->k_norm, L->k_cache, L->v_cache,
                           L->q.bytes, L->k.bytes, L->v.bytes, L->o.bytes, L->gate.bytes, L->up.bytes,
                           L->down.bytes };
        for (size_t j = 0; j < sizeof(b) / sizeof(b[0]); j++)
            fc_buffer_free(b[j]);
    }
    for (int k = 0; k < Q3T_CODEBOOKS - 1; k++)
        fc_buffer_free(c->head[k].bytes);
    fc_buffer *b[] = { c->proj.bytes, c->proj_b, c->norm, c->in, c->x, c->xn, c->q, c->k, c->v, c->a, c->ao,
                       c->g, c->u, c->f, c->logits, c->pos, c->m_scr, c->l_scr, c->acc_scr };
    for (size_t j = 0; j < sizeof(b) / sizeof(b[0]); j++)
        fc_buffer_free(b[j]);
    if (c->graph)
        fc_graph_free(c->graph);
    free(c->host);
    free(c);
}

/* The attachment's copy of b as host floats: its own memory on the CPU table, else read back through the
 * table (the codec's CUDA table runs in its own context; its device memory is not this one's). Caller frees
 * *tmp. */
static const float *host_of(cp_cuda *c, const pn_vbuf *b, float **tmp)
{
    *tmp = NULL;
    if (c->ops == pn_voc_ops_cpu())
        return b->ptr;
    if (!(*tmp = malloc(sizeof(float) * b->count)) || c->ops->download(*tmp, b, b->count) != 0) {
        free(*tmp);
        *tmp = NULL;
    }
    return *tmp;
}

static int up_w(cp_cuda *c, llama_gpu_weight *g, pn_qweight *h, const pn_vbuf *b, int rows, int cols,
                pn_llama_gpu_format fmt)
{
    float *tmp = NULL;
    const float *src = b->ptr && b->count == (size_t)rows * cols ? host_of(c, b, &tmp) : NULL;
    if (!src)
        return -1;
    *h = (pn_qweight){ .data = src, .type = GGUF_QUANT_F32, .rows = rows, .cols = cols,
                       .row_stride = (size_t)cols * sizeof(float) };
    int rc = llama_gpu_weight_upload(c->ctx, g, h, fmt) == 0 && g->bytes ? 0 : -1;
    if (tmp) {
        free(tmp);
        h->data = NULL;
    }
    return rc;
}

static fc_buffer *up_v(cp_cuda *c, const pn_vbuf *b, int n)
{
    float *tmp = NULL;
    const float *src = b->ptr && b->count == (size_t)n ? host_of(c, b, &tmp) : NULL;
    fc_buffer *d = src ? llama_gpu_vec_upload(c->ctx, src, n) : NULL;
    free(tmp);
    return d;
}

/* The attachment's copy of a matrix, released once this die holds it (generation never reads it again: the
 * code predictor runs here); its upload's host view is cleared with it. */
static void drop_copy(pn_q3tts_model *m, pn_vbuf *b, pn_qweight *h)
{
    for (int i = 0; b->ptr && i < m->n_owned; i++)
        if (m->owned[i].ptr == b->ptr) {
            m->ops->release(&m->owned[i]);
            m->owned[i] = (pn_vbuf){ 0 };
            break;
        }
    *b = (pn_vbuf){ 0 };
    h->data = NULL;
}

/* The step body: row in c->in at position c->pos -> final-normed hidden in c->xn. No host sync inside. */
static void cp_body(cp_cuda *c)
{
    fc_cuda_ctx *ctx = c->ctx;
    llama_gpu_matvec(ctx, &c->proj, c->in, c->x, c->host, c->host);
#if !(defined(PN_Q3T_CP_CUDA_RED) && PN_Q3T_CP_CUDA_RED == 2)
    fc_add_ctx(ctx, c->x, c->proj_b, c->x, c->d);
#endif
    for (int i = 0; i < c->layers; i++) {
        cp_layer *L = &c->L[i];
        fc_rms_norm_ctx(ctx, c->x, L->in_norm, c->xn, c->d, c->eps);
        llama_gpu_matvec(ctx, &L->q, c->xn, c->q, c->host, c->host);
        llama_gpu_matvec(ctx, &L->k, c->xn, c->k, c->host, c->host);
        llama_gpu_matvec(ctx, &L->v, c->xn, c->v, c->host, c->host);
        fc_attn_qknorm_rope_dpos_ctx(ctx, c->q, c->k, L->q_norm, L->k_norm, c->heads, c->kv_heads, c->hd, c->eps,
                                     c->hd, c->pos, c->theta);
        fc_attn_kv_append_dev_ctx(ctx, c->k, c->v, L->k_cache, L->v_cache, c->kv_heads, c->hd, CP_KV_CAP, c->pos);
        fc_attn_flash_decode_dev_ctx(ctx, c->q, L->k_cache, L->v_cache, c->m_scr, c->l_scr, c->acc_scr, c->a,
                                     c->heads, c->kv_heads, c->hd, CP_KV_CAP, c->pos, CP_KPS, 1, 0, 0,
                                     CP_SCALE(c->hd));
        llama_gpu_matvec(ctx, &L->o, c->a, c->ao, c->host, c->host);
        fc_add_ctx(ctx, c->x, c->ao, c->x, c->d);
        fc_rms_norm_ctx(ctx, c->x, L->post_norm, c->xn, c->d, c->eps);
        llama_gpu_matvec(ctx, &L->gate, c->xn, c->g, c->host, c->host);
        llama_gpu_matvec(ctx, &L->up, c->xn, c->u, c->host, c->host);
        fc_moe_silu_mul_ctx(ctx, c->g, c->u, c->g, c->ffn);
        llama_gpu_matvec(ctx, &L->down, c->g, c->f, c->host, c->host);
        fc_add_ctx(ctx, c->x, c->f, c->x, c->d);
    }
    fc_rms_norm_ctx(ctx, c->x, c->norm, c->xn, c->d, c->eps);
}

/* The body through its graph (captured once, at the first step past position 0), else directly. */
static void cp_body_graph(cp_cuda *c)
{
    if (c->graph && fc_graph_launch(c->graph) == 0)
        return;
    if (c->graph) {   /* a replay that fails: run directly from now on */
        fc_graph_free(c->graph);
        c->graph = NULL;
    } else if (!c->graph_tried && c->pos_host >= 1 && !getenv("PN_Q3T_CP_NO_GRAPH")) {
        c->graph_tried = 1;
        if (fc_graph_begin_ctx(c->ctx) == 0) {
            cp_body(c);
            fc_graph *g = fc_graph_end_ctx(c->ctx);
            if (g && fc_graph_launch(g) == 0) {
                c->graph = g;
                fprintf(stderr, "qwen3tts: code predictor step graph captured: %zu kernel launches per step "
                        "(%d layers) + 1 head\n", fc_graph_node_count(g, 0), c->layers);
                return;
            }
            if (g)
                fc_graph_free(g);
        }
    }
    cp_body(c);
}

static int cp_cuda_step(void *vc, int k, const float *rows, int n, float *logits)
{
    cp_cuda *c = vc;
    if (!c || k < 0 || k >= Q3T_CODEBOOKS - 1 || n != (k == 0 ? 2 : 1) || !rows || !logits)
        return -1;
    if (k == 0)
        c->pos_host = 0;
    for (int i = 0; i < n; i++) {
        if (c->pos_host >= CP_KV_CAP)
            return -1;
        int32_t p = c->pos_host;
        /* synchronous copies on a blocking stream: ordered after the previous step's launches */
        fc_buffer_from_cpu(c->in, rows + (size_t)i * c->td);
        fc_buffer_from_cpu_n(c->pos, &p, sizeof(p));
        cp_body_graph(c);
        c->pos_host++;
    }
    llama_gpu_matvec(c->ctx, &c->head[k], c->xn, c->logits, c->host, c->host);
    fc_sync_ctx(c->ctx);
    fc_buffer_to_cpu(c->logits, logits);
    return 0;
}

int pn_q3tts_cuda_attach(pn_model *model, char *err, size_t err_cap)
{
    pn_q3tts_model *m = model ? model->tts : NULL;
    pn_llama_gpu *tg = model ? model->gpu : NULL;
    if (!m || !tg || model->forward != pn_llama_forward_cuda || !tg->loaded)
        return 0;
    const q3t_code_predictor *cp = &m->cp;
    cp_cuda *c = calloc(1, sizeof(*c));
    q3t_cp_backend *be = calloc(1, sizeof(*be));
    if (!c || !be) {
        free(c);
        free(be);
        snprintf(err, err_cap, "out of memory");
        return -1;
    }
    *c = (cp_cuda){ .ctx = tg->ctx, .ops = m->ops, .layers = cp->layers, .d = cp->d, .td = m->d, .heads = cp->heads,
                    .kv_heads = cp->kv_heads, .hd = cp->head_dim, .ffn = cp->ffn, .vocab = cp->vocab,
                    .eps = cp->eps, .theta = cp->theta };
    pn_llama_gpu_format fmt = tg->format == PN_LLAMA_GPU_NATIVE ? PN_LLAMA_GPU_F32 : tg->format;
    const int qd = c->heads * c->hd, kd = c->kv_heads * c->hd, D = c->d;
    if (c->layers < 1 || c->layers > Q3T_MAX_CP_LAYERS || c->hd % 16 != 0 || c->kv_heads < 1 ||
        c->heads % c->kv_heads != 0 || c->heads / c->kv_heads > 8) {   /* the flash kernels' limits */
        fprintf(stderr, "qwen3tts: code predictor shape (head_dim %d, %d/%d heads) is not for the die; it stays on "
                "the op table\n", c->hd, c->heads, c->kv_heads);
        free(c);
        free(be);
        return 0;
    }
    const char *what = "layer weights";
    int bad = 0;
    for (int i = 0; !bad && i < c->layers; i++) {
        const q3t_cp_layer *H = &cp->layer[i];
        cp_layer *L = &c->L[i];
        bad = up_w(c, &L->q, &L->hq, &H->q, qd, D, fmt) || up_w(c, &L->k, &L->hk, &H->k, kd, D, fmt) ||
              up_w(c, &L->v, &L->hv, &H->v, kd, D, fmt) || up_w(c, &L->o, &L->ho, &H->o, D, qd, fmt) ||
              up_w(c, &L->gate, &L->hgate, &H->gate, c->ffn, D, fmt) ||
              up_w(c, &L->up, &L->hup, &H->up, c->ffn, D, fmt) ||
              up_w(c, &L->down, &L->hdown, &H->down, D, c->ffn, fmt) ||
              !(L->in_norm = up_v(c, &H->in_norm, D)) || !(L->post_norm = up_v(c, &H->post_norm, D)) ||
              !(L->q_norm = up_v(c, &H->q_norm, c->hd)) || !(L->k_norm = up_v(c, &H->k_norm, c->hd)) ||
              !(L->k_cache = alloc_f(c, (size_t)kd * CP_KV_CAP)) || !(L->v_cache = alloc_f(c, (size_t)kd * CP_KV_CAP));
    }
    if (!bad) {
        what = "projection / heads";
        bad = up_w(c, &c->proj, &c->hproj, &cp->proj_w, D, c->td, fmt) || !(c->proj_b = up_v(c, &cp->proj_b, D)) ||
              !(c->norm = up_v(c, &cp->norm, D));
        for (int k = 0; !bad && k < Q3T_CODEBOOKS - 1; k++)
            bad = up_w(c, &c->head[k], &c->hhead[k], &cp->head[k], c->vocab, D, fmt);
    }
    if (!bad) {
        what = "scratch";
        size_t big = (size_t)(qd > c->ffn ? qd : c->ffn) + (size_t)c->td + (size_t)c->vocab;
        bad = !(c->in = alloc_f(c, (size_t)c->td)) || !(c->x = alloc_f(c, (size_t)D)) ||
              !(c->xn = alloc_f(c, (size_t)D)) || !(c->q = alloc_f(c, (size_t)qd)) || !(c->k = alloc_f(c, (size_t)kd)) ||
              !(c->v = alloc_f(c, (size_t)kd)) || !(c->a = alloc_f(c, (size_t)qd)) || !(c->ao = alloc_f(c, (size_t)D)) ||
              !(c->g = alloc_f(c, (size_t)c->ffn)) || !(c->u = alloc_f(c, (size_t)c->ffn)) ||
              !(c->f = alloc_f(c, (size_t)D)) || !(c->logits = alloc_f(c, (size_t)c->vocab)) ||
              !(c->pos = fc_buffer_alloc_ctx(c->ctx, sizeof(int32_t))) ||
              !(c->m_scr = alloc_f(c, (size_t)c->heads)) || !(c->l_scr = alloc_f(c, (size_t)c->heads)) ||
              !(c->acc_scr = alloc_f(c, (size_t)qd)) || !(c->host = malloc(sizeof(float) * big));
    }
    if (bad) {
        snprintf(err, err_cap, "code predictor on the die: %s did not upload", what);
        cp_cuda_free(c);
        free(be);
        return -1;
    }
    for (int i = 0; i < c->layers; i++) {   /* ~700 MB of f32 the die now holds */
        q3t_cp_layer *H = &m->cp.layer[i];
        cp_layer *L = &c->L[i];
        drop_copy(m, &H->q, &L->hq);
        drop_copy(m, &H->k, &L->hk);
        drop_copy(m, &H->v, &L->hv);
        drop_copy(m, &H->o, &L->ho);
        drop_copy(m, &H->gate, &L->hgate);
        drop_copy(m, &H->up, &L->hup);
        drop_copy(m, &H->down, &L->hdown);
    }
    drop_copy(m, &m->cp.proj_w, &c->hproj);
    for (int k = 0; k < Q3T_CODEBOOKS - 1; k++)
        drop_copy(m, &m->cp.head[k], &c->hhead[k]);
    *be = (q3t_cp_backend){ .ctx = c, .step = cp_cuda_step, .free = cp_cuda_free };
    m->cp_dev = be;
    return 0;
}

#else /* !USE_CUDA */

int pn_q3tts_cuda_attach(pn_model *model, char *err, size_t err_cap)
{
    (void)model;
    (void)err;
    (void)err_cap;
    return 0;
}

#endif /* USE_CUDA */

#ifdef USE_CUDA
#include "vocoder_ops_cuda.h"
#endif

const pn_voc_ops *pn_q3tts_attach_ops(pn_model *model, char *err, size_t err_cap)
{
#ifdef USE_CUDA
    pn_llama_gpu *tg = model ? model->gpu : NULL;
    const char *cpu = getenv("PN_Q3T_CODEC_CPU");
    if (tg && tg->loaded && model->forward == pn_llama_forward_cuda && !(cpu && cpu[0] == '1'))
        return pn_voc_ops_cuda(fc_cuda_ctx_device_id(tg->ctx), err, err_cap);
#else
    (void)model;
    (void)err;
    (void)err_cap;
#endif
    return pn_voc_ops_cpu();
}
