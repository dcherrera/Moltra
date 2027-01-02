/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file llama_cuda_attn.c
 * @brief On-die attention for the single-die CUDA dense forward (Qwen3): the device KV
 *        cache, one decode step, and its CUDA graph.
 * @status complete
 * @issues None
 * @todo None
 *
 * KV: per layer an fp32 [n_kv_head][kv_cap][head_dim] cache on the die (the layout the
 * flash kernels and the host tensors share). kv_cap grows by doubling up to the state's
 * max_seq, re-laying the rows out. While the device holds a state's KV the state's
 * pn_llama_kv_cache points at it (kv_device + kv_move), so a snapshot reads the device.
 * Positions at or past max_seq (the CPU path's ring) hand the KV back to the host and the
 * forward takes the host arm from then on.
 *
 * Decode step per layer: RMSNorm, q/k/v matvecs, fused q/k RMSNorm + NEOX RoPE at the
 * device position, KV append, split flash decode, o projection + residual, SwiGLU FFN +
 * residual; then the final norm and the LM head. Every position comes from d_pos, so the
 * same launches form a reusable CUDA graph (captured once per kv_cap).
 *
 * Several sequences (pn_llama_kv_sets, n > 1): up to n states keep their KV on the die. The
 * active one is in pn_llama_gpu's fields; binding a parked one swaps it in (buffers, cap, rows
 * and its own decode graph: no copy), the active one parked in its place. A parked cache's
 * hooks name its set, so a snapshot reads that set's rows. Past n the set used longest ago is
 * handed back to its host ring, as the one-set path does on every switch.
 */
#include "llama_cuda_internal.h"
#include "llama_cuda_prof.h"

#ifdef USE_CUDA

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LLAMA_CUDA_KV_MIN_CAP 1024
#define LLAMA_CUDA_KPS 128           /* keys per decode split (the qwen35 default) */
#define LLAMA_CUDA_SPLITS_CAP 64     /* fixed split grid: graph-stable */
#define LLAMA_CUDA_MAX_GROUPS 8      /* flash kernels' GQA limit */
#define LLAMA_CUDA_KV_FP32 0         /* FC_KV_FP32 */

#if defined(PN_LLAMA_CUDA_RED) && PN_LLAMA_CUDA_RED == 1   /* red: decode attention scale wrong */
#define LLAMA_CUDA_DECODE_SCALE(hd) (1.0f / sqrtf((float)(hd) * 1.5f))
#else
#define LLAMA_CUDA_DECODE_SCALE(hd) (1.0f / sqrtf((float)(hd)))
#endif

static int env_off(const char *name)
{
    const char *v = getenv(name);
    return v && v[0] == '0';
}

int llama_cuda_on_die_eligible(const pn_model *model, const pn_llama_gpu *g)
{
    const pn_config *cfg = &model->config;
    const pn_llama_qweights *qw = (const pn_llama_qweights *)model->weights;
    const char *host = getenv("PN_LLAMA_CUDA_HOST_ATTN");
    int hd = pn_head_dim(cfg);
    /* A Qwen3-ASR decoder or a Qwen3-TTS talker is still PN_ARCH_QWEN3_ASR / _TTS at upload (the
     * engine remaps it after). */
    int qwen3 = cfg->arch == PN_ARCH_QWEN3 || cfg->arch == PN_ARCH_QWEN3_ASR ||
                cfg->arch == PN_ARCH_QWEN3_TTS;
    /* The on-die kernels rotate NEOX only (fc_rope_neox_partial_nx). */
    if ((host && host[0] == '1') || !qwen3 || pn_arch_rope_type(cfg->arch) != PN_ROPE_NEOX || hd % 16 != 0 ||
        cfg->n_kv_head <= 0 || cfg->n_head % cfg->n_kv_head != 0 ||
        cfg->n_head / cfg->n_kv_head > LLAMA_CUDA_MAX_GROUPS)
        return 0;
    for (int i = 0; i < qw->n_layers; i++) {
        const pn_llama_qlayer *l = &qw->layers[i];
        if (!l->attn_q_norm || !l->attn_k_norm || l->bq || l->bk || l->bv || l->bo)
            return 0;
    }
    return fc_attn_flash_available_ctx(g->ctx) && fc_attn_decode_graph_available_ctx(g->ctx, 0) &&
           fc_qsa_dpos_available_ctx(g->ctx, LLAMA_CUDA_KV_FP32);
}

int llama_cuda_on_die_setup(pn_model *model, pn_llama_gpu *g)
{
    const pn_config *cfg = &model->config;
    pn_llama_qweights *qw = (pn_llama_qweights *)model->weights;
    int hd = pn_head_dim(cfg);
    for (int i = 0; i < g->n_layers; i++) {
        g->layers[i].q_norm = llama_gpu_vec_upload(g->ctx, qw->layers[i].attn_q_norm, hd);
        g->layers[i].k_norm = llama_gpu_vec_upload(g->ctx, qw->layers[i].attn_k_norm, hd);
        if (!g->layers[i].q_norm || !g->layers[i].k_norm)
            return -1;
    }
    g->kps = LLAMA_CUDA_KPS;
    g->splits_cap = LLAMA_CUDA_SPLITS_CAP;
    size_t ms = (size_t)cfg->n_head * g->splits_cap * sizeof(float);
    g->d_pos = fc_buffer_alloc_ctx(g->ctx, sizeof(int));
    g->m_scr = fc_buffer_alloc_ctx(g->ctx, ms);
    g->l_scr = fc_buffer_alloc_ctx(g->ctx, ms);
    g->acc_scr = fc_buffer_alloc_ctx(g->ctx, ms * hd);
    if (!g->d_pos || !g->m_scr || !g->l_scr || !g->acc_scr)
        return -1;
    g->graph_on = !env_off("PN_LLAMA_CUDA_GRAPH");
    g->on_die = 1;
    return 0;
}

static void free_kv_buffers(pn_llama_gpu *g)
{
    for (int i = 0; g->layers && i < g->n_layers; i++) {
        fc_buffer_free(g->layers[i].k_cache);
        fc_buffer_free(g->layers[i].v_cache);
        g->layers[i].k_cache = g->layers[i].v_cache = NULL;
    }
    g->kv_cap = 0;
}

static void parked_free(pn_llama_gpu *g, int hand_back);

void llama_cuda_on_die_free(pn_llama_gpu *g)
{
    llama_cuda_pair_free(g);
    parked_free(g, 1);   /* every parked sequence back to its host ring, as the active one */
    free_kv_buffers(g);
    for (int i = 0; g->layers && i < g->n_layers; i++) {
        fc_buffer_free(g->layers[i].q_norm);
        fc_buffer_free(g->layers[i].k_norm);
    }
    if (g->graph)
        fc_graph_free(g->graph);
    g->graph = NULL;
    fc_buffer_free(g->d_pos);
    fc_buffer_free(g->d_pos_multi);
    fc_buffer_free(g->m_scr);
    fc_buffer_free(g->l_scr);
    fc_buffer_free(g->acc_scr);
    llama_cuda_batch_free(&g->batch);
    free(g->h_rows);
}


/* Bytes of one head's rows [0, n) and the head's offset in a cache of `cap` positions. */
static size_t head_bytes(const pn_llama_gpu *g, int n) { return (size_t)n * g->head_dim * sizeof(float); }
static size_t head_off(const pn_llama_gpu *g, int h, int cap) { return (size_t)h * cap * g->head_dim * sizeof(float); }

/* One buffer's rows [0, n) (a cache of `cap` positions) to or from a packed host [head][position][dim] array. */
static void rows_move(const pn_llama_gpu *g, fc_buffer *buf, int cap, int n, float *rows, int to_device)
{
    for (int h = 0; h < g->n_kv_head; h++) {
        float *packed = rows + (size_t)h * n * g->head_dim;
        if (to_device)
            fc_buffer_from_cpu_at(buf, head_off(g, h, cap), packed, head_bytes(g, n));
        else
            fc_buffer_to_cpu_at(buf, packed, head_off(g, h, cap), head_bytes(g, n));
    }
}

/* The cache's kv_move hook: one layer's K or V rows [0, n) between the device and a packed
 * host [head][position][dim] array. */
static int kv_move(void *device, int layer, int values, int n, float *rows, int capture)
{
    pn_llama_gpu *g = device;
    if (!g || !g->kv_bound || layer < 0 || layer >= g->n_layers || n < 0 || n > g->kv_max)
        return -1;
    if (!capture && n > g->kv_cap && llama_cuda_kv_bind(NULL, g, NULL, n) != 0)
        return -1;
    if (capture && n > g->kv_valid)
        return -1;   /* rows the device never held */
    fc_buffer *buf = values ? g->layers[layer].v_cache : g->layers[layer].k_cache;
    if (!buf)
        return -1;
    rows_move(g, buf, g->kv_cap, n, rows, !capture);
    if (!capture)
        g->kv_valid = n;
    return 0;
}

/* pn_llama_kv_cache_free: that cache is going away; never touch it again. */
static void kv_forget(void *device, void *cache)
{
    pn_llama_gpu *g = device;
    if (g && g->kv_bound == cache) {
        g->kv_bound = NULL;
        g->kv_valid = 0;
    }
}

/* Grow every layer's device cache to hold `need` positions (doubling, at most kv_max),
 * keeping rows [0, kv_valid). All or nothing: on a failed allocation the old caches stay.
 * Drops the decode graph (its launches name the old cap). */
static int kv_ensure_cap(pn_llama_gpu *g, int need)
{
    if (need <= g->kv_cap)
        return 0;
    int cap = g->kv_cap ? g->kv_cap : LLAMA_CUDA_KV_MIN_CAP;
    while (cap < need)
        cap *= 2;
    if (cap > g->kv_max)
        cap = g->kv_max;
    size_t bytes = (size_t)g->n_kv_head * cap * g->head_dim * sizeof(float);
    fc_buffer **nb = calloc((size_t)2 * g->n_layers, sizeof(*nb));
    int ok = nb != NULL;
    for (int i = 0; ok && i < 2 * g->n_layers; i++)
        ok = (nb[i] = fc_buffer_alloc_ctx(g->ctx, bytes)) != NULL;
    if (!ok) {
        for (int i = 0; nb && i < 2 * g->n_layers; i++)
            fc_buffer_free(nb[i]);
        free(nb);
        return -1;
    }
    for (int i = 0; i < g->n_layers; i++) {
        llama_gpu_layer *d = &g->layers[i];
        fc_buffer *k = nb[2 * i], *v = nb[2 * i + 1];
        for (int h = 0; d->k_cache && h < g->n_kv_head && g->kv_valid > 0; h++) {
            fc_buffer_copy_d2d_ctx(g->ctx, k, head_off(g, h, cap), d->k_cache, head_off(g, h, g->kv_cap),
                                   head_bytes(g, g->kv_valid));
            fc_buffer_copy_d2d_ctx(g->ctx, v, head_off(g, h, cap), d->v_cache, head_off(g, h, g->kv_cap),
                                   head_bytes(g, g->kv_valid));
        }
        fc_buffer_free(d->k_cache);
        fc_buffer_free(d->v_cache);
        d->k_cache = k;
        d->v_cache = v;
    }
    free(nb);
    g->kv_cap = cap;
    return 0;
}

/* Copy rows [0, n) between the bound cache's host tensors ([n_kv][max_seq][dim]) and the
 * device: up (to_device 1) or back. */
static void kv_host_rows(pn_llama_gpu *g, pn_llama_kv_cache *kv, int n, int to_device)
{
    for (int i = 0; i < g->n_layers && n > 0; i++)
        for (int vals = 0; vals < 2; vals++) {
            float *host = (float *)(vals ? kv->v_cache[i] : kv->k_cache[i])->data;
            fc_buffer *buf = vals ? g->layers[i].v_cache : g->layers[i].k_cache;
            for (int h = 0; h < g->n_kv_head; h++) {
                float *row0 = host + (size_t)h * kv->max_seq * g->head_dim;
                if (to_device)
                    fc_buffer_from_cpu_at(buf, head_off(g, h, g->kv_cap), row0, head_bytes(g, n));
                else
                    fc_buffer_to_cpu_at(buf, row0, head_off(g, h, g->kv_cap), head_bytes(g, n));
            }
        }
}

int llama_cuda_kv_release(pn_model *model, pn_llama_gpu *g)
{
    (void)model;
    pn_llama_kv_cache *kv = g->kv_bound;
    if (!kv)
        return 0;
    kv_host_rows(g, kv, g->kv_valid, 0);
    g->kv_handbacks++;
    kv->kv_device = NULL;
    kv->kv_move = NULL;
    kv->kv_forget = NULL;
    g->kv_bound = NULL;
    g->kv_valid = 0;
    return 0;
}

/* ---- parked sets (pn_llama_kv_sets) ---- */

static void set_free_buffers(pn_llama_gpu *g, llama_gpu_kvset *s)
{
    for (int i = 0; i < g->n_layers; i++) {
        fc_buffer_free(s->k[i]);
        fc_buffer_free(s->v[i]);
        s->k[i] = s->v[i] = NULL;
    }
    if (s->graph)
        fc_graph_free(s->graph);
    s->graph = NULL;
    s->cap = s->valid = s->max = 0;
}

/* A parked cache's kv_move: as kv_move, on its set's buffers (a restore needs the room it has). */
static int kv_move_parked(void *device, int layer, int values, int n, float *rows, int capture)
{
    llama_gpu_kvset *s = device;
    pn_llama_gpu *g = s ? s->gpu : NULL;
    if (!g || !s->kv || layer < 0 || layer >= g->n_layers || n < 0 || n > (capture ? s->valid : s->cap))
        return -1;
    fc_buffer *buf = values ? s->v[layer] : s->k[layer];
    if (!buf)
        return -1;
    rows_move(g, buf, s->cap, n, rows, !capture);
    if (!capture)
        s->valid = n;
    return 0;
}

static void kv_forget_parked(void *device, void *cache)
{
    llama_gpu_kvset *s = device;
    if (s && s->kv == cache) {
        set_free_buffers(s->gpu, s);
        s->kv = NULL;
    }
}

static void hooks_active(pn_llama_gpu *g, pn_llama_kv_cache *kv)
{
    kv->kv_device = g;
    kv->kv_move = kv_move;
    kv->kv_forget = kv_forget;
}

static void hooks_parked(llama_gpu_kvset *s)
{
    s->kv->kv_device = s;
    s->kv->kv_move = kv_move_parked;
    s->kv->kv_forget = kv_forget_parked;
}

/* The active KV and slot s trade places: buffers, cap, rows, graph and owner. */
static void set_swap(pn_llama_gpu *g, llama_gpu_kvset *s)
{
#if defined(PN_LLAMA_CUDA_RED) && PN_LLAMA_CUDA_RED == 9   /* red: the buffers stay (another session's rows) */
    for (int i = 0; i < 0; i++) {
#else
    for (int i = 0; i < g->n_layers; i++) {
#endif
        fc_buffer *k = g->layers[i].k_cache, *v = g->layers[i].v_cache;
        g->layers[i].k_cache = s->k[i];
        g->layers[i].v_cache = s->v[i];
        s->k[i] = k;
        s->v[i] = v;
    }
    int cap = g->kv_cap, valid = g->kv_valid, max = g->kv_max, gcap = g->graph_kv_cap;
    fc_graph *graph = g->graph;
    pn_llama_kv_cache *was = g->kv_bound;
    g->kv_cap = s->cap;
    g->kv_valid = s->valid;
    g->kv_max = s->max;
    g->graph = s->graph;
    g->graph_kv_cap = s->graph_kv_cap;
    g->kv_bound = s->kv;
    s->cap = cap;
    s->valid = valid;
    s->max = max;
    s->graph = graph;
    s->graph_kv_cap = gcap;
    s->kv = was;
    s->used = ++g->kv_clock;
    if (g->kv_bound)
        hooks_active(g, g->kv_bound);
    if (s->kv)
        hooks_parked(s);
    else
        set_free_buffers(g, s);   /* the active buffers had no owner: nothing to keep */
}

/* Hand the oldest parked set back to its host ring and free it. 0, or -1 when none is parked. */
static int evict_oldest(pn_llama_gpu *g)
{
    llama_gpu_kvset *old = NULL;
    for (int i = 0; i + 1 < g->kv_sets; i++)
        if (g->parked[i].kv && (!old || g->parked[i].used < old->used))
            old = &g->parked[i];
    if (!old)
        return -1;
    pn_llama_kv_cache *kv = old->kv;
    for (int i = 0; i < g->n_layers && old->valid > 0; i++)
        for (int vals = 0; vals < 2; vals++) {
            float *host = (float *)(vals ? kv->v_cache[i] : kv->k_cache[i])->data;
            fc_buffer *buf = vals ? old->v[i] : old->k[i];
            for (int h = 0; h < g->n_kv_head; h++)
                fc_buffer_to_cpu_at(buf, host + (size_t)h * kv->max_seq * g->head_dim, head_off(g, h, old->cap),
                                    head_bytes(g, old->valid));
        }
    g->kv_handbacks++;
    kv->kv_device = NULL;
    kv->kv_move = NULL;
    kv->kv_forget = NULL;
    old->kv = NULL;
    set_free_buffers(g, old);
    return 0;
}

/* Make room for kv to become active with several sets: unpark it (1), or park the active one and leave the active
 * slot empty for it (0). */
static int set_switch(pn_llama_gpu *g, pn_llama_kv_cache *kv)
{
    for (int i = 0; i + 1 < g->kv_sets; i++)
        if (g->parked[i].kv == kv) {
            set_swap(g, &g->parked[i]);
            return 1;
        }
    if (!g->kv_bound)
        return 0;   /* the active buffers are free to reuse */
    llama_gpu_kvset *free_slot = NULL;
    for (int i = 0; i + 1 < g->kv_sets && !free_slot; i++)
        if (!g->parked[i].kv)
            free_slot = &g->parked[i];
    if (!free_slot && evict_oldest(g) == 0)
        return set_switch(g, kv);
    if (!free_slot)
        return 0;
    set_swap(g, free_slot);   /* the active one parked; the active slot is now empty */
    return 0;
}

static void parked_free(pn_llama_gpu *g, int hand_back)
{
    while (hand_back && evict_oldest(g) == 0)
        ;
    for (int i = 0; g->parked && i + 1 < g->kv_sets; i++) {
        llama_gpu_kvset *s = &g->parked[i];
        if (s->kv) {
            s->kv->kv_device = NULL;
            s->kv->kv_move = NULL;
            s->kv->kv_forget = NULL;
        }
        set_free_buffers(g, s);
        free(s->k);
        free(s->v);
    }
    free(g->parked);
    g->parked = NULL;
    g->kv_sets = 1;
}

int llama_cuda_kv_sets(pn_llama_gpu *g, int n)
{
    if (!g || n < 1 || n > LLAMA_CUDA_KV_SETS_MAX)
        return -1;
    int have = g->kv_sets > 1 ? g->kv_sets : 1;
    if (n == have)
        return 0;
    llama_gpu_kvset *p = n > 1 ? calloc((size_t)n - 1, sizeof(*p)) : NULL;
    int ok = n == 1 || p != NULL;
    for (int i = 0; ok && i + 1 < n; i++) {
        p[i].gpu = g;
        p[i].k = calloc((size_t)g->n_layers, sizeof(fc_buffer *));
        p[i].v = calloc((size_t)g->n_layers, sizeof(fc_buffer *));
        ok = p[i].k && p[i].v;
    }
    if (!ok) {
        for (int i = 0; p && i + 1 < n; i++) {
            free(p[i].k);
            free(p[i].v);
        }
        free(p);
        return -1;
    }
    /* The parked ones move over, oldest handed back first while there are more than the new count holds. */
    int moved = 0;
    for (;;) {
        int parked = 0;
        for (int i = 0; i + 1 < have; i++)
            parked += g->parked[i].kv != NULL;
        if (parked <= n - 1 || evict_oldest(g) != 0)
            break;
    }
    for (int i = 0; i + 1 < have; i++) {
        llama_gpu_kvset *s = &g->parked[i];
        if (!s->kv)
            continue;
        llama_gpu_kvset *d = &p[moved++];
        fc_buffer **k = d->k, **v = d->v;
        *d = *s;
        d->gpu = g;
        memcpy(k, s->k, (size_t)g->n_layers * sizeof(*k));
        memcpy(v, s->v, (size_t)g->n_layers * sizeof(*v));
        d->k = k;
        d->v = v;
        memset(s->k, 0, (size_t)g->n_layers * sizeof(*k));
        memset(s->v, 0, (size_t)g->n_layers * sizeof(*v));
        s->graph = NULL;
        s->kv = NULL;
        hooks_parked(d);
    }
    if (g->parked)
        parked_free(g, 0);
    g->parked = p;
    g->kv_sets = n;
    return 0;
}

/* Every KV off the die: the parked sets and the active one back to their host rings, the device caches and
 * decode graphs freed (the next bind allocates and captures afresh). The set count stays. 0, or -1. */
int llama_cuda_kv_drop(pn_llama_gpu *g)
{
    if (!g)
        return -1;
    const int n = g->kv_sets > 1 ? g->kv_sets : 1;
    if (llama_cuda_kv_sets(g, 1) != 0)
        return -1;
#if !defined(PN_LLAMA_CUDA_RED) || PN_LLAMA_CUDA_RED != 11   /* red 11: no rows handed back */
    llama_cuda_kv_release(NULL, g);
#endif
#if !defined(PN_LLAMA_CUDA_RED) || PN_LLAMA_CUDA_RED != 10   /* red 10: the device caches stay */
    free_kv_buffers(g);
#endif
    if (g->graph) {
        fc_graph_free(g->graph);
        g->graph = NULL;
        pn_graph_capture_dropped(&g->graph_track);
    }
    g->graph_kv_cap = 0;
    return n > 1 ? llama_cuda_kv_sets(g, n) : 0;
}

llama_gpu_kvset *llama_cuda_parked_of(pn_llama_gpu *g, const pn_llama_kv_cache *kv)
{
    for (int i = 0; kv && i + 1 < g->kv_sets; i++)
        if (g->parked[i].kv == kv)
            return &g->parked[i];
    return NULL;
}

void llama_cuda_graphs_drop(pn_llama_gpu *g)
{
    if (g->graph) {
        fc_graph_free(g->graph);
        g->graph = NULL;
        pn_graph_capture_dropped(&g->graph_track);
    }
    g->graph_kv_cap = 0;
    for (int i = 0; i + 1 < g->kv_sets; i++) {
        llama_gpu_kvset *s = &g->parked[i];
        if (s->graph)
            fc_graph_free(s->graph);
        s->graph = NULL;
        s->graph_kv_cap = 0;
    }
}

/* Called with model NULL from kv_move (grow for a restore): only the cap changes. */
int llama_cuda_kv_bind(pn_model *model, pn_llama_gpu *g, pn_state *state, int need)
{
    if (!state)
        return kv_ensure_cap(g, need);
    pn_llama_kv_cache *kv = (pn_llama_kv_cache *)state->kv_cache;
    int pos = state->pos;
    if (!kv || need > kv->max_seq)
        return -1;
    if (g->kv_bound != kv || kv->kv_device != g) {
        if (g->kv_sets > 1 && g->kv_bound != kv && set_switch(g, kv) == 1) {
            if (pos > g->kv_valid)
                return -1;   /* positions the device never saw: the caller hands back to the host */
            g->kv_valid = pos;
            return kv_ensure_cap(g, need);
        }
        if (g->kv_bound && g->kv_bound != kv)
            llama_cuda_kv_release(model, g);
        g->kv_bound = kv;
        g->kv_max = kv->max_seq;
        g->kv_valid = 0;
        while (kv_ensure_cap(g, need > pos ? need : pos) != 0)
            if (evict_oldest(g) != 0) {   /* no room on the die: a parked set goes back to its host ring */
                g->kv_bound = NULL;
                return -1;
            }
        kv_host_rows(g, kv, pos, 1);   /* the host tensors were the live copy until now */
        g->kv_valid = pos;
        hooks_active(g, kv);
        return 0;
    }
    if (pos > g->kv_valid)
        return -1;   /* positions the device never saw: the caller hands back to the host */
    g->kv_valid = pos;
    return kv_ensure_cap(g, need);
}

void llama_cuda_kv_mark_valid(pn_llama_gpu *g, pn_llama_kv_cache *kv, int valid)
{
    if (g->kv_bound == kv) {
        g->kv_valid = valid;
        return;
    }
    for (int i = 0; i + 1 < g->kv_sets; i++)
        if (g->parked[i].kv == kv)
            g->parked[i].valid = valid;
}

int llama_cuda_multi_pos(pn_llama_gpu *g, int n)
{
    if (n > PN_LLAMA_MULTI_MAX)
        return -1;
    if (!g->d_pos_multi)
        g->d_pos_multi = fc_buffer_alloc_ctx(g->ctx, PN_LLAMA_MULTI_MAX * sizeof(int32_t));
    return g->d_pos_multi ? 0 : -1;
}

float llama_cuda_decode_scale(int head_dim)
{
    return LLAMA_CUDA_DECODE_SCALE(head_dim);
}

void pn_llama_cuda_kv_stats(const pn_model *model, int *resident, long *handbacks, uint64_t *bytes)
{
    const pn_llama_gpu *g = model ? model->gpu : NULL;
    int n = 0;
    uint64_t b = 0;
    size_t row = g ? (size_t)2 * g->n_layers * g->n_kv_head * g->head_dim * sizeof(float) : 0;
    if (g && g->kv_bound) {
        n++;
        b += (uint64_t)g->kv_cap * row;
    }
    for (int i = 0; g && i + 1 < g->kv_sets; i++)
        if (g->parked[i].kv) {
            n++;
            b += (uint64_t)g->parked[i].cap * row;
        }
    if (resident)
        *resident = n;
    if (handbacks)
        *handbacks = g ? g->kv_handbacks : 0;
    if (bytes)
        *bytes = b;
}

/* One layer of the decode step, on the die. */
static void decode_layer(pn_model *model, pn_llama_gpu *g, int layer)
{
    const pn_config *cfg = &model->config;
    llama_gpu_layer *d = &g->layers[layer];
    fc_cuda_ctx *ctx = g->ctx;
    float eps = cfg->rms_norm_eps;

    fc_rms_norm_ctx(ctx, g->d_hidden, d->attn_norm, g->d_normed, g->n_embd, eps);
    pn_cuda_prof_mark(ctx, PF_STEP_OTHER);
    llama_gpu_matvec(ctx, &d->wq, g->d_normed, g->d_q, g->h_q, g->h_q);
    llama_gpu_matvec(ctx, &d->wk, g->d_normed, g->d_k, g->h_k, g->h_k);
    llama_gpu_matvec(ctx, &d->wv, g->d_normed, g->d_v, g->h_v, g->h_v);
    pn_cuda_prof_mark(ctx, PF_STEP_MV);
    fc_attn_qknorm_rope_dpos_ctx(ctx, g->d_q, g->d_k, d->q_norm, d->k_norm, g->n_head,
                                 g->n_kv_head, g->head_dim, eps, cfg->rope_dim, g->d_pos,
                                 cfg->rope_theta);
    fc_attn_kv_append_dev_ctx(ctx, g->d_k, g->d_v, d->k_cache, d->v_cache, g->n_kv_head,
                              g->head_dim, g->kv_cap, g->d_pos);
    fc_attn_flash_decode_dev_ctx(ctx, g->d_q, d->k_cache, d->v_cache, g->m_scr, g->l_scr,
                                 g->acc_scr, g->d_attn, g->n_head, g->n_kv_head, g->head_dim,
                                 g->kv_cap, g->d_pos, g->kps, g->splits_cap, 0, 0,
                                 LLAMA_CUDA_DECODE_SCALE(g->head_dim));
    pn_cuda_prof_mark(ctx, PF_STEP_ATTN);
    llama_gpu_matvec(ctx, &d->wo, g->d_attn, g->d_attn_proj, g->h_attn, g->h_attn);
    pn_cuda_prof_mark(ctx, PF_STEP_MV);
    fc_add_ctx(ctx, g->d_hidden, g->d_attn_proj, g->d_hidden, g->n_embd);

    fc_rms_norm_ctx(ctx, g->d_hidden, d->ffn_norm, g->d_normed, g->n_embd, eps);
    pn_cuda_prof_mark(ctx, PF_STEP_OTHER);
    llama_gpu_matvec(ctx, &d->w_gate, g->d_normed, g->d_gate, g->h_q, g->h_q);
    llama_gpu_matvec(ctx, &d->w_up, g->d_normed, g->d_up, g->h_q, g->h_q);
    pn_cuda_prof_mark(ctx, PF_STEP_MV);
    fc_moe_silu_mul_ctx(ctx, g->d_gate, g->d_up, g->d_gate, g->n_ff);
    pn_cuda_prof_mark(ctx, PF_STEP_OTHER);
    llama_gpu_matvec(ctx, &d->w_down, g->d_gate, g->d_ffn_out, g->h_q, g->h_q);
    pn_cuda_prof_mark(ctx, PF_STEP_MV);
    fc_add_ctx(ctx, g->d_hidden, g->d_ffn_out, g->d_hidden, g->n_embd);
    pn_cuda_prof_mark(ctx, PF_STEP_OTHER);
}

void llama_cuda_decode_step(pn_model *model, pn_llama_gpu *g)
{
    pn_cuda_prof_begin(g->ctx);
    for (int layer = 0; layer < g->n_layers; layer++)
        decode_layer(model, g, layer);
    fc_rms_norm_ctx(g->ctx, g->d_hidden, g->output_norm, g->d_normed, g->n_embd,
                    model->config.rms_norm_eps);
    llama_gpu_matvec(g->ctx, llama_cuda_head(g), g->d_normed, g->d_logits, g->h_q, g->h_q);
    pn_cuda_prof_mark(g->ctx, PF_STEP_HEAD);
}

/* Every weight has a device kernel: nothing in the step syncs, so it can be captured. */
static int step_capturable(const pn_llama_gpu *g)
{
    if (!g->output.bytes || pn_cuda_prof_on())   /* the op profile syncs between ops: no capture */
        return 0;
    for (int i = 0; i < g->n_layers; i++) {
        const llama_gpu_layer *d = &g->layers[i];
        if (!d->wq.bytes || !d->wk.bytes || !d->wv.bytes || !d->wo.bytes || !d->w_gate.bytes ||
            !d->w_up.bytes || !d->w_down.bytes)
            return 0;
    }
    return 1;
}

/* Capture the step into a graph and run it. 0 when the graph ran; -1 when it could not
 * be captured (the step has NOT run). */
static int capture_and_run(pn_model *model, pn_llama_gpu *g)
{
    if (fc_graph_begin_ctx(g->ctx) != 0)
        return -1;
    llama_cuda_decode_step(model, g);
    fc_graph *graph = fc_graph_end_ctx(g->ctx);
    if (!graph || fc_graph_launch(graph) != 0) {
        if (graph)
            fc_graph_free(graph);
        return -1;
    }
    g->graph = graph;
    g->graph_kv_cap = g->kv_cap;
    if (!g->graph_logged) {
        g->graph_logged = 1;
        fprintf(stderr, "llama: decode graph captured: %zu kernel launches per token "
                "(%d layers, kv cap %d)\n", fc_graph_node_count(graph, 0), g->n_layers, g->kv_cap);
    }
    return 0;
}

void llama_cuda_decode_step_graph(pn_model *model, pn_llama_gpu *g, int pos)
{
    if (g->graph && g->graph_kv_cap != g->kv_cap) {   /* the cache grew: launches changed */
        fc_graph_free(g->graph);
        g->graph = NULL;
        pn_graph_capture_dropped(&g->graph_track);
    }
    if (g->graph && fc_graph_launch(g->graph) == 0)
        return;
    if (g->graph) {   /* replay failed: drop it and run directly */
        fc_graph_free(g->graph);
        g->graph = NULL;
        pn_graph_capture_failed(&g->graph_track);
    } else if (g->graph_on && pos >= 1 && step_capturable(g) &&
               pn_graph_capture_should_attempt(&g->graph_track)) {
        if (capture_and_run(model, g) == 0) {
            pn_graph_capture_succeeded(&g->graph_track);
            return;
        }
        pn_graph_capture_failed(&g->graph_track);
    }
    llama_cuda_decode_step(model, g);
}

#endif /* USE_CUDA */
