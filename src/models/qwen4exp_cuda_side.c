/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_cuda_side.c
 * @brief  Qwen4 K80 forward: the token embedding and the lm_head on the engram dies.
 *
 * The trunk dies hold the KV cache, so every byte they hold elsewhere costs context. The
 * embedding is a row gather by token id and the lm_head the last matvec of a step; neither
 * runs inside a layer, so both move to the engram dies (which only gather rows) at the cost
 * of host hops of one row: the embedded streams go up to both stage-0 ranks (before, rank 0
 * embedded and sent rank 1 a copy), and the head mixer's output row goes to every shard,
 * which computes its vocab rows. The kernels and the rows each computes are the trunk
 * placement's, so the logits are the same bits.
 *
 * Top-k read-back (pn_qwen4exp_cuda_set_topk): each lm_head part (a shard, or with the head on the
 * trunk a last-stage rank) reduces its rows to their k largest
 * logits on the die (fc_topk_logits_*: compare-only, so the values are the bits; ties by lower
 * id) and only those pairs cross the host link (~0.4 GB/s on the bank: a full row is ~1 MB,
 * ~2.5 ms); the host merges the parts' lists into each row's k largest and writes them at their
 * ids, -inf elsewhere. A part reports failure (a row with fewer than k finite logits), and the
 * caller then reads the full rows.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifdef USE_CUDA

#include "qwen4exp_cuda_internal.h"
#include "qwen4exp_forward_cuda.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf_dequant.h"

typedef struct pn_qwen4exp_cuda pn_q4c;

#define SIDE_PAD (2u << 20)   /* the driver's allocation granularity, per side buffer */

static size_t embd_row_bytes(const pn_q4c *g) {
    return pn_gguf_type_size(g->m->token_embd.type, (size_t)g->m->hp.n_embd);
}

/* Shard i's lm_head rows: an even split of the vocab over the shards. */
static void vocab_rows(const pn_q4c *g, int i, int *begin, int *end) {
    const long long v = g->m->hp.n_vocab;
    *begin = (int)(v * i / g->n_shard);
    *end = (int)(v * (i + 1) / g->n_shard);
}

uint64_t pn_q4c_side_bytes(const pn_q4c *g, int i) {
    if (!g->side)
        return 0;
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const uint64_t F = sizeof(float), e = (uint64_t)hp->n_embd, n = (uint64_t)g->rows;
    int v0 = 0, v1 = 0;
    vocab_rows(g, i, &v0, &v1);
    uint64_t b = (uint64_t)(v1 - v0) * fc_repack_row_bytes(8, hp->n_embd) +
                 (uint64_t)(v1 - v0) * F + e * F + 3 * SIDE_PAD;
    if (i == 0)   /* token_embd, ids, mask, rows, streams */
        b += (uint64_t)hp->n_vocab * embd_row_bytes(g) + n * 2 * sizeof(uint64_t) + n * e * F +
             n * (uint64_t)hp->hc_count * e * F + 5 * SIDE_PAD;
    return b + pn_q4c_mtp_bytes(g, i);
}

static int upload_one(pn_q4c *g, int i) {
    const pn_qwen4exp_model *m = g->m;
    const pn_qwen4exp_hparams *hp = &m->hp;
    pn_q4c_shard *sh = &g->shard[i];
    const size_t F = sizeof(float), e = (size_t)hp->n_embd, n = (size_t)g->rows;
    vocab_rows(g, i, &sh->vocab_begin, &sh->vocab_end);
    pn_q4c_runs r = { 0 };
    pn_q4c_runs_add(&r, (uint64_t)sh->vocab_begin, (uint64_t)(sh->vocab_end - sh->vocab_begin));
    size_t mark = pn_q4c_ledger_mark(sh->ctx);
    if (pn_q4c_weight_runs(sh->ctx, &m->output, &r, &sh->lm_head, "output") != 0)
        return -1;
    pn_q4c_ledger_add(g, sh->ctx, PN_Q4C_MEM_HEAD, mark);
    mark = pn_q4c_ledger_mark(sh->ctx);
    sh->m = fc_buffer_alloc_ctx(sh->ctx, e * F);
    sh->logits = fc_buffer_alloc_ctx(sh->ctx, (size_t)(sh->vocab_end - sh->vocab_begin) * F);
    if (!sh->m || !sh->logits)
        return -1;
    if (i == 0) {
        sh->tok = fc_buffer_alloc_ctx(sh->ctx, n * sizeof(uint64_t));
        sh->mask1 = fc_buffer_alloc_ctx(sh->ctx, n * sizeof(uint64_t));
        sh->e = fc_buffer_alloc_ctx(sh->ctx, n * e * F);
        sh->X = fc_buffer_alloc_ctx(sh->ctx, n * (size_t)hp->hc_count * e * F);
        if (!sh->tok || !sh->mask1 || !sh->e || !sh->X)
            return -1;
    }
    pn_q4c_ledger_add(g, sh->ctx, PN_Q4C_MEM_SCRATCH, mark);
    if (i != 0)
        return 0;
    mark = pn_q4c_ledger_mark(sh->ctx);
    sh->embd = fc_buffer_from_ptr_ctx(sh->ctx, m->token_embd.data,
                                      embd_row_bytes(g) * (size_t)hp->n_vocab);
    pn_q4c_ledger_add(g, sh->ctx, PN_Q4C_MEM_EMBD, mark);
    return sh->embd ? 0 : -1;
}

int pn_q4c_side_upload(pn_q4c *g) {
    for (int i = 0; g->side && i < g->n_shard; i++)
        if (upload_one(g, i) != 0) {
            fprintf(stderr, "qwen4exp cuda: engram die %d: embedding / lm_head upload failed\n",
                    g->shard[i].device);
            return -1;
        }
    return 0;
}

void pn_q4c_side_free(pn_q4c *g) {
    for (int i = 0; i < g->n_shard; i++) {
        pn_q4c_shard *sh = &g->shard[i];
        fc_buffer *b[] = { sh->m, sh->logits, sh->slot_m, sh->slot_logits, sh->embd, sh->tok,
                           sh->mask1, sh->e, sh->X };
        for (size_t k = 0; k < sizeof(b) / sizeof(b[0]); k++)
            fc_buffer_free(b[k]);
        pn_q4c_weight_free(&sh->lm_head);
        sh->m = sh->logits = sh->slot_m = sh->slot_logits = sh->embd = sh->tok = sh->mask1 =
            sh->e = sh->X = NULL;
    }
}

int pn_q4c_side_embed(pn_q4c *g, const uint32_t *tokens, int n, int cur) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    pn_q4c_shard *sh = &g->shard[0];
    const size_t bytes = (size_t)n * (size_t)hp->hc_count * (size_t)hp->n_embd * sizeof(float);
    if (pn_q4c_embed(g, sh->ctx, sh->embd, sh->tok, sh->mask1, sh->e, tokens, n, sh->X) != 0)
        return -1;
    if (pn_q4c_fan_on(g, 0)) {   /* one host copy to rank 0 (one token: stream 0, copied to the
                                  * others on the die), then rank 1 pulls it over the board */
        pn_q4c_die *d0 = &g->die[0][0];
        fc_buffer *X0 = d0->sc.X[cur];
        const size_t eb = (size_t)hp->n_embd * sizeof(float);
        if (pn_q4c_xfer(g, sh->ctx, sh->X, d0->ctx, X0, n == 1 ? eb : bytes) != 0)
            return -1;
        for (int st = 1; n == 1 && st < hp->hc_count; st++)
            fc_buffer_copy_d2d_ctx(d0->ctx, X0, (size_t)st * eb, X0, 0, eb);
        return pn_q4c_fan_begin(g, 0) != 0 ||
                       pn_q4c_fan_copy(g, 0, g->die[0][1].sc.X[cur], X0, bytes) != 0
                   ? -1
                   : pn_q4c_fan_end(g, 0);
    }
    if (pn_q4c_dx_on(g)) {   /* ordered on the streams (qwen4exp_cuda_devxfer.c) */
        for (int p = 0; p < g->n_rank; p++)
            if (pn_q4c_xfer(g, sh->ctx, sh->X, g->die[0][p].ctx, g->die[0][p].sc.X[cur], bytes) != 0)
                return -1;
        return 0;
    }
    fc_sync_ctx(sh->ctx);
    fc_buffer_to_cpu_n(sh->X, g->xfer_host, bytes);
    for (int p = 0; p < g->n_rank; p++)
        fc_buffer_from_cpu_n(g->die[0][p].sc.X[cur], g->xfer_host, bytes);
    return 0;
}

int pn_q4c_side_logits(pn_q4c *g, int row) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    pn_q4c_die *dv = &g->die[g->n_stage - 1][0];
    const size_t eb = (size_t)hp->n_embd * sizeof(float);
    fc_buffer *m_row = row ? fc_buffer_offset_view(dv->sc.m, (size_t)row * eb) : dv->sc.m;
    if (!m_row)
        return -1;
    const int dx = pn_q4c_dx_on(g);
    if (dx) {
        for (int i = 0; i < g->n_shard; i++)
            if (pn_q4c_xfer(g, dv->ctx, m_row, g->shard[i].ctx, g->shard[i].m, eb) != 0) {
                if (row)
                    fc_buffer_free_view(m_row);
                return -1;
            }
    } else {
        fc_sync_ctx(dv->ctx);
        fc_buffer_to_cpu_n(m_row, g->xfer_host, eb);
    }
    if (row)
        fc_buffer_free_view(m_row);
    for (int i = 0; i < g->n_shard; i++) {
        pn_q4c_shard *sh = &g->shard[i];
        if (!dx)
            fc_buffer_from_cpu_n(sh->m, g->xfer_host, eb);
        if (pn_q4c_matvec(sh->ctx, &sh->lm_head, sh->m, sh->logits) != 0)
            return -1;
    }
    return 0;
}

/* The lm_head's parts: the shards with side, else the last stage's ranks; part i's vocab rows
 * [part_v0, part_v0 + part_vn), part i's ids below part i + 1's. */
static int head_parts(const pn_q4c *g) { return g->side ? g->n_shard : g->n_rank; }

static fc_cuda_ctx *part_ctx(const pn_q4c *g, int i) {
    return g->side ? g->shard[i].ctx : g->die[g->n_stage - 1][i].ctx;
}

static int part_v0(const pn_q4c *g, int i) {
    return g->side ? g->shard[i].vocab_begin : g->loc[i].vocab0;
}

static int part_vn(const pn_q4c *g, int i) {
    return g->side ? g->shard[i].vocab_end - g->shard[i].vocab_begin : g->loc[i].vocab;
}

/* Part i's logits: all rows of a batched step (slots), else the one-token step's row. */
static fc_buffer *part_logits(const pn_q4c *g, int i, int slots) {
    const pn_q4c_die *dv = g->side ? NULL : &g->die[g->n_stage - 1][i];
    return g->side ? (slots ? g->shard[i].slot_logits : g->shard[i].logits)
                   : (slots ? dv->slot_logits : dv->sc.logits);
}

int pn_q4c_head_topk_parts(const pn_q4c *g) { return head_parts(g); }

/* ids[0..k) ascending (insertion sort: k <= FC_TOPK_MAX). */
static void sort_ids(uint32_t *ids, int k) {
    for (int i = 1; i < k; i++) {
        const uint32_t v = ids[i];
        int j = i;
        for (; j > 0 && ids[j - 1] > v; j--)
            ids[j] = ids[j - 1];
        ids[j] = v;
    }
}

/* Row t of n: the parts' pair lists (each in descending value, ties by lower id) merged into the
 * row's k largest, written at their ids, -inf elsewhere. The ids written go to tk_ids row t,
 * ascending (the sampler's survivor hint). */
static void topk_present(const pn_q4c *g, int n, int t, float *row) {
    const int k = g->topk, V = g->m->hp.n_vocab, parts = head_parts(g);
    uint32_t *ids = g->tk_ids + (size_t)t * (size_t)k;
    int at[FC_PLE_MAX_SHARDS > PN_Q4C_MAX_RANK ? FC_PLE_MAX_SHARDS : PN_Q4C_MAX_RANK] = { 0 };
    for (int i = 0; i < V; i++)
        row[i] = -INFINITY;
    for (int j = 0; j < k; j++) {
        int b = -1;
        for (int i = 0; i < parts; i++) {
            if (at[i] >= k)
                continue;
            const size_t o = ((size_t)i * (size_t)n + (size_t)t) * (size_t)k + (size_t)at[i];
            const size_t ob = b < 0 ? 0
                                    : ((size_t)b * (size_t)n + (size_t)t) * (size_t)k + (size_t)at[b];
            if (b < 0 || g->tk_val[o] > g->tk_val[ob])   /* equal: the lower part (lower id) */
                b = i;
        }
        const size_t o = ((size_t)b * (size_t)n + (size_t)t) * (size_t)k + (size_t)at[b]++;
        ids[j] = (uint32_t)(part_v0(g, b) + g->tk_idx[o]);
        row[ids[j]] = g->tk_val[o];
    }
    sort_ids(ids, k);
}

int pn_q4c_head_topk(pn_q4c *g, int n, int slots, float *logits) {
    const int k = g->topk;
    if (k <= 0 || n < 1 || n > PN_Q4C_MAX_SEQ)
        return -1;
    for (int i = 0; i < head_parts(g); i++) {
        int *idx = g->tk_idx + (size_t)i * (size_t)n * (size_t)k;
        float *val = g->tk_val + (size_t)i * (size_t)n * (size_t)k;
        const int rc = slots ? fc_topk_logits_slots_ctx(part_ctx(g, i), part_logits(g, i, 1), n,
                                                        part_vn(g, i), k, idx, val)
                             : fc_topk_logits_ctx(part_ctx(g, i), part_logits(g, i, 0), part_vn(g, i),
                                                  k, idx, val);
        if (rc != 0)
            return -1;
    }
    const size_t nv = (size_t)g->m->hp.n_vocab;
    for (int t = 0; t < n; t++) {
        g->tk_seq[t] = g->row_seq ? g->row_seq[t] : (int)(g->sq - g->seq);
        float *row = g->tk_rows ? g->tk_rows + (size_t)g->tk_seq[t] * nv : logits + (size_t)t * nv;
        topk_present(g, n, t, row);
    }
    g->tk_rows_used |= g->tk_rows != NULL;
    g->tk_n = n;
    g->tk_slots = slots;
    return 0;
}

int pn_qwen4exp_cuda_rows_by_seq(pn_q4c *g, float *rows) {
    const int used = g->tk_rows_used;
    g->tk_rows = rows;
    g->tk_rows_used = 0;
    return used;
}

int pn_qwen4exp_cuda_row_ids(const pn_q4c *g, int seq, const uint32_t **ids) {
    int t = -1;
    for (int u = 0; g && u < g->tk_n; u++)
        t = g->tk_seq[u] == seq ? u : t;
    if (t < 0 || !ids)
        return -1;
    *ids = g->tk_ids + (size_t)t * (size_t)g->topk;
    return g->topk;
}

int pn_qwen4exp_cuda_dense_row(pn_q4c *g, int seq, float *out) {
    int t = -1;
    for (int u = 0; g && u < g->tk_n; u++)
        t = g->tk_seq[u] == seq ? u : t;
    if (t < 0 || !out)
        return -1;
    for (int i = 0; i < head_parts(g); i++) {
        const size_t vb = (size_t)part_vn(g, i) * sizeof(float);
        fc_buffer *row = g->tk_slots ? fc_buffer_offset_view(part_logits(g, i, 1), (size_t)t * vb)
                                     : part_logits(g, i, 0);
        if (!row)
            return -1;
        fc_sync_ctx(part_ctx(g, i));
        fc_buffer_to_cpu_n(row, out + part_v0(g, i), vb);
        if (g->tk_slots)
            fc_buffer_free_view(row);
    }
    return 0;
}

void pn_q4c_head_read_logits(pn_q4c *g, float *logits) {
    if (g->topk && pn_q4c_head_topk(g, 1, 0, logits) == 0)
        return;
    g->tk_n = 0;   /* full rows: nothing to refill */
    for (int i = 0; i < head_parts(g); i++)
        fc_buffer_to_cpu_n(part_logits(g, i, 0), logits + part_v0(g, i),
                           (size_t)part_vn(g, i) * sizeof(float));
}

#endif /* USE_CUDA */
