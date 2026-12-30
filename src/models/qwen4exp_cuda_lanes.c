/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_cuda_lanes.c
 * @brief  Qwen4 K80 decode, one stage over more than two ranks: a batched step's rows as two row
 *         groups in flight, one group's exchanges waiting while the other's kernels run.
 *
 * @status Lever (PN_QWEN4_LANES=1; off by default).
 * @issues One pass at a time per handle (the serve's model turn).
 * @todo   None
 *
 * WHY. With every layer over six dies (three boards) a layer has four exchanges, and a die spends
 * them waiting for the slowest die's rows through the host. The two-stage layout hides its stage
 * hop by pipelining row groups; one stage has nothing to overlap, so at 2-4 rows exchanges and
 * compute add.
 *
 * HOW. Kepler runs one context's kernels on a die at a time, so the second group runs on a second
 * stream of each die's context (foundry's lane 1). Lane 1 has its own copy of everything a pass
 * writes outside the sequences: the dies' scratch, row positions and PLE landing buffers, the
 * engram shards' pass buffers, a cross-board group and the pair counters. pn_q4c_lane_enter swaps
 * them into place (g->die[0], g->xb[0], the shards) and selects the lane's stream on every die, so
 * the issue code is unchanged. A step of n rows: group A (the first ceil(n / 2) rows) on lane 0,
 * group B on lane 1; each group's positions, embedding, engram rows and PLE inputs, then layer by
 * layer A then B; at the end lane 0 waits for lane 1 and B's residual rows are copied after A's in
 * lane 0's scratch, where the head runs all n rows as today. A row runs the same kernels on the
 * same inputs in the same order as in the whole step, unless the kernel a row takes depends on
 * its group's row count (the gate decides). Graphs: the graph code joins and forks the lanes at
 * each segment's start and end, so lane 1's launches are captured with lane 0's
 * (qwen4exp_cuda_graph.c); a key's rows decide the split, so a key's graphs are one split's.
 */
#ifdef USE_CUDA

#include "qwen4exp_cuda_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct pn_qwen4exp_cuda pn_q4c;

struct pn_q4c_lanes {
    int rows;                                 /* a group's rows at most */
    int active;                               /* a step's groups are being issued */
    pn_q4c_die die[PN_Q4C_MAX_RANK];          /* stage 0's dies as the other lane has them */
    fc_xb_group *xb;                          /* the other lane's cross-board group */
    fc_buffer *sh_rows[FC_PLE_MAX_SHARDS], *sh_part[FC_PLE_MAX_SHARDS], *sh_mask[FC_PLE_MAX_SHARDS];
    int ple_fetched;
};

typedef struct pn_q4c_lanes pn_q4c_lanes;

#define SWAP(T, a, b) do { T t_ = (a); (a) = (b); (b) = t_; } while (0)

int pn_q4c_lanes_alloc(pn_q4c *g) {
    const char *env = getenv("PN_QWEN4_LANES");
    if (!(env && env[0] == '1'))
        return 0;
    if (g->n_stage != 1 || g->n_rank <= 2 || g->mtp || g->side) {
        fprintf(stderr, "qwen4exp cuda: PN_QWEN4_LANES=1 needs one stage over more than two ranks, no MTP and "
                "no side dies: lanes off\n");
        return 0;
    }
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    pn_q4c_lanes *L = calloc(1, sizeof(*L));
    if (!L)
        return -1;
    g->lanes = L;
    L->rows = g->rows < PN_Q4C_MAX_SEQ / 2 ? g->rows : PN_Q4C_MAX_SEQ / 2;
    const size_t n = (size_t)L->rows;
    const size_t pb = n * (size_t)hp->ple_n_heads * (size_t)hp->ple_head_dim * sizeof(float);
    for (int p = 0; p < g->n_rank; p++) {
        const pn_q4c_die *d0 = &g->die[0][p];
        pn_q4c_die *dv = &L->die[p];
        dv->ctx = d0->ctx;
        dv->device = d0->device;
        dv->rank = d0->rank;
        const size_t mark = pn_q4c_ledger_mark(dv->ctx);
        if (pn_q4c_scratch_alloc(g, dv, L->rows) != 0 ||
            !(dv->slot_pos = fc_buffer_alloc_ctx(dv->ctx, n * sizeof(int))))
            return -1;
        for (int i = 0; i < g->n_shard; i++)
            if (g->shard[i].ctx != dv->ctx && (!(dv->part[i] = fc_buffer_alloc_ctx(dv->ctx, pb)) ||
                                              !(dv->mask[i] = fc_buffer_alloc_ctx(dv->ctx, n * sizeof(uint64_t)))))
                return -1;
        pn_q4c_ledger_add(g, dv->ctx, PN_Q4C_MEM_SCRATCH, mark);
    }
    for (int i = 0; i < g->n_shard; i++) {
        fc_cuda_ctx *c = g->shard[i].ctx;
        const size_t mark = pn_q4c_ledger_mark(c);
        if (!(L->sh_rows[i] = fc_buffer_alloc_ctx(c, n * 64 * sizeof(uint64_t))) ||
            !(L->sh_part[i] = fc_buffer_alloc_ctx(c, pb)) ||
            !(L->sh_mask[i] = fc_buffer_alloc_ctx(c, n * sizeof(uint64_t))))
            return -1;
        pn_q4c_ledger_add(g, c, PN_Q4C_MEM_SCRATCH, mark);
    }
    fprintf(stderr, "qwen4exp cuda: lanes on: batched steps of 2..%d rows as two row groups\n", 2 * L->rows);
    return 0;
}

int pn_q4c_lanes_tp_init(pn_q4c *g) {
    static const uint8_t zero[PN_Q4C_N_XCHG * FC_XCHG_SYNC_BYTES];
    pn_q4c_lanes *L = g->lanes;
    if (!L)
        return 0;
    fc_cuda_ctx *ctx[PN_Q4C_MAX_RANK];
    for (int p = 0; p < g->n_rank; p++) {
        ctx[p] = g->die[0][p].ctx;
        if (fc_cuda_lane_init(ctx[p]) != 0) {
            fprintf(stderr, "qwen4exp cuda: lanes: die %d has no second stream\n", g->die[0][p].device);
            return -1;
        }
        if (!(L->die[p].sc.sync = fc_buffer_from_ptr_ctx(ctx[p], zero, sizeof(zero))))
            return -1;
    }
    L->xb = fc_xb_group_new(ctx, g->n_rank, PN_Q4C_N_XCHG, pn_q4c_xb_part_bytes(g, L->rows));
    for (int p = 0; L->xb && p < g->n_rank; p++)
        if (fc_xb_group_partner(L->xb, p) != fc_xb_group_partner(g->xb[0], p))
            return -1;
    return L->xb ? 0 : -1;
}

int pn_q4c_lanes_xchg_zero(pn_q4c *g) {
    pn_q4c_lanes *L = g->lanes;
    int rc = 0;
    for (int p = 0; L && p < g->n_rank; p++)
        rc |= pn_q4c_zero_buffer(L->die[p].sc.sync);
    if (L && L->xb)
        rc |= fc_xb_reset(L->xb);
    return rc ? -1 : 0;
}

void pn_q4c_lanes_free(pn_q4c *g) {
    pn_q4c_lanes *L = g->lanes;
    if (!L)
        return;
    pn_q4c_lane_enter(g, 0);
    for (int p = 0; p < g->n_rank; p++) {
        pn_q4c_die *dv = &L->die[p];
        for (int i = 0; i < FC_PLE_MAX_SHARDS; i++) {
            fc_buffer_free(dv->part[i]);
            fc_buffer_free(dv->mask[i]);
        }
        pn_q4c_scratch_free(&dv->sc, g->n_rank);
        fc_buffer_free(dv->slot_pos);
    }
    for (int i = 0; i < FC_PLE_MAX_SHARDS; i++) {
        fc_buffer_free(L->sh_rows[i]);
        fc_buffer_free(L->sh_part[i]);
        fc_buffer_free(L->sh_mask[i]);
    }
    fc_xb_group_free(L->xb);
    free(L);
    g->lanes = NULL;
}

int pn_q4c_lanes_take(const pn_q4c *g, int n) {
    const pn_q4c_lanes *L = g->lanes;
    return L && L->xb && n >= 2 && (n + 1) / 2 <= L->rows && !g->row_pos && !g->taps && !pn_q4c_mk_on(g);
}

void pn_q4c_lanes_streams(pn_q4c *g, int s, int lane) {
    for (int p = 0; g->lanes && s == 0 && p < g->n_rank; p++)
        fc_cuda_lane_select(g->die[0][p].ctx, lane);
}

int pn_q4c_lanes_hold(pn_q4c *g, int s) {
    pn_q4c_lanes_streams(g, s, 0);
    return g->lane;
}

void pn_q4c_lane_enter(pn_q4c *g, int lane) {
    pn_q4c_lanes *L = g->lanes;
    if (!L)
        return;
    if (g->lane != lane) {
        for (int p = 0; p < g->n_rank; p++)
            SWAP(pn_q4c_die, g->die[0][p], L->die[p]);
        SWAP(fc_xb_group *, g->xb[0], L->xb);
        for (int i = 0; i < g->n_shard; i++) {
            SWAP(fc_buffer *, g->shard[i].rows, L->sh_rows[i]);
            SWAP(fc_buffer *, g->shard[i].part, L->sh_part[i]);
            SWAP(fc_buffer *, g->shard[i].mask, L->sh_mask[i]);
        }
        SWAP(int, g->ple_fetched, L->ple_fetched);
        g->lane = lane;
    }
    pn_q4c_lanes_streams(g, 0, lane);
}

int pn_q4c_lanes_fork(pn_q4c *g, int s) {
    for (int p = 0; g->lanes && g->lanes->active && s == 0 && p < g->n_rank; p++)
        if (fc_cuda_lane_fork(g->die[0][p].ctx) != 0)
            return -1;
    return 0;
}

int pn_q4c_lanes_join(pn_q4c *g, int s) {
    for (int p = 0; g->lanes && g->lanes->active && s == 0 && p < g->n_rank; p++)
        if (fc_cuda_lane_join(g->die[0][p].ctx) != 0)
            return -1;
    return 0;
}

/* A group's positions, embedding, engram rows and (PLE piece) inputs, on its lane, before any
 * segment opens (their host values would break it). */
static int group_begin(pn_q4c *g, const pn_q4c_tcur *c, const uint32_t *tokens) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    int pos[PN_Q4C_MAX_SEQ];
    for (int t = 0; t < c->n; t++)
        pos[t] = g->seq[c->seqs[t]].n;
    g->row_seq = c->seqs;
    for (int p = 0; p < g->n_rank; p++)
        if (pn_q4c_upload(g, g->die[0][p].ctx, g->die[0][p].slot_pos, pos, (size_t)c->n * sizeof(int)) != 0)
            return -1;
    if (pn_q4c_embed_rows(g, tokens, c->n, c->cur) != 0)
        return -1;
    if (hp->ple_layer >= 0 && pn_q4c_engram_issue(g, tokens, c->n) != 0)
        return -1;
    g->ple_fetched = 0;
    if (hp->ple_layer >= 0 && g->ple_stage == 0 && g->ple_piece && pn_q4c_dx_on(g) &&
        pn_q4c_ple_fetch(g, c->n) != 0)
        return -1;
    return 0;
}

int pn_q4c_lanes_trunk(pn_q4c *g, const uint32_t *tokens, int n, int *cur) {
    pn_q4c_lanes *L = g->lanes;
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const int *seqs = g->row_seq, na = (n + 1) / 2, nb = n - na;
    pn_q4c_tcur c[2] = { { 0, hp->n_layer, na, 0, *cur, 0, 0, seqs, 1 },
                         { 0, hp->n_layer, nb, 0, *cur, 0, 0, seqs + na, 1 } };
    const size_t F = sizeof(float), e = (size_t)hp->n_embd, hcd = (size_t)hp->hc_count * e;
    L->active = 1;
    for (int k = 0; k < 2; k++) {
        pn_q4c_lane_enter(g, k);
        if (group_begin(g, &c[k], tokens + (k ? na : 0)) != 0)
            goto fail;
    }
    pn_q4c_slog_lap(g, PN_Q4L_EMBED);
    for (int il = 0; il < hp->n_layer; il++)
        for (int k = 0; k < 2; k++) {
            pn_q4c_lane_enter(g, k);
            if (pn_q4c_trunk_layer(g, &c[k]) != 0)
                goto fail;
        }
    pn_q4c_lane_enter(g, 0);
    if (pn_q4c_gr_break(g, 0) != 0 || pn_q4c_lanes_join(g, 0) != 0)   /* the stage's end */
        goto fail;
    /* B's residual rows (and its pending MoE output) after A's: the head runs every row on lane 0 */
    for (int p = 0; p < g->n_rank; p++) {
        pn_q4c_scratch *a = &g->die[0][p].sc, *b = &L->die[p].sc;
        fc_cuda_ctx *ctx = g->die[0][p].ctx;
        fc_buffer_copy_d2d_ctx(ctx, a->X[c[1].cur], (size_t)na * hcd * F, b->X[c[1].cur], 0, (size_t)nb * hcd * F);
        fc_buffer_copy_d2d_ctx(ctx, a->y, (size_t)na * e * F, b->y, 0, (size_t)nb * e * F);
        fc_buffer_copy_d2d_ctx(ctx, a->inject[1], (size_t)na * 4 * F, b->inject[1], 0, (size_t)nb * 4 * F);
    }
    L->active = 0;
    g->row_seq = seqs;
    *cur = c[0].cur;
    return 0;

fail:
    pn_q4c_lane_enter(g, 0);
    pn_q4c_gr_abort(g);   /* with lane 1 still joined to an open capture */
    L->active = 0;
    g->row_seq = seqs;
    return -1;
}

#endif /* USE_CUDA */
