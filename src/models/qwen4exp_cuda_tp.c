/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_cuda_tp.c
 * @brief  Qwen4 K80 forward: the rank pair's exchanges (gathers) and the peer link setup.
 *
 * Each layer has four exchange sites, each with its own source buffers (core_l, half, hidl,
 * mol) and its own counter slot; rank p's run of each row is width[p] floats at off[p]. A rank
 * pair on a board with a working peer link and even runs queues one fc_xchg_2d kernel per rank
 * per exchange: it copies its own rows and pulls the partner's once the partner's launch for the
 * slot has started, so the partner has finished writing them. A source is next rewritten only
 * after the rank has passed a later exchange, which the partner reaches only after its pull.
 * Decode-sized exchanges (at most FC_XCHG_POST_MAX_ROWS rows) take fc_xchg_post_2d instead: the
 * partner posts into this die's sync word, so the wait is a local read; by default the rank then
 * pulls the partner's rows, as fc_xchg_2d does. The push form (each rank writes its rows into the
 * partner's dst, `PN_QWEN4_XCHG_POST=2`) is not the default: it relies on the partner's peer
 * writes landing before its posted flag, and 2 of 7 engine gates on it saw the same 4 of 16 batched
 * rows a few ULP off. (Its dst reads are in order: a rank reads an exchange's dst only between
 * that exchange and its next one, and pushes only after the partner started its previous one.)
 * A stage of more than two ranks (several boards) runs foundry's fc_xb_gather: peer writes inside
 * a board, mapped host memory between boards (one kernel per rank, counter-ordered as the pair's).
 * Otherwise (two contexts on one device, dies on two boards, uneven runs) the exchange goes
 * through the host; the bits are the same.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifdef USE_CUDA

#include "qwen4exp_cuda_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct pn_qwen4exp_cuda pn_q4c;

/* Host fallback: every rank's runs read back, assembled into full rows, written to every rank. */
static int gather_host(pn_q4c *g, int s, fc_buffer *const *src, fc_buffer *const *dst, const int *width,
                       const int *off, int chunks, int row, int n) {
    const size_t rows = (size_t)n * (size_t)chunks, full = (size_t)row * (size_t)n;
    const size_t stride = (size_t)row / (size_t)chunks;
    float *f = g->xfer_host, *a = f + full;
    for (int p = 0; p < g->n_rank; p++)
        fc_sync_ctx(g->die[s][p].ctx);
    for (int p = 0; p < g->n_rank; p++) {
        const size_t run = (size_t)width[p];
        if (run == 0)
            continue;
        fc_buffer_to_cpu_n(src[p], a, run * rows * sizeof(float));
        for (size_t j = 0; j < rows; j++)
            memcpy(f + j * stride + (size_t)off[p], a + j * run, run * sizeof(float));
    }
    for (int p = 0; p < g->n_rank; p++)
        fc_buffer_from_cpu_n(dst[p], f, full * sizeof(float));
    return 0;
}

/* A stage's cross-board group (more than two ranks): one fc_xb_gather kernel per rank. */
static int gather_xb(pn_q4c *g, int s, int slot, fc_buffer *const *src, fc_buffer *const *dst, const int *width,
                     const int *off, int chunks, int row, int n) {
    size_t wb[PN_Q4C_MAX_RANK], ob[PN_Q4C_MAX_RANK];
    for (int p = 0; p < g->n_rank; p++) {
        wb[p] = (size_t)width[p] * sizeof(float);
        ob[p] = (size_t)off[p] * sizeof(float);
    }
    const size_t pitch = (size_t)(row / chunks) * sizeof(float);
    for (int p = 0; p < g->n_rank; p++)
        if (fc_xb_gather_async(g->xb[s], p, slot, dst, src[p], wb[p], wb, ob, pitch, n * chunks) != 0) {
            fprintf(stderr, "qwen4exp cuda: stage %d exchange %d refused on rank %d\n", s, slot, p);
            return -1;
        }
    return 0;
}

/* PN_QWEN4_XCHG_POST: 0 = fc_xchg_2d (the partner's flag polled over the link, its rows pulled),
 * 1 = fc_xchg_post_2d pull (default), 2 = fc_xchg_post_2d push. */
static int xchg_post_mode(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("PN_QWEN4_XCHG_POST");
        mode = e && e[0] >= '0' && e[0] <= '2' ? e[0] - '0' : 1;
    }
    return mode;
}

int pn_q4c_gather(pn_q4c *g, int s, int slot, fc_buffer *const *src, fc_buffer *const *dst, const int *width,
                  const int *off, int chunks, int row, int n) {
    if (g->n_rank == 1)
        return 0;
    static int xb_on = -1;   /* PN_QWEN4_XB=0: cross-board exchanges through the blocking host path (an A/B) */
    if (xb_on < 0) {
        const char *e = getenv("PN_QWEN4_XB");
        xb_on = !(e && e[0] == '0');
    }
    if (g->xb[s] && xb_on)
        return gather_xb(g, s, slot, src, dst, width, off, chunks, row, n);
    /* a board pair with even runs: the counter-ordered pair kernel */
    if (g->n_rank != 2 || !g->peer[s] || width[0] != width[1] || off[0] != 0 || off[1] != width[0])
        return gather_host(g, s, src, dst, width, off, chunks, row, n);
    const int width0 = width[0];
    const size_t wb = (size_t)width0 * sizeof(float), pitch = (size_t)(row / chunks) * sizeof(float);
    const size_t height = (size_t)n * (size_t)chunks;
    int post = height <= FC_XCHG_POST_MAX_ROWS && !pn_q4c_mk_on(g) ? xchg_post_mode() : 0;
    for (int p = 0; post && p < 2; p++) {
        pn_q4c_scratch *sc = &g->die[s][p].sc, *o = &g->die[s][1 - p].sc;
        if (fc_xchg_post_2d_async(dst[p], dst[1 - p], (size_t)p * wb, (size_t)(1 - p) * wb, pitch,
                                  src[p], src[1 - p], wb, wb, height, sc->sync, o->sync, slot,
                                  post - 1, g->die[s][p].ctx) == 0)
            continue;
        if (p == 1) {   /* rank 0's half is queued: rank 1 must make the same call */
            fprintf(stderr, "qwen4exp cuda: stage %d exchange %d refused on rank 1\n", s, slot);
            return -1;
        }
        post = 0;   /* refused on rank 0 (the same shapes on both ranks): fc_xchg_2d for both */
    }
    for (int p = 0; !post && p < 2; p++)
        if (fc_xchg_2d_async(dst[p], (size_t)p * wb, (size_t)(1 - p) * wb, pitch, src[p], src[1 - p],
                             wb, wb, height, g->die[s][p].sc.sync, g->die[s][1 - p].sc.sync, slot,
                             g->die[s][p].ctx) != 0) {
            fprintf(stderr, "qwen4exp cuda: stage %d exchange %d refused\n", s, slot);
            return -1;
        }
    return 0;
}

/* A copy over the link from -> to lands the bytes it should (some hosts report success
 * for a cross-board peer copy and deliver wrong bytes). */
static int link_moves_bytes(fc_cuda_ctx *from, fc_cuda_ctx *to) {
    enum { N = 64 };
    float probe[N], back[N];
    for (int i = 0; i < N; i++) {
        probe[i] = (float)(i + 1) * 1.5f;
        back[i] = -1.0f;
    }
    fc_buffer *src = fc_buffer_from_ptr_ctx(from, probe, sizeof(probe));
    fc_buffer *dst = fc_buffer_from_ptr_ctx(to, back, sizeof(back));
    int ok = 0;
    if (src && dst && fc_buffer_copy_peer(dst, src, sizeof(probe)) == 0) {
        fc_sync_ctx(to);
        fc_buffer_to_cpu_n(dst, back, sizeof(back));
        ok = memcmp(back, probe, sizeof(probe)) == 0;
    }
    fc_buffer_free(src);
    fc_buffer_free(dst);
    return ok;
}

/* Bytes one rank contributes to one exchange of a pass of g->rows rows, at most (the group's slot size). */
static size_t xb_part_bytes(const pn_q4c *g) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const size_t n = (size_t)g->rows, rr = (size_t)(hp->ssm_dt_rank / hp->ssm_n_group);
    size_t b = n * rr * (size_t)g->lmax.nk * (size_t)hp->ssm_state;                  /* E1 GDN */
    const size_t q = n * (size_t)g->qloc.n_head * (size_t)hp->head_dim_k;             /* E1 QSA */
    const size_t e2 = 2 * n * (size_t)g->lmax.out;                                    /* E2, E4 */
    const size_t e3 = n * (size_t)(hp->n_expert_used + 1) * (size_t)g->lmax.ff;       /* E3 */
    b = b > q ? b : q;
    b = b > e2 ? b : e2;
    b = b > e3 ? b : e3;
    return (b * sizeof(float) + 15) / 16 * 16;
}

/* A stage of more than two ranks: its cross-board group, each board's dies as ranks 2b, 2b + 1 (the QSA
 * layers' board pairs). 0 or -1. */
static int xb_init(pn_q4c *g, int s) {
    fc_cuda_ctx *ctx[PN_Q4C_MAX_RANK];
    for (int p = 0; p < g->n_rank; p++)
        ctx[p] = g->die[s][p].ctx;
    g->xb[s] = fc_xb_group_new(ctx, g->n_rank, PN_Q4C_N_XCHG, xb_part_bytes(g));
    if (!g->xb[s]) {
        fprintf(stderr, "qwen4exp cuda: stage %d: no cross-board exchange group (foundry PTX too old, or "
                "a board pair's peer link does not move bytes)\n", s);
        return -1;
    }
    for (int p = 0; p < g->n_rank; p++)
        if (fc_xb_group_partner(g->xb[s], p) != (p ^ 1)) {
            fprintf(stderr, "qwen4exp cuda: stage %d: ranks %d and %d must be the two dies of one board\n",
                    s, p & ~1, (p & ~1) + 1);
            return -1;
        }
    fprintf(stderr, "qwen4exp cuda: stage %d: %d ranks over %d boards, exchanges through the host between "
            "boards\n", s, g->n_rank, fc_xb_group_boards(g->xb[s]));
    return 0;
}

int pn_q4c_tp_reset(pn_q4c *g) {
    int rc = 0;
    for (int s = 0; s < PN_Q4C_MAX_STAGES; s++)
        if (g->xb[s])
            rc |= fc_xb_reset(g->xb[s]);
    return rc ? -1 : 0;
}

void pn_q4c_tp_free(pn_q4c *g) {
    for (int s = 0; s < PN_Q4C_MAX_STAGES; s++) {
        fc_xb_group_free(g->xb[s]);
        g->xb[s] = NULL;
    }
}

int pn_q4c_tp_init(pn_q4c *g) {
    static const uint8_t zero[(PN_Q4C_N_XCHG + 1) * FC_XCHG_SYNC_BYTES];   /* + PN_Q4C_HC_SLOT */
    if (g->n_rank == 1)
        return 0;
    for (int s = 0; g->n_rank > 2 && s < g->n_stage; s++)
        if (xb_init(g, s) != 0)
            return -1;
    for (int s = 0; s < pn_q4c_stages(g); s++) {
        pn_q4c_die *a = &g->die[s][0], *b = &g->die[s][1];
        g->peer[s] = g->n_rank == 2 && a->device != b->device &&
                     fc_cuda_devices_same_board(a->device, b->device) == 1 &&
                     fc_cuda_enable_peer(a->ctx, b->ctx) == 0 && link_moves_bytes(a->ctx, b->ctx) &&
                     link_moves_bytes(b->ctx, a->ctx);
        if (!g->peer[s] && !g->xb[s])
            fprintf(stderr, "qwen4exp cuda: stage %d (%d ranks, devices %d, %d, ...): no peer link, "
                    "exchanges go through the host\n", s, g->n_rank, a->device, b->device);
        for (int p = 0; p < g->n_rank; p++) {
            g->die[s][p].sc.sync = fc_buffer_from_ptr_ctx(g->die[s][p].ctx, zero, sizeof(zero));
            if (!g->die[s][p].sc.sync)
                return -1;
        }
    }
    return 0;
}

#endif /* USE_CUDA */
