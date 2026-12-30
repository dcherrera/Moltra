/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_cuda_tp.c
 * @brief  Qwen4 K80 forward: the rank pair's exchanges (gathers; reduces with tp_ar) and the
 *         peer link setup.
 *
 * Each layer has four exchange sites, each with its own source buffers (core_l, half, hidl,
 * mol) and its own counter slot; rank p's run of each row is width[p] floats at off[p]. A rank
 * pair on a board with a working peer link and even runs queues one fc_xchg_2d kernel per rank
 * per exchange: it copies its own rows and pulls the partner's once the partner's launch for the
 * slot has started, so the partner has finished writing them. A source is next rewritten only
 * after the rank has passed a later exchange, which the partner reaches only after its pull.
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

int pn_q4c_gather(pn_q4c *g, int s, int slot, fc_buffer *const *src, fc_buffer *const *dst, const int *width,
                  const int *off, int chunks, int row, int n) {
    if (g->n_rank == 1)
        return 0;
    /* a board pair with even runs: the counter-ordered pair kernel */
    if (g->n_rank != 2 || !g->peer[s] || width[0] != width[1] || off[0] != 0 || off[1] != width[0])
        return gather_host(g, s, src, dst, width, off, chunks, row, n);
    const int width0 = width[0];
    const size_t wb = (size_t)width0 * sizeof(float), pitch = (size_t)(row / chunks) * sizeof(float);
    const size_t height = (size_t)n * (size_t)chunks;
    for (int p = 0; p < 2; p++)
        if (fc_xchg_2d_async(dst[p], (size_t)p * wb, (size_t)(1 - p) * wb, pitch, src[p], src[1 - p],
                             wb, wb, height, g->die[s][p].sc.sync, g->die[s][1 - p].sc.sync, slot,
                             g->die[s][p].ctx) != 0) {
            fprintf(stderr, "qwen4exp cuda: stage %d exchange %d refused\n", s, slot);
            return -1;
        }
    return 0;
}

/* Host fallback of pn_q4c_reduce: every rank's partials read back, added in rank order, the sum
 * written to every rank. */
static int reduce_host(pn_q4c *g, int s, fc_buffer *const *part, fc_buffer *const *out, int width, int n) {
    const size_t len = (size_t)width * (size_t)n;
    float *sum = g->xfer_host, *a = sum + len;
    for (int p = 0; p < g->n_rank; p++)
        fc_sync_ctx(g->die[s][p].ctx);
    fc_buffer_to_cpu_n(part[0], sum, len * sizeof(float));
    for (int p = 1; p < g->n_rank; p++) {
        fc_buffer_to_cpu_n(part[p], a, len * sizeof(float));
        for (size_t i = 0; i < len; i++)
            sum[i] += a[i];
    }
    for (int p = 0; p < g->n_rank; p++)
        fc_buffer_from_cpu_n(out[p], sum, len * sizeof(float));
    return 0;
}

int pn_q4c_reduce(pn_q4c *g, int s, int slot, fc_buffer *const *part, fc_buffer *const *out, int width,
                  int n) {
    if (g->n_rank == 1)
        return 0;
    if (width > g->m->hp.n_embd || n > 2 * g->rows) {
        fprintf(stderr, "qwen4exp cuda: stage %d reduce of %d x %d refused\n", s, n, width);
        return -1;
    }
    static int host = -1;   /* PN_QWEN4_TP_AR_HOST=1: every reduce through the host (a probe) */
    if (host < 0) {
        const char *e = getenv("PN_QWEN4_TP_AR_HOST");
        host = e && e[0] == '1';
    }
    if (g->n_rank != 2 || !g->peer[s] || host)
        return reduce_host(g, s, part, out, width, n);
    /* both ranks' partials into red as [rank][n rows][width] (rank p's block at p * 2 rows *
     * n_embd), then out = rank 0's + rank 1's on each die: the same order, the same bits */
    const size_t wb = (size_t)width * sizeof(float);
    const size_t blk = (size_t)2 * (size_t)g->rows * (size_t)g->m->hp.n_embd * sizeof(float);
    for (int p = 0; p < 2; p++) {
        pn_q4c_scratch *sc = &g->die[s][p].sc;
        if (fc_xchg_2d_async(sc->red, (size_t)p * blk, (size_t)(1 - p) * blk, wb, part[p], part[1 - p], wb,
                             wb, (size_t)n, sc->sync, g->die[s][1 - p].sc.sync, slot,
                             g->die[s][p].ctx) != 0) {
            fprintf(stderr, "qwen4exp cuda: stage %d reduce %d refused\n", s, slot);
            return -1;
        }
        fc_add_ctx(g->die[s][p].ctx, sc->red, sc->red_hi, out[p], width * n);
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

int pn_q4c_tp_init(pn_q4c *g) {
    static const uint8_t zero[PN_Q4C_N_XCHG * FC_XCHG_SYNC_BYTES];
    if (g->n_rank == 1)
        return 0;
    for (int s = 0; s < pn_q4c_stages(g); s++) {
        pn_q4c_die *a = &g->die[s][0], *b = &g->die[s][1];
        g->peer[s] = g->n_rank == 2 && a->device != b->device &&
                     fc_cuda_devices_same_board(a->device, b->device) == 1 &&
                     fc_cuda_enable_peer(a->ctx, b->ctx) == 0 && link_moves_bytes(a->ctx, b->ctx) &&
                     link_moves_bytes(b->ctx, a->ctx);
        if (!g->peer[s])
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
