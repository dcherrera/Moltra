/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_cuda_ledger.c
 * @brief  Qwen4 K80 forward: where each die's memory goes, printed once per load.
 *
 * The driver's use of a die (total - free) is split into what it took before the handle's
 * first allocation (context, PTX modules, cuBLAS), the handle's fc_buffer allocations by
 * class (fc_ctx_alloc_bytes between marks) and the rest (the driver's allocation rounding
 * and anything else on the die). One line per trunk die and per engram die.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifdef USE_CUDA

#include "qwen4exp_cuda_internal.h"

#include <stdio.h>

typedef struct pn_qwen4exp_cuda pn_q4c;

static const char *const CLASS_NAME[PN_Q4C_MEM_N] = { "embd", "head", "ple", "engram", "hc",
                                                      "block", "moe", "scratch", "state" };

/* The ledger of ctx's die: a trunk die's or a shard's (a shard on a trunk die shares it). */
static pn_q4c_ledger *ledger_of(pn_q4c *g, fc_cuda_ctx *ctx) {
    for (int s = 0; s < g->n_stage; s++)
        for (int p = 0; p < g->n_rank; p++)
            if (g->die[s][p].ctx == ctx)
                return &g->mem_die[s][p];
    for (int i = 0; i < g->n_shard; i++)
        if (g->shard[i].ctx == ctx)
            return &g->mem_shard[i];
    return NULL;
}

static void init_one(fc_cuda_ctx *ctx, pn_q4c_ledger *l) {
    size_t free_b = 0, total_b = 0;
    if (ctx && fc_mem_info_ctx(ctx, &free_b, &total_b) == 0) {
        l->total = total_b;
        l->free_at_init = free_b + fc_ctx_alloc_bytes(ctx);
    }
}

void pn_q4c_ledger_init(pn_q4c *g) {
    for (int s = 0; s < g->n_stage; s++)
        for (int p = 0; p < g->n_rank; p++)
            init_one(g->die[s][p].ctx, &g->mem_die[s][p]);
    for (int i = 0; i < g->n_shard; i++)
        if (g->shard[i].own_ctx)
            init_one(g->shard[i].ctx, &g->mem_shard[i]);
}

size_t pn_q4c_ledger_mark(fc_cuda_ctx *ctx) { return ctx ? fc_ctx_alloc_bytes(ctx) : 0; }

void pn_q4c_ledger_add(pn_q4c *g, fc_cuda_ctx *ctx, int cls, size_t mark) {
    pn_q4c_ledger *l = ledger_of(g, ctx);
    const size_t now = pn_q4c_ledger_mark(ctx);
    if (l && cls >= 0 && cls < PN_Q4C_MEM_N && now >= mark)
        l->cls[cls] += now - mark;
}

static void print_one(fc_cuda_ctx *ctx, const pn_q4c_ledger *l, const char *role) {
    size_t free_b = 0, total_b = 0, alloc = 0;
    if (!ctx || fc_mem_info_ctx(ctx, &free_b, &total_b) != 0)
        return;
    const size_t used = total_b - free_b, context = l->total - l->free_at_init;
    char line[512];
    int at = snprintf(line, sizeof(line), "qwen4exp mem: die %d (%s): used %zu of %zu MiB = "
                      "context %zu", fc_cuda_ctx_device_id(ctx), role, used >> 20, total_b >> 20,
                      context >> 20);
    for (int c = 0; c < PN_Q4C_MEM_N && at > 0 && (size_t)at < sizeof(line); c++) {
        alloc += l->cls[c];
        if (l->cls[c])
            at += snprintf(line + at, sizeof(line) - (size_t)at, " + %s %zu", CLASS_NAME[c],
                           l->cls[c] >> 20);
    }
    const long long other = (long long)used - (long long)context - (long long)alloc;
    fprintf(stderr, "%s + other %lld MiB (free %zu MiB)\n", line, other / (1 << 20), free_b >> 20);
}

void pn_q4c_ledger_print(pn_q4c *g) {
    char role[64];
    for (int s = 0; s < g->n_stage; s++)
        for (int p = 0; p < g->n_rank; p++) {
            snprintf(role, sizeof(role), "stage %d rank %d", s, p);
            print_one(g->die[s][p].ctx, &g->mem_die[s][p], role);
        }
    for (int i = 0; i < g->n_shard; i++)
        if (g->shard[i].own_ctx) {
            snprintf(role, sizeof(role), "engram %d%s", i, g->side ? " + side" : "");
            print_one(g->shard[i].ctx, &g->mem_shard[i], role);
        }
}

#endif /* USE_CUDA */
