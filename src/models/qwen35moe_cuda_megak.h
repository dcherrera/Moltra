/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen35moe_cuda_megak.h
 * @brief  qwen35moe K80 decode: the graph sites' capture as a megakernel (foundry fc_megak),
 *         the third segment mode beside direct launches and graphs.
 * @status Lever (K80 decode). Off by default (QWEN35_MEGAK=1 turns it on).
 * @issues None
 * @todo   None
 *
 * The forward's graph sites call these in place of fc_graph_begin_ctx / fc_graph_end_ctx /
 * fc_graph_launch / fc_graph_free. Off, they are those calls. On, a capture records the body
 * into a megakernel table (nothing runs, as a capture) and the returned graph is one capture of
 * that table's replay: the site keeps its graph, its keys and its drop rules.
 */
#ifndef PN_QWEN35MOE_CUDA_MEGAK_H
#define PN_QWEN35MOE_CUDA_MEGAK_H

#ifdef USE_CUDA

#include "cuda/fc_cuda.h"

/* 1 while QWEN35_MEGAK=1 and no replay has aborted in this process. */
int qw_megak_on(void);

/* Start a capture on ctx: a megakernel recording when on (and ctx can run it), else a graph
 * capture. 0, or -1 (nothing started). */
int qw_cap_begin(fc_cuda_ctx *ctx);

/* End the capture qw_cap_begin started on ctx. The graph (a megakernel table's replay, or the
 * captured launches), or NULL (the capture failed; nothing ran). */
fc_graph *qw_cap_end(fc_cuda_ctx *ctx);

/* fc_graph_launch, refusing (-1) a megakernel graph once the megakernel is off. */
int qw_graph_launch(fc_graph *gr);

/* fc_graph_free, and the megakernel table behind gr if it has one (NULL is a no-op). */
void qw_graph_free(fc_graph *gr);

/* After a pass's last sync: 0, or -1 when a replay on one of the n contexts aborted (a bounded
 * wait timed out; that pass's rows are broken). The megakernel is then off for the process,
 * and every megakernel graph refuses to launch (its site drops it and recaptures). */
int qw_megak_pass_check(fc_cuda_ctx *const *ctx, int n);

#endif /* USE_CUDA */

#endif /* PN_QWEN35MOE_CUDA_MEGAK_H */
