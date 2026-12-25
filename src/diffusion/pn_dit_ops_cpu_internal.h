/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_dit_ops_cpu_internal.h
 * @brief  Shared pieces of the CPU pn_dit_ops backend: the buffer length, the GEMM and attention
 *         entry points (pn_dit_ops_cpu_mm.c), the thread count, and weight-row decoding.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_DIT_OPS_CPU_INTERNAL_H
#define PN_DIT_OPS_CPU_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "pn_dit_ops.h"

/** Elements of a CPU buffer. */
size_t pn_dit_cpu_len(const pn_dit_buf *b);

/** Threads for GEMM tiles and attention heads (0 = online cores). */
void pn_dit_cpu_set_threads(int threads);
int pn_dit_cpu_threads(void);

/** Rows [r0, r0 + n) of a weight as f32 into dst (n * w->in floats). */
void pn_dit_cpu_weight_rows(const pn_dit_weight *w, int r0, int n, float *dst);

int pn_dit_cpu_gemm(void *be, pn_dit_buf *y, const pn_dit_buf *x, const pn_dit_weight *w, int rows);
int pn_dit_cpu_attn(void *be, pn_dit_buf *out, const pn_dit_buf *q, const pn_dit_buf *k, const pn_dit_buf *v,
                    const pn_dit_attn_shape *shape);

#endif /* PN_DIT_OPS_CPU_INTERNAL_H */
