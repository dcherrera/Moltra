/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   oracle_ops.h
 * @brief  ggml's CPU op numerics on a baseline x86-64 build (SSE2 only), bit for bit.
 *
 * The llama.cpp oracle is built with every x86 extension past SSE2 off, so ggml-cpu runs
 * its scalar paths (no GGML_SIMD: double-accumulated dots, Q8_0 activation blocks from
 * quantize_row_q8_0_ref) except where vec.h has an SSE2 branch: ggml_v_expf lanes in
 * silu / swiglu / soft_max. Each function here reproduces one ggml op or kernel in the
 * same rounding order. Names follow the ggml function they mirror.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PANTHEON_ORACLE_OPS_H
#define PANTHEON_ORACLE_OPS_H

#include <stddef.h>
#include <stdint.h>

#include "../core/qweight.h"
#include "oracle_pool.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * ggml_compute_fp32_to_fp16 (round to nearest even).
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
uint16_t pn_oracle_fp32_to_fp16(float f);

/** fp16 -> fp32 (exact). Thread-safe: yes. Reentrant: yes. Signal-safe: yes */
float pn_oracle_fp16_to_fp32(uint16_t h);

/**
 * ggml_compute_fp32_to_bf16 (nearest even, quiet NaN).
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
uint16_t pn_oracle_fp32_to_bf16(float f);

/** bf16 -> fp32 (exact). Thread-safe: yes. Reentrant: yes. Signal-safe: yes */
float pn_oracle_bf16_to_fp32(uint16_t h);

/**
 * x through fp16 and back (a store to an f16 cache).
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
float pn_oracle_round_fp16(float x);

/**
 * One lane of ggml_v_expf (SSE2 branch, no FMA).
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
float pn_oracle_vexpf(float x);

/**
 * ggml_silu_f32: x / (1 + expf(-x)), libm expf.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
float pn_oracle_silu(float x);

/** ggml sigmoid op: 1 / (1 + expf(-x)). Thread-safe: yes. Reentrant: yes. Signal-safe: yes */
float pn_oracle_sigmoid(float x);

/**
 * ggml softplus op: x > 20 ? x : log1pf(expf(x)).
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
float pn_oracle_softplus(float x);

/**
 * ggml_vec_silu_f32 on a row: ggml_v_silu lanes for each whole group of 4, ggml_silu_f32
 * for the tail. y may alias x.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
void pn_oracle_silu_row(int n, float *y, const float *x);

/**
 * ggml_vec_swiglu_f32: silu(x) * g with the same lane / tail split.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
void pn_oracle_swiglu_row(int n, float *y, const float *x, const float *g);

/**
 * ggml soft_max op on one row (scale 1, no mask, no sinks): max, ggml_vec_soft_max_f32
 * (v_expf lanes, (a + b) + (c + d) lane sums, double total), then times (float)(1 / sum).
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
void pn_oracle_soft_max_row(int n, float *y, const float *x);

/**
 * ggml rms_norm op on one row, then the optional weight multiply (build_norm):
 * y = (x * (1 / sqrtf((float)(sum x^2 in double / n) + eps))) * w.
 *
 * @param w  weight [n], or NULL for the plain norm
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
void pn_oracle_rms_norm_row(int n, float eps, const float *x, const float *w, float *y);

/**
 * ggml_vec_dot_f32, scalar build: products in float, sum in double.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
float pn_oracle_dot_f32(int n, const float *x, const float *y);

/**
 * ggml_vec_sum_f32 / sum_rows: double sum, rounded to float.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
float pn_oracle_sum_f32(int n, const float *x);

/**
 * ggml_vec_dot_f16 on f16 rows (double sum of exact products).
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
float pn_oracle_dot_f16(int n, const uint16_t *x, const uint16_t *y);

/**
 * ggml_vec_dot_f16_f32 (F16's vec_dot_type is F32 at 74e7f44, so f16 K meets an f32 q):
 * products fp16(x) * y in float, sum in double.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
float pn_oracle_dot_f16_f32(int n, const uint16_t *x, const float *y);

/**
 * quantize_row_q8_0_ref: n / 32 blocks of [fp16 d][32 x int8].
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
void pn_oracle_quantize_q8_0(int n, const float *x, uint8_t *out);

/** Bytes pn_oracle_matvec needs as scratch for an input of n columns. */
size_t pn_oracle_matvec_scratch_bytes(int n);

/**
 * ggml mul_mat of a weight by one f32 column, as the CPU backend computes it: the column
 * converted to the weight's vec_dot_type (Q8_0 -> Q8_0 blocks, BF16 -> bf16, F16 -> f16,
 * F32 -> as is), then one vec_dot per weight row.
 *
 * @param scratch  pn_oracle_matvec_scratch_bytes(w->cols) bytes
 * @return         0, or -1 (stderr) for a weight type the oracle does not cover
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
int pn_oracle_matvec(const pn_qweight *w, const float *x, float *y, void *scratch);

/** Matvecs of at least this many weights split their rows over the pool. */
#define PN_ORACLE_MATVEC_MT_MIN (1L << 18)

/** pn_oracle_matvec with the rows split over pool (NULL: serial); same bits for any pool. */
int pn_oracle_matvec_pool(pn_oracle_pool *pool, const pn_qweight *w, const float *x, float *y,
                          void *scratch);

/**
 * The rope cache of one position (ggml_rope_cache_init / ggml_mrope_cache_init with equal
 * section positions, no YaRN): theta starts at (float)pos and is multiplied by
 * powf(base, -2 / n_dims) per pair; cache[2i] = cosf, cache[2i + 1] = sinf.
 *
 * @param cache  out [n_dims]
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
void pn_oracle_rope_cache(int64_t pos, float base, int n_dims, float *cache);

/**
 * NeoX rotation (rotate_pairs, n_offset n_dims / 2) of the first n_dims of a head, in place.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
void pn_oracle_rope_neox(int n_dims, const float *cache, float *x);

#ifdef __cplusplus
}
#endif

#endif /* PANTHEON_ORACLE_OPS_H */
