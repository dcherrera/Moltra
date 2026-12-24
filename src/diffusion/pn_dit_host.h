/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_dit_host.h
 * @brief  Host-side tables for a DiT forward, computed once per request and uploaded: the sinusoidal
 *         timestep embedding and the RoPE cos / sin tables (multi-axis, as Z-Image's 3-axis positions;
 *         one-axis, as Qwen-style NEOX models), each with its reference's float semantics.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_DIT_HOST_H
#define PN_DIT_HOST_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * out[0 .. dim) = cos(t * f_k) for k < dim/2, then sin(t * f_k); f_k = exp(-ln(max_period) * k / (dim/2)).
 * f32 throughout, as the reference computes it (dim even). Returns 0, or -1.
 */
int pn_dit_timestep_embed(float t, int dim, float max_period, float *out);

/**
 * Multi-axis RoPE table: pos is [rows][n_axes] integer positions; axis a covers axes_dims[a] dims of the
 * head (axes_dims sum to head_dim), pairs in axis order. Pair p of axis a has angle pos * theta^(-2j/d_a)
 * (j its index within the axis), formed in double and rounded to f32; cos / sin in f32.
 * cos_out / sin_out are [rows][head_dim / 2]. Returns 0, or -1.
 */
int pn_dit_rope_table_axes(const int *pos, int rows, int n_axes, const int *axes_dims, double theta,
                           float *cos_out, float *sin_out);

/**
 * One-axis RoPE table (Hugging Face Qwen-style): inv_freq_j = 1 / theta^(2j/head_dim) in f32, angle =
 * pos * inv_freq in f32. cos_out / sin_out are [rows][head_dim / 2]. Returns 0, or -1.
 */
int pn_dit_rope_table_1d(const int *pos, int rows, int head_dim, float theta, float *cos_out, float *sin_out);

#ifdef __cplusplus
}
#endif

#endif /* PN_DIT_HOST_H */
