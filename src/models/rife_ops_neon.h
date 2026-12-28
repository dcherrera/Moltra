/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_ops_neon.h
 * @brief  NEON row kernels for the host RIFE backend: bilinear resize and border warp, four pixels per
 *         step. Same arguments and the same per-element arithmetic (products rounded before their adds,
 *         same order) as the C reference's row functions in rife_ops_cpu_internal.h, so bit-exact with them.
 *         PN_RIFE_NEON is defined when they are built (AArch64 / ARM NEON targets).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_MODELS_RIFE_OPS_NEON_H
#define PN_MODELS_RIFE_OPS_NEON_H

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#define PN_RIFE_NEON 1

/** pn_rife_cpu_resize_rows, vectorised. Thread-safe: yes. Reentrant: yes. Signal-safe: yes */
void pn_rife_neon_resize_rows(float *y, const float *x, int h_in, int w_in, int h_out, int w_out, float mul,
                              const int *xi, const float *xl, int r0, int r1);
/** pn_rife_cpu_warp_rows, vectorised. Thread-safe: yes. Reentrant: yes. Signal-safe: yes */
void pn_rife_neon_warp_rows(float *y, const float *x, const float *flow, int c, int h, int w, int i0, int i1);
#endif

#endif /* PN_MODELS_RIFE_OPS_NEON_H */
