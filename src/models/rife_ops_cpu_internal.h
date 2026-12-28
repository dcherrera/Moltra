/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_ops_cpu_internal.h
 * @brief  Pieces of the C reference RIFE ops (rife_ops_cpu.c) that the host BLAS backend
 *         (rife_ops_blas.c) shares: im2col, col2im, the bias + LeakyReLU epilogue, resize and warp
 *         (whole and by row range), argument checks.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_MODELS_RIFE_OPS_CPU_INTERNAL_H
#define PN_MODELS_RIFE_OPS_CPU_INTERNAL_H

#include <stddef.h>

#include "rife.h"

/** col [c_in * 9][oh * ow], row k = ci * 9 + ky * 3 + kx; padding 1 reads zeros. */
void pn_rife_cpu_im2col3x3(float *col, const float *x, int c_in, int h, int w, int stride, int oh, int ow);
/** y[co][j] = act(y[co][j] + bias[co]) over np pixels (act: LeakyReLU(0.2) when nonzero; bias NULL = 0). */
void pn_rife_cpu_bias_act(float *y, const float *bias, int c_out, size_t np, int act);
/** y [c_out][2h][2w] from cols [c_out * 16][h * w] (row co * 16 + ky * 4 + kx), taps ky then kx ascending, + bias. */
void pn_rife_cpu_col2im4x4s2(float *y, const float *cols, const float *bias, int c_out, int h, int w);
/** Row ranges of the above, for threaded host backends (same arithmetic per element as the full calls):
 *  im2col rows k in [k0, k1); bias_act channels [co0, co1); col2im output rows r = co * 2h + oy in [r0, r1). */
void pn_rife_cpu_im2col3x3_rows(float *col, const float *x, int c_in, int h, int w, int stride, int oh, int ow,
                                int k0, int k1);
void pn_rife_cpu_bias_act_rows(float *y, const float *bias, size_t np, int act, int co0, int co1);
void pn_rife_cpu_col2im4x4s2_rows(float *y, const float *cols, const float *bias, int h, int w, int r0, int r1);
/** Source index pair and weights of output o for a bilinear resize n_in -> n_in / scale (align_corners off). */
void pn_rife_cpu_src_index(int o, int n_in, float scale, int *i0, int *i1, float *l0, float *l1);
/** resize: the column table (xi, xl: 2 * w_out each) once per call, then output rows r = ch * h_out + oy in
 *  [r0, r1); warp over rows [i0, i1). */
void pn_rife_cpu_resize_table(int *xi, float *xl, int w_in, int w_out);
void pn_rife_cpu_resize_rows(float *y, const float *x, int h_in, int w_in, int h_out, int w_out, float mul,
                             const int *xi, const float *xl, int r0, int r1);
void pn_rife_cpu_warp_rows(float *y, const float *x, const float *flow, int c, int h, int w, int i0, int i1);
int pn_rife_cpu_resize_check(const float *y, const float *x, int c, int h_in, int w_in, int h_out, int w_out);
int pn_rife_cpu_warp_check(const float *y, const float *x, const float *flow, int c, int h, int w);
/** 0 when the op's arguments are usable, else -1. */
int pn_rife_cpu_conv_check(const pn_rife_conv *p, const float *y, const float *x, const float *wt);
int pn_rife_cpu_convt_check(const pn_rife_convt *p, const float *y, const float *x, const float *wt);

#endif /* PN_MODELS_RIFE_OPS_CPU_INTERNAL_H */
