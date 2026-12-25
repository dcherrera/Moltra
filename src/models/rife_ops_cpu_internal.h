/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_ops_cpu_internal.h
 * @brief  Pieces of the C reference RIFE ops (rife_ops_cpu.c) that the host BLAS backend
 *         (rife_ops_blas.c) shares: im2col, col2im, the bias + LeakyReLU epilogue, argument checks.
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
/** 0 when the op's arguments are usable, else -1. */
int pn_rife_cpu_conv_check(const pn_rife_conv *p, const float *y, const float *x, const float *wt);
int pn_rife_cpu_convt_check(const pn_rife_convt *p, const float *y, const float *x, const float *wt);

#endif /* PN_MODELS_RIFE_OPS_CPU_INTERNAL_H */
