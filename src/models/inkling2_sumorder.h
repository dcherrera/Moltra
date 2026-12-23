/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_sumorder.h
 * @brief  One head of the flash-form attention in fp32, under a registered summation order.
 * @status New 2026-12-19 (Inkling p150 build 11: the fp32 summation-order null ensemble).
 * @issues None
 * @todo None
 * Eight orders (PN_IK_SUM_ORDERS). Each is the same softmax in exact arithmetic: the sink is the
 * seed max, the seed sum is 1, masked positions contribute nothing. They differ in fp32 association.
 *   0  256-position blocks, forward, sequential dot, sequential exp-sum and P.V
 *   1  online (one position a step), newest position first
 *   2  one 256-block; the head-dim dot and the bias dot are balanced pairwise trees
 *   3  one 256-block; the exp-sum and P.V are balanced pairwise trees
 *   4  blocks of 8, forward, sequential
 *   5  blocks of 16, forward, sequential
 *   6  blocks of 32, forward, sequential
 *   7  online, even positions then odd
 * `q` is already scaled. `k` and `v` are the group's rows at stride `kd` (position j at j * kd).
 * `bias` is row-major [dist][n_rel], or NULL. `swa` > 0 drops distances >= swa. `n` is the count
 * of positions (the last one's index is n - 1).
 */
#ifndef PN_INKLING2_SUMORDER_H
#define PN_INKLING2_SUMORDER_H

#define PN_IK_SUM_ORDERS 8u

void pn_ik_flash_order(const float *q, const float *r, const float *k, const float *v, const float *bias, int n,
                       int hd, int kd, int n_rel, int rel_rows, int swa, float sink, unsigned order, float *out);

#endif
