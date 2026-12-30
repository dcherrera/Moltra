/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_ctlform.h
 * @brief  A loop visit's FFN controller and norm (to the router input) under a card form: where the mix output and
 *         the message enter it (fp32, hi + lo, or bf16), what its two rms norms read, and whether its gates are packed
 *         bf16 between steps as the card's eltwise ops pack them.
 * @status New 2026-12-30 (build 19, plan 5.3e/f-6d: the CPU pick of the mix output's format). Build 20: any
 *         controller and the norm after it (pn_ik_control_form_at: the attention side's q / k / v roles).
 * @issues None
 * @todo None
 * Form 0 is inkling2_forward.c control() + the FFN norm, op for op: g = [rms(x); rms(msg)], d = Down g,
 * gain = G d, forget = F d (each matvec through `mv`, which rounds as the caller's floor does),
 * ctl = (x - tanh(forget) x) + tanh(gain) msg, out = rmsnorm(ctl) * ffn_norm.
 * The card today (inkling2_tt.c ik_tt_control + the FFN norm, stream 2): x and msg are bf16 strips, the norms read
 * them, the gates are three descriptors each packing bf16 (xs = x - tanh(f) x, ys = tanh(g) msg, ctl = xs + ys).
 */
#ifndef PN_INKLING2_CTLFORM_H
#define PN_INKLING2_CTLFORM_H

#include "inkling2.h"

enum {
    PN_IK_CF_X_BF16 = 1u,  /* x (the FFN mix output) packed bf16 nearest-even at the controller */
    PN_IK_CF_X_HL = 2u,    /* x as hi + lo (two bf16, about 2^-17 relative); neither bit: fp32 (three pieces) */
    PN_IK_CF_M_BF16 = 4u,  /* the message likewise */
    PN_IK_CF_M_HL = 8u,
    PN_IK_CF_NORM_HI = 16u, /* the two rms norms read x's and msg's hi piece (bf16): the card's norm reads one strip */
    PN_IK_CF_GATES = 32u,   /* the card's gates: xs, ys and ctl each packed bf16 before the next step */
    PN_IK_CF_ALL = 63u
};

/** y = W x as the caller's forward runs it (the floor's operand rounding included). */
typedef void (*pn_ik_cf_mv_fn)(void *user, const pn_qweight *w, const float *x, float *y);

/** bf16 of v, nearest-even (finite v). */
float pn_ik_cf_bf16(float v);

/** v's value at a piece format: PN_IK_CF_X_BF16 / _X_HL bits of `fmt` (bits 0-1), else v. */
float pn_ik_cf_piece(float v, unsigned fmt);

/**
 * Loop controller c of layer L and the norm after it (gamma, eps) under `form` (PN_IK_CF_*): out [E]. x, msg [E];
 * R the gate rank. c 0-2 with an attention norm: the q / k / v roles' inputs (build 20); 3 with the FFN norm: the
 * router's.
 */
void pn_ik_control_form_at(const pn_ik_layer *L, int c, const float *gamma, int E, int R, float eps, const float *x,
                           const float *msg, unsigned form, pn_ik_cf_mv_fn mv, void *mv_user, float *out);

/**
 * The FFN controller (controller 3) of layer L and the FFN norm under `form` (PN_IK_CF_*): out [E] is the router's
 * input before its own bf16 operand rounding. x, msg [E]; R the gate rank; eps the model's rms eps.
 */
void pn_ik_control_form(const pn_ik_layer *L, int E, int R, float eps, const float *x, const float *msg, unsigned form,
                        pn_ik_cf_mv_fn mv, void *mv_user, float *out);

#endif
