/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_ctlattn.h
 * @brief  One visit's attention side with chosen roles' inputs recomputed under a card form: each role's depth-mix
 *         output through its loop controller (pn_ik_control_form_at) and attention norm, or (off the loop visits) the
 *         mix output at the form's piece format into the norm; then that role's projections, the k / v conv, clips and
 *         norms, the fp64 attention (ref64's probe), the gate, W_o and the post conv.
 * @status New 2026-12-30 (build 20: the attention side's controllers in the CPU shadow).
 * @issues None
 * @todo None
 * Roles (PN_IK_AF_* in inkling2_attnprobe.h): q is q, rel, sink and the gate (all read the q role's input); k is k and
 * k_dyn; v is v and v_dyn. A role not named keeps the trajectory's values. Form 0 on every role is inkling2_forward.c
 * attn_inputs() + attention() op for op, so its contribution equals ref64's bit for bit.
 * The card today (inkling2_tt.c ik_tt_project, stream 2): the attention mix output is a bf16 strip (in_s), the
 * messages bf16 strips (msg_v); on a loop visit ik_tt_control (norms on the strips, gates packed bf16), then the
 * attention norm on the bf16 ctl strip; off the loop visits the norm on the mix's bf16 strip.
 */
#ifndef PN_INKLING2_CTLATTN_H
#define PN_INKLING2_CTLATTN_H

#include "inkling2.h"
#include "inkling2_ctlform.h"

/** The trajectory's attention side at one visit, as the shadow holds it (inkling2_forward.c attention()). */
typedef struct {
    const float *in[3];               /* each role's depth-mix output, before its controller and norm [E] */
    const float *msgs;                /* [3][E] the q / k / v messages, or NULL off the loop visits */
    const float *q, *r, *sink, *gate; /* the trajectory's: q and r after the clips and tau */
    const float *hk, *hv;             /* the k / v conv history before this position's conv [conv - 1][KD] */
    const float *ha;                  /* the post conv's history [conv - 1][E] */
    float *k, *v;                     /* the slot's cache; row pos is the trajectory's (restored on return) */
    int il, pos;
    float tau;
} pn_ik_ca_visit;

/**
 * The visit's attention contribution av [E] (after the post conv) with the roles in `flags` (PN_IK_AF_*) recomputed
 * under form `flags & PN_IK_CF_ALL`, the attention in fp64 (pn_ik_probe_attend PN_IK_PROBE_F64, flash block 256).
 * diff[3]: the recomputed elements unequal to the trajectory's (the q role's q, r, sink and gate; k; v).
 */
void pn_ik_ctl_attn(const pn_ik_model *m, const pn_ik_ca_visit *vt, unsigned flags, pn_ik_cf_mv_fn mv, void *mv_user,
                    float *av, int diff[3]);

#endif
