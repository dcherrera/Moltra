/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_ctlform.c
 * @brief  A loop controller and the norm after it under a card form (inkling2_ctlform.h).
 * @status New 2026-12-30; build 20: any controller and norm (the attention side's q / k / v too).
 * @issues None
 * @todo   None
 */
#include "inkling2_ctlform.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

float pn_ik_cf_bf16(float v) {
    uint32_t b;

    memcpy(&b, &v, sizeof b);
    b = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;
    memcpy(&v, &b, sizeof v);
    return v;
}

float pn_ik_cf_piece(float v, unsigned fmt) {
    const float h = pn_ik_cf_bf16(v);

    if (fmt & PN_IK_CF_X_BF16)
        return h;
    if (fmt & PN_IK_CF_X_HL)
        return h + pn_ik_cf_bf16(v - h);
    return v;
}

void pn_ik_control_form_at(const pn_ik_layer *L, int c, const float *gamma, int E, int R, float eps, const float *x,
                           const float *msg, unsigned form, pn_ik_cf_mv_fn mv, void *mv_user, float *out) {
    float *xc = calloc((size_t)E, sizeof(float)), *mc = calloc((size_t)E, sizeof(float));
    float *nx = calloc((size_t)E, sizeof(float)), *nm = calloc((size_t)E, sizeof(float));
    float *g = calloc((size_t)(2 * E), sizeof(float)), *d = calloc((size_t)R, sizeof(float));
    float *gain = calloc((size_t)E, sizeof(float)), *forget = calloc((size_t)E, sizeof(float));

    if (!xc || !mc || !nx || !nm || !g || !d || !gain || !forget)
        abort();
    for (int i = 0; i < E; i++) {
        xc[i] = pn_ik_cf_piece(x[i], form & 3u);
        mc[i] = pn_ik_cf_piece(msg[i], (form >> 2) & 3u);
        nx[i] = (form & PN_IK_CF_NORM_HI) ? pn_ik_cf_bf16(x[i]) : xc[i];
        nm[i] = (form & PN_IK_CF_NORM_HI) ? pn_ik_cf_bf16(msg[i]) : mc[i];
    }
    pn_ik_rmsnorm(nx, NULL, E, 1e-6f, g);
    pn_ik_rmsnorm(nm, NULL, E, 1e-6f, g + E);
    mv(mv_user, &L->ctrl_down[c], g, d);
    mv(mv_user, &L->ctrl_gain[c], d, gain);
    mv(mv_user, &L->ctrl_forget[c], d, forget);
    if (form & PN_IK_CF_GATES) {
        for (int i = 0; i < E; i++) {
            const float xs = pn_ik_cf_bf16(xc[i] - tanhf(forget[i]) * xc[i]), ys = pn_ik_cf_bf16(tanhf(gain[i]) * mc[i]);

            out[i] = pn_ik_cf_bf16(xs + ys);
        }
    } else { /* control()'s loop, as written there */
        for (int i = 0; i < E; i++)
            out[i] = (xc[i] - tanhf(forget[i]) * xc[i]) + tanhf(gain[i]) * mc[i];
    }
    pn_ik_rmsnorm(out, gamma, E, eps, out);
    free(xc), free(mc), free(nx), free(nm), free(g), free(d), free(gain), free(forget);
}

void pn_ik_control_form(const pn_ik_layer *L, int E, int R, float eps, const float *x, const float *msg, unsigned form,
                        pn_ik_cf_mv_fn mv, void *mv_user, float *out) {
    pn_ik_control_form_at(L, 3, L->ffn_norm, E, R, eps, x, msg, form, mv, mv_user, out);
}
