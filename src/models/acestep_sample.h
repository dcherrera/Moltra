/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_sample.h
 * @brief  The ACE-Step 1.5 turbo sampler: seeded noise (torch CUDA randn, bf16-rounded), the linear + shift flow
 *         schedule, Euler ODE steps of the velocity with the DCW correction after each, and the clean estimate
 *         x0 = x - v * t at the last step. Turbo has no CFG. The loop takes any velocity (pn_ace_sample_loop); the
 *         DiT binding is pn_ace_sample.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ACESTEP_SAMPLE_H
#define PN_ACESTEP_SAMPLE_H

#include <stdint.h>

#include "../diffusion/pn_diff_sampler.h"
#include "acestep_dcw.h"
#include "acestep_dit.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int steps;       /* turbo: 8 */
    float shift;     /* turbo: 3 */
    uint64_t seed;
    pn_ace_dcw dcw;  /* the Python original's turbo default; PN_ACE_DCW_OFF is the C reference's default */
    const float *context_after;  /* cover strength < 1: from step switch_step on, this context (and the caller's
                                  * second condition); NULL: one context throughout */
    int switch_step;
} pn_ace_sample_opts;

/** 8 steps, shift 3, seed 0, DCW double 0.05 / 0.02. */
void pn_ace_sample_defaults(pn_ace_sample_opts *o);

/** The velocity at timestep t for the DiT input xin[T][cc + oc] (per frame: context, then x_t) into v[T][oc]. */
typedef int (*pn_ace_velocity_fn)(const float *xin, float t, int step, float *v, void *ctx);

/**
 * The loop for T frames of oc latent channels and context[T][cc]: x0[T][oc] out. `on_step` (may be NULL) runs after
 * each step; nonzero cancels. `dump` (may be NULL) gets "noise", "dit_step<i>_vt", "dit_step<i>_xt" and "dit_x0".
 * PN_DIFF_OK, PN_DIFF_CANCELLED or PN_DIFF_ERROR.
 *
 * Thread-safe: yes (no shared state). Reentrant: yes. Signal-safe: no
 */
int pn_ace_sample_loop(int T, int oc, int cc, const float *context, const pn_ace_sample_opts *o,
                       pn_ace_velocity_fn velocity, void *vctx, float *x0, pn_diff_step_fn on_step, void *user,
                       pn_ace_dump_fn dump, void *duser);

/** The loop on the DiT with the cover switch: from o->switch_step on, o->context_after and c_after (when
 *  o->context_after is set). Same returns as the loop. */
int pn_ace_sample_switch(const pn_ace_dit *m, const pn_ace_dit_cond *c, const pn_ace_dit_cond *c_after,
                         pn_ace_dit_run *r, const float *context, const pn_ace_sample_opts *o, float *x0,
                         pn_diff_step_fn on_step, void *user, pn_ace_dump_fn dump, void *duser);

/** The loop on the DiT (T = r->T); its step-0 stages go to `dump` too. Same returns. */
int pn_ace_sample(const pn_ace_dit *m, const pn_ace_dit_cond *c, pn_ace_dit_run *r, const float *context,
                  const pn_ace_sample_opts *o, float *x0, pn_diff_step_fn on_step, void *user, pn_ace_dump_fn dump,
                  void *duser);

#ifdef __cplusplus
}
#endif

#endif /* PN_ACESTEP_SAMPLE_H */
