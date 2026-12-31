/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_sample.c
 * @brief  ACE-Step turbo sampler (see acestep_sample.h).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "acestep_sample.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../diffusion/pn_diff_rng.h"
#include "../diffusion/pn_diff_sched.h"

void pn_ace_sample_defaults(pn_ace_sample_opts *o)
{
    memset(o, 0, sizeof(*o));
    o->steps = 8;
    o->shift = 3.0f;
    pn_ace_dcw_defaults(&o->dcw);
}

int pn_ace_sample_loop(int T, int oc, int cc, const float *context, const pn_ace_sample_opts *o,
                       pn_ace_velocity_fn velocity, void *vctx, float *x0, pn_diff_step_fn on_step, void *user,
                       pn_ace_dump_fn dump, void *duser)
{
    const size_t n = (size_t)T * oc, w = (size_t)cc + oc;
    pn_diff_sigmas s;
    if (!o || T <= 0 || pn_diff_sched_flow(o->steps, o->shift, &s) != 0)
        return PN_DIFF_ERROR;
    float *x = malloc(sizeof(float) * n), *v = malloc(sizeof(float) * n), *den = malloc(sizeof(float) * n);
    float *xin = malloc(sizeof(float) * (size_t)T * w);
    float *scratch = malloc(sizeof(float) * (size_t)pn_ace_dcw_scratch(T, oc));
    int rc = x && v && den && xin && scratch ? PN_DIFF_OK : PN_DIFF_ERROR;
    if (rc == PN_DIFF_OK) {
        pn_diff_rng g;
        pn_diff_rng_seed(&g, o->seed);
        pn_diff_rng_randn(&g, x, n, 1);
        if (dump)
            dump("noise", x, T, oc, duser);
    }
    for (int i = 0; rc == PN_DIFF_OK && i < s.n; i++) {
        const float t = s.sigma[i];
        const float *ctx = o->context_after && i >= o->switch_step ? o->context_after : context;
        for (int f = 0; f < T; f++) {  /* per frame: the context, then x_t */
            memcpy(xin + (size_t)f * w, ctx + (size_t)f * cc, sizeof(float) * cc);
            memcpy(xin + (size_t)f * w + cc, x + (size_t)f * oc, sizeof(float) * oc);
        }
        if (velocity(xin, t, i, v, vctx) != 0) {
            rc = PN_DIFF_ERROR;
            break;
        }
        char name[32];
        if (dump) {
            snprintf(name, sizeof(name), "dit_step%d_vt", i);
            dump(name, v, T, oc, duser);
        }
        if (i == s.n - 1) {
            pn_diff_flow_x0(x0, x, v, n, t);
            if (dump)
                dump("dit_x0", x0, T, oc, duser);
        } else {
            pn_diff_flow_x0(den, x, v, n, t);  /* the clean estimate DCW pushes away from */
            pn_diff_euler_step(x, v, n, t, s.sigma[i + 1]);
            if (pn_ace_dcw_apply(&o->dcw, x, den, T, oc, t, scratch) != 0) {
                rc = PN_DIFF_ERROR;
                break;
            }
            if (dump) {
                snprintf(name, sizeof(name), "dit_step%d_xt", i);
                dump(name, x, T, oc, duser);
            }
        }
        if (on_step && on_step(i + 1, s.n, user) != 0 && i < s.n - 1)
            rc = PN_DIFF_CANCELLED;
    }
    free(x);
    free(v);
    free(den);
    free(xin);
    free(scratch);
    return rc;
}

typedef struct {
    const pn_ace_dit *m;
    const pn_ace_dit_cond *c, *c_after;  /* c_after: from switch_step on (NULL: c throughout) */
    int switch_step;
    pn_ace_dit_run *r;
    pn_ace_dump_fn dump;
    void *duser;
} dit_ctx;

static int dit_velocity(const float *xin, float t, int step, float *v, void *ctx)
{
    const dit_ctx *d = ctx;
    const pn_ace_dit_cond *c = d->c_after && step >= d->switch_step ? d->c_after : d->c;
    return pn_ace_dit_forward(d->m, c, d->r, xin, t, v, step == 0 ? d->dump : NULL, d->duser);
}

int pn_ace_sample_switch(const pn_ace_dit *m, const pn_ace_dit_cond *c, const pn_ace_dit_cond *c_after,
                         pn_ace_dit_run *r, const float *context, const pn_ace_sample_opts *o, float *x0,
                         pn_diff_step_fn on_step, void *user, pn_ace_dump_fn dump, void *duser)
{
    dit_ctx d = { m, c, o->context_after ? c_after : NULL, o->switch_step, r, dump, duser };
    return pn_ace_sample_loop(r->T, m->out_ch, m->in_ch - m->out_ch, context, o, dit_velocity, &d, x0, on_step, user,
                              dump, duser);
}

int pn_ace_sample(const pn_ace_dit *m, const pn_ace_dit_cond *c, pn_ace_dit_run *r, const float *context,
                  const pn_ace_sample_opts *o, float *x0, pn_diff_step_fn on_step, void *user, pn_ace_dump_fn dump,
                  void *duser)
{
    pn_ace_sample_opts one = *o;
    one.context_after = NULL;
    return pn_ace_sample_switch(m, c, NULL, r, context, &one, x0, on_step, user, dump, duser);
}
