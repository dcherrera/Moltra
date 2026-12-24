/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_diff_sampler.c
 * @brief  Flow-matching sampler steps and the Euler loop driver (see pn_diff_sampler.h).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "pn_diff_sampler.h"

void pn_diff_euler_step(float *x, const float *v, size_t n, float sigma, float sigma_next) {
    const float dt = sigma_next - sigma;
    for (size_t i = 0; i < n; i++)
        x[i] = x[i] + dt * v[i];
}

void pn_diff_flow_x0(float *x0, const float *x, const float *v, size_t n, float sigma) {
    for (size_t i = 0; i < n; i++)
        x0[i] = x[i] - sigma * v[i];
}

void pn_diff_flow_renoise(float *x, const float *x0, const float *noise, size_t n, float sigma) {
    const float keep = 1.0f - sigma;
    for (size_t i = 0; i < n; i++)
        x[i] = keep * x0[i] + sigma * noise[i];
}

void pn_diff_cfg(float *out, const float *cond, const float *uncond, size_t n, float scale) {
    for (size_t i = 0; i < n; i++)
        out[i] = uncond[i] + scale * (cond[i] - uncond[i]);
}

int pn_diff_sample_euler(float *x, size_t n, const pn_diff_sigmas *s, int start,
                         pn_diff_velocity_fn model_fn, void *model, float *v, pn_diff_step_fn on_step,
                         void *user) {
    if (!x || !s || !model_fn || !v || start < 0 || start >= s->n)
        return PN_DIFF_ERROR;
    const int total = s->n - start;
    for (int i = start; i < s->n; i++) {
        if (model_fn(x, s->sigma[i], i, v, model) != 0)
            return PN_DIFF_ERROR;
        pn_diff_euler_step(x, v, n, s->sigma[i], s->sigma[i + 1]);
        if (on_step && on_step(i - start + 1, total, user) != 0)
            return PN_DIFF_CANCELLED;
    }
    return PN_DIFF_OK;
}
