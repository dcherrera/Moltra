/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_diff_sampler.h
 * @brief  Flow-matching samplers over a pn_diff_sigmas schedule: the Euler ODE step, the clean
 *         estimate x0 = x - sigma*v, renoising (x = (1 - sigma)*x0 + sigma*noise, for SDE steps and
 *         image-to-image starts), classifier-free guidance, and a loop driver with a per-step
 *         callback that can cancel.
 *
 * Velocity convention: v = dx/dsigma (the model's raw output, sign-corrected by the caller), so an
 * Euler step is x += (sigma_next - sigma) * v. Each element op rounds every product before its add
 * (built without contraction), as the reference's separate tensor ops do.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_DIFF_SAMPLER_H
#define PN_DIFF_SAMPLER_H

#include <stddef.h>

#include "pn_diff_sched.h"

#ifdef __cplusplus
extern "C" {
#endif

/** x += (sigma_next - sigma) * v; dt is formed once in f32. */
void pn_diff_euler_step(float *x, const float *v, size_t n, float sigma, float sigma_next);

/** x0 = x - sigma * v. `x0` may alias `x`. */
void pn_diff_flow_x0(float *x0, const float *x, const float *v, size_t n, float sigma);

/** x = (1 - sigma) * x0 + sigma * noise. `x` may alias `x0`. */
void pn_diff_flow_renoise(float *x, const float *x0, const float *noise, size_t n, float sigma);

/** out = uncond + scale * (cond - uncond). `out` may alias either input. */
void pn_diff_cfg(float *out, const float *cond, const float *uncond, size_t n, float scale);

/**
 * The model: write the velocity at (x, sigma) of schedule step `step` into v_out. 0, or nonzero
 * to stop (error).
 */
typedef int (*pn_diff_velocity_fn)(const float *x, float sigma, int step, float *v_out, void *model);

/** Called after each finished step (1-based count of `total`); nonzero cancels. */
typedef int (*pn_diff_step_fn)(int done, int total, void *user);

/** Result of pn_diff_sample_euler. */
enum { PN_DIFF_OK = 0, PN_DIFF_ERROR = -1, PN_DIFF_CANCELLED = -2 };

/**
 * Euler ODE over steps [start, s->n) of the schedule, in place on x[0 .. n). `v` is caller scratch
 * of n floats. The last step lands on the terminal sigma 0, so it is the clean estimate
 * x0 = x - sigma*v. Returns PN_DIFF_OK, PN_DIFF_CANCELLED
 * (on_step asked to stop; x holds the last finished step) or PN_DIFF_ERROR.
 *
 * Thread-safe: yes (no shared state). Reentrant: yes. Signal-safe: no
 */
int pn_diff_sample_euler(float *x, size_t n, const pn_diff_sigmas *s, int start,
                         pn_diff_velocity_fn model_fn, void *model, float *v, pn_diff_step_fn on_step,
                         void *user);

#ifdef __cplusplus
}
#endif

#endif /* PN_DIFF_SAMPLER_H */
