/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_diff_sched.h
 * @brief  Flow-matching noise schedules: the linear table t_i = 1 - i/n over (1..0], the timestep
 *         shift t' = s*t / (1 + (s-1)*t), explicit tables, and snapping a wanted table onto a model's
 *         valid timesteps.
 *
 * A schedule of n steps holds n + 1 sigmas: sigma[0] the start, sigma[n] the terminal value (0).
 * Values are computed in double and rounded once to f32, as the reference schedulers do
 * (numpy float64 tables cast to float32).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_DIFF_SCHED_H
#define PN_DIFF_SCHED_H

#ifdef __cplusplus
extern "C" {
#endif

#define PN_DIFF_MAX_STEPS 256

/** A schedule: `n` steps, sigma[0 .. n] (sigma[n] terminal). */
typedef struct {
    int n;
    float sigma[PN_DIFF_MAX_STEPS + 1];
} pn_diff_sigmas;

/** The timestep shift s*t / (1 + (s-1)*t), in double. */
double pn_diff_shift(double t, double shift);

/**
 * Linear flow table of `steps` steps, shifted: sigma[i] = shift(1 - i/steps), sigma[steps] = 0.
 * Returns 0, or -1 when steps is outside 1..PN_DIFF_MAX_STEPS or shift <= 0.
 */
int pn_diff_sched_flow(int steps, double shift, pn_diff_sigmas *out);

/**
 * An explicit table of `n` start values (already shifted), terminal 0 appended. Values must be
 * in (0, 1] and strictly decreasing. Returns 0, or -1.
 */
int pn_diff_sched_table(const float *table, int n, pn_diff_sigmas *out);

/**
 * Snap each of `n` wanted values to the nearest of `n_valid` valid values (ties to the larger),
 * into out[0 .. n). Returns 0, or -1 when a list is empty.
 */
int pn_diff_sched_snap(const float *valid, int n_valid, const float *want, int n, float *out);

#ifdef __cplusplus
}
#endif

#endif /* PN_DIFF_SCHED_H */
