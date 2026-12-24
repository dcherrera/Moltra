/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_dcw.h
 * @brief  DCW (differential correction in the wavelet domain), the sampler-side correction ACE-Step 1.5 turbo runs
 *         after each Euler step: one-level Haar DWT along time of the stepped latent x and of the clean estimate
 *         y = x_before - v * t, each band pushed away from y's (xL += sL * (xL - yL), xH += sH * (xH - yH)), then
 *         the inverse DWT. sL = t * scaler, sH = (1 - t) * high_scaler ("double"; "low" / "high" use one band,
 *         "high" with (1 - t) * scaler; "pix" is x += scaler * (x - y) with no transform). Odd T zero-pads the
 *         last pair and drops it on reconstruction. f32, (a + b) / sqrt(2) as the C reference rounds it.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ACESTEP_DCW_H
#define PN_ACESTEP_DCW_H

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    PN_ACE_DCW_OFF = 0,
    PN_ACE_DCW_LOW = 1,
    PN_ACE_DCW_HIGH = 2,
    PN_ACE_DCW_DOUBLE = 3,
    PN_ACE_DCW_PIX = 4,
} pn_ace_dcw_mode;

typedef struct {
    pn_ace_dcw_mode mode;
    float scaler;       /* low band ("double", "low"), the one band ("high"), or the pix factor */
    float high_scaler;  /* high band ("double" only) */
    int on_final;       /* also correct the final x0 (the Python original does; the C reference does not) */
} pn_ace_dcw;

/** The turbo default: "double", 0.05 / 0.02, final step corrected. */
void pn_ace_dcw_defaults(pn_ace_dcw *d);

/** Floats of scratch pn_ace_dcw_apply needs for a [T][C] latent: 4 * ((T + 1) / 2) * C. */
long pn_ace_dcw_scratch(int T, int C);

/**
 * Correct x[T][C] in place towards / away from y[T][C] at timestep t (the step's current t). `scratch` holds
 * pn_ace_dcw_scratch(T, C) floats. A zero coefficient for a band leaves that band as is; with both zero (or mode
 * OFF) x is untouched. Returns 0, or -1 on bad arguments.
 *
 * Thread-safe: yes (no shared state). Reentrant: yes. Signal-safe: yes
 */
int pn_ace_dcw_apply(const pn_ace_dcw *d, float *x, const float *y, int T, int C, float t, float *scratch);

#ifdef __cplusplus
}
#endif

#endif /* PN_ACESTEP_DCW_H */
