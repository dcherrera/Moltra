/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   resample.h
 * @brief  Band-limited resampling of mono float PCM to any rate (Kaiser-windowed sinc, 32 zero crossings of the
 *         lower rate each side, cutoff 0.95 of its Nyquist, beta 8.6). The same rate in and out is a copy.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_AUDIO_RESAMPLE_H
#define PN_AUDIO_RESAMPLE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Resample `n` samples at `rate_in` to `rate_out`. `*out` is a new array of `*n_out` = round(n * rate_out /
 * rate_in) samples (caller frees). 0, or -1 on bad rates / allocation failure.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
int pn_resample(const float *in, size_t n, int rate_in, int rate_out, float **out, size_t *n_out);

#ifdef __cplusplus
}
#endif

#endif /* PN_AUDIO_RESAMPLE_H */
