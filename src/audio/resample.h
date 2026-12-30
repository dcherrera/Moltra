/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   resample.h
 * @brief  Band-limited resampling of mono float PCM to any rate (Kaiser-windowed sinc, 32 zero crossings of the
 *         lower rate each side, cutoff 0.95 of its Nyquist, beta 8.6). The same rate in and out is a copy. A
 *         pn_resampler resamples a growing signal, computing only the outputs new samples change.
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

/** A resampler for a growing signal: each run resamples the whole input so far (the output pn_resample gives, bit
 * for bit) but computes only the outputs whose kernel window reached past the last run's input. */
typedef struct pn_resampler pn_resampler;

/** For `rate_in` to `rate_out`; NULL on bad rates or no memory. Thread-safe: yes. */
pn_resampler *pn_resampler_new(int rate_in, int rate_out);

/**
 * pn_resample(in, n) into the resampler's buffer (*out, *n_out samples, valid until the next run, reset or free).
 * `in` must hold the last run's input as its first samples (a signal that only grows); else reset first.
 * 0, or -1 (n shorter than the last run, allocation failure).
 *
 * Thread-safe: no (one caller per resampler). Reentrant: no. Signal-safe: no
 */
int pn_resampler_run(pn_resampler *r, const float *in, size_t n, const float **out, size_t *n_out);

/** Forget the input (the next run starts over). */
void pn_resampler_reset(pn_resampler *r);
void pn_resampler_free(pn_resampler *r);

#ifdef __cplusplus
}
#endif

#endif /* PN_AUDIO_RESAMPLE_H */
