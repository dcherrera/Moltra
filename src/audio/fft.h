/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fft.h
 * @brief  Complex and real FFT for the audio front and back ends: mixed radix 2/3/4/5 with a
 *         generic odd-prime butterfly, any n >= 1; plus a direct DFT used as the test reference.
 *
 * Data are interleaved complex floats (re, im). Twiddles are computed in double once per plan.
 * Forward is exp(-2*pi*i*j*k/n); inverse is exp(+...) and unscaled, except pn_fft_c2r which
 * scales by 1/n as torch.fft.irfft does. A plan is read-only after creation and may be shared
 * between threads; each call needs its own scratch (allocated inside, n complex values).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_AUDIO_FFT_H
#define PN_AUDIO_FFT_H

#include <stddef.h>

typedef struct pn_fft_plan pn_fft_plan;

/** Plan a complex FFT of size n (n >= 1). NULL on allocation failure or n < 1. */
pn_fft_plan *pn_fft_plan_new(int n);
void pn_fft_plan_free(pn_fft_plan *plan);
int pn_fft_plan_size(const pn_fft_plan *plan);

/** Complex transform, out-of-place (in and out must not overlap). inverse != 0: unscaled inverse.
 *  Returns 0, or -1 on allocation failure. */
int pn_fft_c2c(const pn_fft_plan *plan, const float *in, float *out, int inverse);

/** Real input x[n] -> out[n/2 + 1] complex (onesided). Returns 0 or -1. */
int pn_fft_r2c(const pn_fft_plan *plan, const float *x, float *out);

/** Onesided spectrum in[n/2 + 1] (Hermitian) -> real x[n], scaled by 1/n. The imaginary parts of
 *  the DC and (even n) Nyquist bins are ignored, as torch.fft.irfft does. Returns 0 or -1. */
int pn_fft_c2r(const pn_fft_plan *plan, const float *in, float *x);

/** Direct O(n^2) DFT in double precision, the reference the tests compare against. */
void pn_dft_direct(int n, const float *in, float *out, int inverse);

#endif /* PN_AUDIO_FFT_H */
