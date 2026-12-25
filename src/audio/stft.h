/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   stft.h
 * @brief  Short-time Fourier transform with torch.stft / torch.istft semantics (onesided,
 *         unnormalised): centre padding (reflect or zeros), a win_length window zero-padded to
 *         n_fft in the middle, and iSTFT overlap-add divided by the summed squared window.
 *
 * Spectra are frequency-major: re[f * n_frames + t], f < n_fft/2 + 1, matching torch's
 * [freq, frames] layout so model code can read one bin's track contiguously.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_AUDIO_STFT_H
#define PN_AUDIO_STFT_H

#include <stddef.h>

typedef enum {
    PN_STFT_PAD_REFLECT = 0, /* torch.stft default */
    PN_STFT_PAD_CONSTANT = 1 /* zeros */
} pn_stft_pad;

typedef struct {
    int n_fft;
    int hop;
    int win_length;  /* 0 = n_fft */
    int center;      /* pad n_fft/2 on both sides before framing */
    pn_stft_pad pad_mode;
} pn_stft_cfg;

/** Hann window, torch.hann_window: periodic != 0 divides by n (scipy fftbins=True), else n - 1. */
void pn_window_hann(float *w, int n, int periodic);

/** Number of frames torch.stft produces for n samples (0 if the input is too short). */
size_t pn_stft_frames(const pn_stft_cfg *cfg, size_t n);

/** Forward STFT. window: win_length values or NULL for all ones. re/im: (n_fft/2+1) * frames; the DC and
 *  Nyquist imag are exactly +0 (torch.stft).
 *  Returns 0, -1 on a bad config (reflect pad needs n > n_fft/2) or allocation failure. */
int pn_stft(const pn_stft_cfg *cfg, const float *window, const float *x, size_t n,
            float *re, float *im);

/** Magnitude and phase (atan2) of a forward STFT, as torch.abs / torch.angle. */
int pn_stft_mag_phase(const pn_stft_cfg *cfg, const float *window, const float *x, size_t n,
                      float *mag, float *phase);

/** Inverse STFT of n_frames frames into y[length]. length 0 = torch's default
 *  (n_fft + hop * (n_frames - 1), minus 2 * (n_fft/2) when centred); a longer length is
 *  zero-filled. Samples whose window envelope is <= 1e-11 are 0 (torch raises there).
 *  Returns the number of samples written, or -1. */
long pn_istft(const pn_stft_cfg *cfg, const float *window, const float *re, const float *im,
              size_t n_frames, size_t length, float *y);

/** Output length pn_istft uses when length == 0. */
size_t pn_istft_default_length(const pn_stft_cfg *cfg, size_t n_frames);

#endif /* PN_AUDIO_STFT_H */
