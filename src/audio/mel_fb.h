/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   mel_fb.h
 * @brief  Mel filterbanks: Slaney (librosa default) and HTK (torchaudio default) scales with
 *         optional Slaney area normalisation, and Kaldi fbank features
 *         (torchaudio.compliance.kaldi.fbank defaults: povey window, pre-emphasis 0.97, DC
 *         removal, power spectrum, log with float epsilon, snip_edges).
 *
 * Filterbank layout: fb[m * n_freqs + k], m < n_mels, k < n_freqs = n_fft/2 + 1 (librosa's
 * [n_mels, 1 + n_fft/2]; torchaudio stores the transpose).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_AUDIO_MEL_FB_H
#define PN_AUDIO_MEL_FB_H

#include <stddef.h>

typedef enum {
    PN_MEL_SLANEY = 0, /* linear below 1 kHz, log above (librosa htk=False) */
    PN_MEL_HTK = 1     /* 2595 * log10(1 + f / 700) */
} pn_mel_scale;

typedef enum {
    PN_MEL_NORM_NONE = 0,
    PN_MEL_NORM_SLANEY = 1 /* each filter scaled by 2 / (f_hi - f_lo): constant energy per band */
} pn_mel_norm;

double pn_hz_to_mel(double hz, pn_mel_scale scale);
double pn_mel_to_hz(double mel, pn_mel_scale scale);

/** Triangular filterbank over n_freqs = n_fft/2 + 1 bins from 0 to sample_rate/2.
 *  f_max <= 0 means sample_rate / 2. Returns 0 or -1 on bad arguments. */
int pn_mel_filterbank(float *fb, int n_mels, int n_fft, double sample_rate, double f_min,
                      double f_max, pn_mel_scale scale, pn_mel_norm norm);

typedef struct {
    double sample_rate;      /* 16000 */
    double frame_length_ms;  /* 25 */
    double frame_shift_ms;   /* 10 */
    int n_mels;              /* torchaudio default 23; CAMPPlus uses 80 */
    double low_freq;         /* 20 */
    double high_freq;        /* <= 0: Nyquist + high_freq (Kaldi rule); default 0 */
    double preemph;          /* 0.97 */
    int remove_dc_offset;    /* 1 */
} pn_kaldi_fbank_cfg;

/** The torchaudio.compliance.kaldi.fbank defaults with n_mels set. */
pn_kaldi_fbank_cfg pn_kaldi_fbank_defaults(int n_mels);

/** Frames Kaldi produces with snip_edges (0 when n is shorter than one frame). */
size_t pn_kaldi_fbank_frames(const pn_kaldi_fbank_cfg *cfg, size_t n);

/** Log mel energies out[t * n_mels + m] (frame-major, as torchaudio returns). Input is in the
 *  int16 scale torchaudio callers usually pass or [-1, 1]: the transform is applied as given.
 *  Returns the frame count, or -1. */
long pn_kaldi_fbank(const pn_kaldi_fbank_cfg *cfg, const float *x, size_t n, float *out);

#endif /* PN_AUDIO_MEL_FB_H */
