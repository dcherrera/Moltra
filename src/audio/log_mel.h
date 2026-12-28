/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   log_mel.h
 * @brief  The Whisper log-mel front end (Hugging Face WhisperFeatureExtractor, no pad to 30 s): centred STFT with
 *         reflect padding and a periodic Hann window, power spectrum, Slaney mel filterbank 0 .. rate / 2 with Slaney
 *         normalisation, log10(max(mel, 1e-10)), the last frame dropped, max(x, clip max - 8), (x + 4) / 4.
 *         The clamp uses the whole clip's maximum.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_AUDIO_LOG_MEL_H
#define PN_AUDIO_LOG_MEL_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Frames for n samples: n / hop (the centred STFT's 1 + n / hop, minus the dropped last frame). */
size_t pn_log_mel_frames(size_t n, int hop);

/**
 * `mel` (caller allocates n_mels * pn_log_mel_frames(n, hop) floats) gets [n_mels][n_frames]. n must exceed n_fft / 2
 * (reflect padding) and give at least one frame. 0, or -1.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
int pn_log_mel(const float *pcm, size_t n, int sample_rate, int n_fft, int hop, int n_mels, float *mel);

#ifdef __cplusplus
}
#endif

#endif /* PN_AUDIO_LOG_MEL_H */
