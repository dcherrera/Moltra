/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   wav.h
 * @brief  RIFF / WAVE decoding to mono float PCM: PCM 8/16/24/32-bit integer and 32/64-bit IEEE float, any channel
 *         count (WAVE_FORMAT_EXTENSIBLE included), downmixed to mono by the channel mean. Integers scale by
 *         1 / 2^(bits-1) (16-bit: 1/32768); 8-bit is unsigned with a 128 offset. Chunks other than fmt / data are
 *         skipped. Bounded: never reads past the buffer.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_AUDIO_WAV_H
#define PN_AUDIO_WAV_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    PN_WAV_OK = 0,
    PN_WAV_ENOTWAV = -1,     /* not RIFF/WAVE, or no fmt / data chunk */
    PN_WAV_EFORMAT = -2,     /* a sample format this decoder does not take */
    PN_WAV_ETRUNCATED = -3,  /* a chunk runs past the end of the buffer */
    PN_WAV_ENOMEM = -4,
};

/**
 * Decode `n` bytes of a WAV file. On PN_WAV_OK `*pcm` is a new mono float array of `*n_out` samples (caller
 * frees; may be 0 samples, then *pcm is still a valid allocation) at `*sample_rate` Hz.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
int pn_wav_decode(const void *bytes, size_t n, float **pcm, size_t *n_out, int *sample_rate);

/** A short reason for a PN_WAV_* code. */
const char *pn_wav_strerror(int code);

#ifdef __cplusplus
}
#endif

#endif /* PN_AUDIO_WAV_H */
