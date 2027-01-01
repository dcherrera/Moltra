/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   audio_encode.h
 * @brief  Encoded audio out for speech and music: WAV (PCM16/24, f32), raw PCM s16le, FLAC
 *         (16/24-bit) and MP3 (MPEG-1 Layer III CBR), whole-buffer or streaming.
 *
 * Input is interleaved f32 in [-1, 1] (clipped), 1 or 2 channels, any rate the format allows.
 * A streaming encoder takes chunks (_begin / _push / _end) and appends the bytes that are ready
 * to an output buffer the caller drains; WAV streams with size fields 0xFFFFFFFF, FLAC with
 * total samples and MD5 left 0 (unknown), which the whole-buffer call fills in. All encoders
 * are our own code; nothing is vendored.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_AUDIO_ENCODE_H
#define PN_AUDIO_ENCODE_H

#include <stddef.h>
#include <stdint.h>

#ifndef PN_BYTES_DEFINED
#define PN_BYTES_DEFINED
typedef struct {
    uint8_t *data;
    size_t len;
} pn_bytes;
#endif

typedef enum {
    PN_AUDIO_WAV = 0,
    PN_AUDIO_PCM = 1,  /* raw s16le, OpenAI's "pcm" */
    PN_AUDIO_FLAC = 2,
    PN_AUDIO_MP3 = 3
} pn_audio_fmt;

typedef struct {
    int bits;          /* WAV: 16 (default), 24, 32 (= f32); FLAC: 16 (default) or 24 */
    int bitrate_kbps;  /* MP3: 32..320 (default 128 mono, 192 stereo) */
} pn_audio_enc_opts;

/** Error codes (negative returns). */
enum {
    PN_AUDIO_ERR_ARG = -1,         /* bad pointer, channels, rate or option */
    PN_AUDIO_ERR_NOMEM = -2,
    PN_AUDIO_ERR_UNSUPPORTED = -3  /* known format we do not encode (opus, aac) */
};

/** Parse a format name ("wav", "pcm", "flac", "mp3"). Returns 0, PN_AUDIO_ERR_UNSUPPORTED for
 *  "opus" / "aac", PN_AUDIO_ERR_ARG for anything else. */
int pn_audio_fmt_parse(const char *name, pn_audio_fmt *out);
const char *pn_audio_fmt_name(pn_audio_fmt fmt);
const char *pn_audio_fmt_mime(pn_audio_fmt fmt);

/** Plain-words reason for an error code. */
const char *pn_audio_strerror(int code);

/** Append to a growable byte buffer; 0 or PN_AUDIO_ERR_NOMEM. */
int pn_bytes_append(pn_bytes *b, const void *data, size_t len);
void pn_bytes_free(pn_bytes *b);

/** Whole buffer: encode frames * channels samples into *out (appended). Returns 0 or < 0. */
int pn_audio_encode(const float *pcm, size_t frames, int channels, int rate, pn_audio_fmt fmt,
                    const pn_audio_enc_opts *opts, pn_bytes *out);

/** FLAC: a stereo frame searches its two channels on two threads (the default, n 2) or one (n 1; the same bytes). */
void pn_flac_set_threads(int n);
/** FLAC: 1 scores every predictor exactly at every partition order (the reference, slower); 0 (the default)
 *  ranks them by a one-pass estimate and plans the winner exactly. Lossless either way. */
void pn_flac_set_search(int exhaustive);

typedef struct pn_audio_encoder pn_audio_encoder;

/** Streaming encoder. err (may be NULL) receives the error code when NULL is returned. */
pn_audio_encoder *pn_audio_encoder_begin(pn_audio_fmt fmt, int channels, int rate,
                                         const pn_audio_enc_opts *opts, int *err);
/** Encode frames and append whatever is complete to *out. Returns 0 or < 0. */
int pn_audio_encoder_push(pn_audio_encoder *enc, const float *pcm, size_t frames, pn_bytes *out);
/** Flush the tail and append it; the encoder is freed (also on error). Returns 0 or < 0. */
int pn_audio_encoder_end(pn_audio_encoder *enc, pn_bytes *out);
/** Free without flushing (a cancelled stream). */
void pn_audio_encoder_abort(pn_audio_encoder *enc);

/* Format back ends (audio_encode.c dispatches to these; each is streaming). */
typedef struct pn_wav_writer pn_wav_writer;
pn_wav_writer *pn_wav_begin(int channels, int rate, int bits, int raw_pcm, pn_bytes *out, int *err);
int pn_wav_push(pn_wav_writer *w, const float *pcm, size_t frames, pn_bytes *out);
int pn_wav_end(pn_wav_writer *w, pn_bytes *out);
/** Rewrite the RIFF / data sizes of a complete WAV buffer that started at offset 0. */
void pn_wav_patch_sizes(pn_bytes *whole);

typedef struct pn_flac_encoder pn_flac_encoder;
pn_flac_encoder *pn_flac_begin(int channels, int rate, int bits, pn_bytes *out, int *err);
int pn_flac_push(pn_flac_encoder *f, const float *pcm, size_t frames, pn_bytes *out);
/** Flush the tail. whole != NULL: the FLAC stream starts at whole->data, and STREAMINFO gets the
 *  total sample count, frame size range and MD5. */
int pn_flac_end(pn_flac_encoder *f, pn_bytes *out, pn_bytes *whole);

typedef struct pn_mp3_encoder pn_mp3_encoder;
pn_mp3_encoder *pn_mp3_begin(int channels, int rate, int bitrate_kbps, int *err);
int pn_mp3_push(pn_mp3_encoder *m, const float *pcm, size_t frames, pn_bytes *out);
int pn_mp3_end(pn_mp3_encoder *m, pn_bytes *out);

/** f32 -> integer sample of the given width, clipped, rounded to nearest (shared by WAV/FLAC). */
static inline int32_t pn_audio_quantize(float x, int bits)
{
    double max = (double)((1 << (bits - 1)) - 1);
    double v = (double)x * max;

    if (v > max)
        v = max;
    if (v < -max - 1.0)
        v = -max - 1.0;
    return (int32_t)(v < 0 ? v - 0.5 : v + 0.5);
}

#endif /* PN_AUDIO_ENCODE_H */
