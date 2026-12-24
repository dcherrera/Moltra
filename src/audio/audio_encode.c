/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   audio_encode.c
 * @brief  Format dispatch for the audio encoders: names, MIME types, the whole-buffer call and
 *         the streaming encoder object over the WAV / FLAC / MP3 back ends.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "audio_encode.h"

#include <stdlib.h>
#include <string.h>

struct pn_audio_encoder {
    pn_audio_fmt fmt;
    pn_wav_writer *wav;
    pn_flac_encoder *flac;
    pn_mp3_encoder *mp3;
    pn_bytes pending;   /* header bytes written by _begin, handed out by the first push / end */
};

int pn_audio_fmt_parse(const char *name, pn_audio_fmt *out)
{
    static const struct { const char *name; pn_audio_fmt fmt; } known[] = {
        { "wav", PN_AUDIO_WAV }, { "pcm", PN_AUDIO_PCM }, { "flac", PN_AUDIO_FLAC },
        { "mp3", PN_AUDIO_MP3 },
    };

    if (!name || !out)
        return PN_AUDIO_ERR_ARG;
    for (size_t i = 0; i < sizeof(known) / sizeof(known[0]); i++) {
        if (strcmp(name, known[i].name) == 0) {
            *out = known[i].fmt;
            return 0;
        }
    }
    if (strcmp(name, "opus") == 0 || strcmp(name, "aac") == 0)
        return PN_AUDIO_ERR_UNSUPPORTED;
    return PN_AUDIO_ERR_ARG;
}

const char *pn_audio_fmt_name(pn_audio_fmt fmt)
{
    switch (fmt) {
    case PN_AUDIO_WAV: return "wav";
    case PN_AUDIO_PCM: return "pcm";
    case PN_AUDIO_FLAC: return "flac";
    case PN_AUDIO_MP3: return "mp3";
    }
    return "?";
}

const char *pn_audio_fmt_mime(pn_audio_fmt fmt)
{
    switch (fmt) {
    case PN_AUDIO_WAV: return "audio/wav";
    case PN_AUDIO_PCM: return "audio/pcm";
    case PN_AUDIO_FLAC: return "audio/flac";
    case PN_AUDIO_MP3: return "audio/mpeg";
    }
    return "application/octet-stream";
}

const char *pn_audio_strerror(int code)
{
    switch (code) {
    case 0: return "ok";
    case PN_AUDIO_ERR_ARG: return "bad audio format arguments (channels, rate, bits or bitrate)";
    case PN_AUDIO_ERR_NOMEM: return "out of memory while encoding audio";
    case PN_AUDIO_ERR_UNSUPPORTED: return "audio format not supported (use mp3, wav, flac or pcm)";
    }
    return "audio encoder error";
}

int pn_bytes_append(pn_bytes *b, const void *data, size_t len)
{
    uint8_t *grown;

    if (len == 0)
        return 0;
    grown = realloc(b->data, b->len + len);
    if (!grown)
        return PN_AUDIO_ERR_NOMEM;
    memcpy(grown + b->len, data, len);
    b->data = grown;
    b->len += len;
    return 0;
}

void pn_bytes_free(pn_bytes *b)
{
    if (!b)
        return;
    free(b->data);
    b->data = NULL;
    b->len = 0;
}

pn_audio_encoder *pn_audio_encoder_begin(pn_audio_fmt fmt, int channels, int rate,
                                         const pn_audio_enc_opts *opts, int *err)
{
    pn_audio_encoder *enc = calloc(1, sizeof(*enc));
    int bits = opts ? opts->bits : 0, code = PN_AUDIO_ERR_ARG;

    if (!enc) {
        if (err)
            *err = PN_AUDIO_ERR_NOMEM;
        return NULL;
    }
    enc->fmt = fmt;
    switch (fmt) {
    case PN_AUDIO_WAV:
    case PN_AUDIO_PCM:
        enc->wav = pn_wav_begin(channels, rate, bits, fmt == PN_AUDIO_PCM, &enc->pending, &code);
        break;
    case PN_AUDIO_FLAC:
        enc->flac = pn_flac_begin(channels, rate, bits, &enc->pending, &code);
        break;
    case PN_AUDIO_MP3:
        enc->mp3 = pn_mp3_begin(channels, rate, opts ? opts->bitrate_kbps : 0, &code);
        break;
    }
    if (!enc->wav && !enc->flac && !enc->mp3) {
        pn_bytes_free(&enc->pending);
        free(enc);
        if (err)
            *err = code;
        return NULL;
    }
    return enc;
}

static int hand_out_pending(pn_audio_encoder *enc, pn_bytes *out)
{
    int rc = pn_bytes_append(out, enc->pending.data, enc->pending.len);

    pn_bytes_free(&enc->pending);
    return rc;
}

int pn_audio_encoder_push(pn_audio_encoder *enc, const float *pcm, size_t frames, pn_bytes *out)
{
    int rc;

    if (!enc || !out || (frames && !pcm))
        return PN_AUDIO_ERR_ARG;
    rc = hand_out_pending(enc, out);
    if (rc != 0)
        return rc;
    if (enc->wav)
        return pn_wav_push(enc->wav, pcm, frames, out);
    if (enc->flac)
        return pn_flac_push(enc->flac, pcm, frames, out);
    return pn_mp3_push(enc->mp3, pcm, frames, out);
}

/* whole: the caller's buffer holds the entire stream from offset 0 (the whole-buffer call). */
static int encoder_finish(pn_audio_encoder *enc, pn_bytes *out, pn_bytes *whole)
{
    int rc = hand_out_pending(enc, out);
    int end_rc;

    if (enc->wav) {
        end_rc = pn_wav_end(enc->wav, out);
        if (whole && enc->fmt == PN_AUDIO_WAV)
            pn_wav_patch_sizes(whole);
    } else if (enc->flac) {
        end_rc = pn_flac_end(enc->flac, out, whole);
    } else {
        end_rc = pn_mp3_end(enc->mp3, out);
    }
    free(enc);
    return rc != 0 ? rc : end_rc;
}

int pn_audio_encoder_end(pn_audio_encoder *enc, pn_bytes *out)
{
    if (!enc || !out) {
        pn_audio_encoder_abort(enc);
        return PN_AUDIO_ERR_ARG;
    }
    return encoder_finish(enc, out, NULL);
}

void pn_audio_encoder_abort(pn_audio_encoder *enc)
{
    pn_bytes scratch = { 0 };

    if (!enc)
        return;
    pn_bytes_free(&enc->pending);
    if (enc->wav)
        pn_wav_end(enc->wav, &scratch);
    else if (enc->flac)
        pn_flac_end(enc->flac, &scratch, NULL);
    else if (enc->mp3)
        pn_mp3_end(enc->mp3, &scratch);
    pn_bytes_free(&scratch);
    free(enc);
}

int pn_audio_encode(const float *pcm, size_t frames, int channels, int rate, pn_audio_fmt fmt,
                    const pn_audio_enc_opts *opts, pn_bytes *out)
{
    pn_bytes whole = { 0 };
    pn_audio_encoder *enc;
    int rc;

    if (!out || (frames && !pcm))
        return PN_AUDIO_ERR_ARG;
    enc = pn_audio_encoder_begin(fmt, channels, rate, opts, &rc);
    if (!enc)
        return rc;
    rc = pn_audio_encoder_push(enc, pcm, frames, &whole);
    if (rc != 0) {
        pn_audio_encoder_abort(enc);
        pn_bytes_free(&whole);
        return rc;
    }
    rc = encoder_finish(enc, &whole, &whole);
    if (rc == 0)
        rc = pn_bytes_append(out, whole.data, whole.len);
    pn_bytes_free(&whole);
    return rc;
}
