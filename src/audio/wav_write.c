/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   wav_write.c
 * @brief  RIFF/WAVE writer (PCM 16/24-bit, IEEE float 32-bit) and raw s16le, streaming.
 *
 * The header is written first with RIFF and data sizes 0xFFFFFFFF (the streaming convention
 * players accept); pn_wav_patch_sizes fixes them when the whole file is in one buffer. Float
 * files carry a fact chunk-free WAVE_FORMAT_IEEE_FLOAT fmt chunk (18-byte form with cbSize 0).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "audio_encode.h"

#include <stdlib.h>
#include <string.h>

#define WAV_STREAM_SIZE 0xFFFFFFFFu
#define WAV_FORMAT_PCM 1
#define WAV_FORMAT_FLOAT 3

struct pn_wav_writer {
    int channels;
    int bits;      /* 16, 24 or 32 (float) */
    int raw_pcm;   /* no header, s16le */
};

static void put_u16(uint8_t *p, unsigned v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}

static void put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static int wav_header(const pn_wav_writer *w, int rate, pn_bytes *out)
{
    int is_float = w->bits == 32;
    unsigned block_align = (unsigned)(w->channels * (w->bits / 8));
    uint8_t h[46];
    size_t fmt_len = is_float ? 18 : 16;
    size_t len = 12 + 8 + fmt_len + 8;

    memcpy(h, "RIFF", 4);
    put_u32(h + 4, WAV_STREAM_SIZE);
    memcpy(h + 8, "WAVEfmt ", 8);
    put_u32(h + 16, (uint32_t)fmt_len);
    put_u16(h + 20, is_float ? WAV_FORMAT_FLOAT : WAV_FORMAT_PCM);
    put_u16(h + 22, (unsigned)w->channels);
    put_u32(h + 24, (uint32_t)rate);
    put_u32(h + 28, (uint32_t)rate * block_align);
    put_u16(h + 32, block_align);
    put_u16(h + 34, (unsigned)w->bits);
    if (is_float)
        put_u16(h + 36, 0);
    memcpy(h + 20 + fmt_len, "data", 4);
    put_u32(h + 24 + fmt_len, WAV_STREAM_SIZE);
    return pn_bytes_append(out, h, len);
}

pn_wav_writer *pn_wav_begin(int channels, int rate, int bits, int raw_pcm, pn_bytes *out, int *err)
{
    pn_wav_writer *w;
    int code = PN_AUDIO_ERR_ARG;

    if (raw_pcm)
        bits = 16;
    if (bits == 0)
        bits = 16;
    if (!out || channels < 1 || channels > 2 || rate < 1 || (bits != 16 && bits != 24 && bits != 32))
        goto fail;
    code = PN_AUDIO_ERR_NOMEM;
    w = calloc(1, sizeof(*w));
    if (!w)
        goto fail;
    w->channels = channels;
    w->bits = bits;
    w->raw_pcm = raw_pcm;
    if (!raw_pcm && wav_header(w, rate, out) != 0) {
        free(w);
        goto fail;
    }
    return w;
fail:
    if (err)
        *err = code;
    return NULL;
}

int pn_wav_push(pn_wav_writer *w, const float *pcm, size_t frames, pn_bytes *out)
{
    size_t count = frames * (size_t)w->channels, bytes = (size_t)(w->bits / 8);
    uint8_t *buf = malloc(count * bytes + 1);
    int rc;

    if (!buf)
        return PN_AUDIO_ERR_NOMEM;
    for (size_t i = 0; i < count; i++) {
        uint8_t *p = buf + i * bytes;

        if (w->bits == 32) {
            float x = pcm[i] > 1.0f ? 1.0f : (pcm[i] < -1.0f ? -1.0f : pcm[i]);
            uint32_t u;

            memcpy(&u, &x, 4);
            put_u32(p, u);
        } else {
            int32_t s = pn_audio_quantize(pcm[i], w->bits);

            p[0] = (uint8_t)s;
            p[1] = (uint8_t)(s >> 8);
            if (w->bits == 24)
                p[2] = (uint8_t)(s >> 16);
        }
    }
    rc = pn_bytes_append(out, buf, count * bytes);
    free(buf);
    return rc;
}

int pn_wav_end(pn_wav_writer *w, pn_bytes *out)
{
    (void)out;
    free(w);
    return 0;
}

void pn_wav_patch_sizes(pn_bytes *whole)
{
    uint8_t *d = whole->data;
    size_t pos = 12;

    if (!d || whole->len < 44 || memcmp(d, "RIFF", 4) != 0)
        return;
    put_u32(d + 4, (uint32_t)(whole->len - 8));
    while (pos + 8 <= whole->len) {
        uint32_t size = (uint32_t)d[pos + 4] | (uint32_t)d[pos + 5] << 8 |
                        (uint32_t)d[pos + 6] << 16 | (uint32_t)d[pos + 7] << 24;

        if (memcmp(d + pos, "data", 4) == 0) {
            put_u32(d + pos + 4, (uint32_t)(whole->len - pos - 8));
            return;
        }
        pos += 8 + size + (size & 1);
    }
}
