/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   wav.c
 * @brief  RIFF / WAVE -> mono float PCM (see wav.h).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "wav.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FMT_PCM 1
#define FMT_FLOAT 3
#define FMT_EXTENSIBLE 0xfffe

typedef struct {
    int format, channels, bits;
    uint32_t rate;
} wav_fmt;

static uint32_t u32le(const unsigned char *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static int u16le(const unsigned char *p)
{
    return p[0] | p[1] << 8;
}

static int parse_fmt(const unsigned char *b, uint32_t size, wav_fmt *f)
{
    if (size < 16)
        return PN_WAV_ENOTWAV;
    f->format = u16le(b);
    f->channels = u16le(b + 2);
    f->rate = u32le(b + 4);
    f->bits = u16le(b + 14);
    if (f->format == FMT_EXTENSIBLE) {
        if (size < 40)
            return PN_WAV_EFORMAT;
        f->format = u16le(b + 24);   /* the sub-format GUID starts with the format code */
    }
    int ok_int = f->format == FMT_PCM && (f->bits == 8 || f->bits == 16 || f->bits == 24 || f->bits == 32);
    int ok_float = f->format == FMT_FLOAT && (f->bits == 32 || f->bits == 64);
    if (!(ok_int || ok_float) || f->channels < 1 || f->rate == 0)
        return PN_WAV_EFORMAT;
    return PN_WAV_OK;
}

static double sample_at(const unsigned char *p, const wav_fmt *f)
{
    switch (f->format == FMT_FLOAT ? -f->bits : f->bits) {
    case 8: return ((double)p[0] - 128.0) / 128.0;
    case 16: return (double)(int16_t)u16le(p) / 32768.0;
    case 24: {
        int32_t v = (int32_t)((uint32_t)p[0] << 8 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 24) >> 8;
        return (double)v / 8388608.0;
    }
    case 32: return (double)(int32_t)u32le(p) / 2147483648.0;
    case -32: {
        float x;
        memcpy(&x, p, 4);
        return x;
    }
    default: {
        double x;
        memcpy(&x, p, 8);
        return x;
    }
    }
}

static int decode_data(const unsigned char *d, uint32_t size, const wav_fmt *f, float **pcm, size_t *n_out)
{
    size_t frame = (size_t)f->channels * (size_t)(f->bits / 8), n = size / frame;
    float *out = malloc((n ? n : 1) * sizeof(float));
    if (!out)
        return PN_WAV_ENOMEM;
    for (size_t i = 0; i < n; i++) {
        double sum = 0.0;
        for (int c = 0; c < f->channels; c++)
            sum += sample_at(d + i * frame + (size_t)c * (size_t)(f->bits / 8), f);
        out[i] = (float)(f->channels == 1 ? sum : sum / f->channels);
    }
    *pcm = out;
    *n_out = n;
    return PN_WAV_OK;
}

int pn_wav_decode(const void *bytes, size_t n, float **pcm, size_t *n_out, int *sample_rate)
{
    const unsigned char *b = bytes;
    wav_fmt f;
    int have_fmt = 0;
    *pcm = NULL;
    *n_out = 0;
    if (!b || n < 12 || memcmp(b, "RIFF", 4) != 0 || memcmp(b + 8, "WAVE", 4) != 0)
        return PN_WAV_ENOTWAV;
    for (size_t p = 12; p + 8 <= n;) {
        uint32_t size = u32le(b + p + 4);
        int is_data = memcmp(b + p, "data", 4) == 0;
        if (size > n - p - 8 && is_data)
            size = (uint32_t)(n - p - 8);   /* streamed files leave the data size open: take what is there */
        if (size > n - p - 8)
            return PN_WAV_ETRUNCATED;
        if (memcmp(b + p, "fmt ", 4) == 0) {
            int rc = parse_fmt(b + p + 8, size, &f);
            if (rc != PN_WAV_OK)
                return rc;
            have_fmt = 1;
        } else if (is_data) {
            if (!have_fmt)
                return PN_WAV_ENOTWAV;
            *sample_rate = (int)f.rate;
            return decode_data(b + p + 8, size, &f, pcm, n_out);
        }
        p += 8 + (size_t)size + (size & 1u);
    }
    return PN_WAV_ENOTWAV;
}

const char *pn_wav_strerror(int code)
{
    switch (code) {
    case PN_WAV_OK: return "ok";
    case PN_WAV_ENOTWAV: return "not a WAV file (RIFF/WAVE with fmt and data chunks)";
    case PN_WAV_EFORMAT: return "unsupported WAV sample format";
    case PN_WAV_ETRUNCATED: return "WAV chunk runs past the end of the file";
    case PN_WAV_ENOMEM: return "out of memory";
    default: return "unknown WAV error";
    }
}
