/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_audio_wav.c
 * @brief  WAV decoding on generated files: PCM 8/16/24/32, float 32/64, stereo downmix, WAVE_FORMAT_EXTENSIBLE,
 *         an extra chunk with odd size before the data, an open-ended data size, and the refusals.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/audio/wav.h"

static int failures;

#define CHECK(cond)                                                                                              \
    do {                                                                                                         \
        if (!(cond)) {                                                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                      \
            failures++;                                                                                          \
        }                                                                                                        \
    } while (0)

typedef struct {
    unsigned char b[4096];
    size_t n;
} buf;

static void put(buf *w, const void *p, size_t n)
{
    memcpy(w->b + w->n, p, n);
    w->n += n;
}

static void put32(buf *w, uint32_t v)
{
    unsigned char c[4] = { (unsigned char)v, (unsigned char)(v >> 8), (unsigned char)(v >> 16), (unsigned char)(v >> 24) };
    put(w, c, 4);
}

static void put16(buf *w, int v)
{
    unsigned char c[2] = { (unsigned char)v, (unsigned char)(v >> 8) };
    put(w, c, 2);
}

/* RIFF header + fmt (+ optional extensible tail) + optional LIST chunk + data. */
static void wav(buf *w, int format, int channels, int bits, int rate, const void *data, size_t bytes, int extensible,
                int list_chunk, uint32_t data_size_override)
{
    w->n = 0;
    put(w, "RIFF", 4);
    put32(w, 0);
    put(w, "WAVE", 4);
    put(w, "fmt ", 4);
    put32(w, extensible ? 40 : 16);
    put16(w, extensible ? 0xfffe : format);
    put16(w, channels);
    put32(w, (uint32_t)rate);
    put32(w, (uint32_t)(rate * channels * bits / 8));
    put16(w, channels * bits / 8);
    put16(w, bits);
    if (extensible) {
        unsigned char tail[24] = { 22, 0 };
        tail[8] = (unsigned char)format;   /* sub-format GUID: format code first */
        put(w, tail, 24);
    }
    if (list_chunk) {
        put(w, "LIST", 4);
        put32(w, 3);
        put(w, "abc\0", 4);   /* odd size, one pad byte */
    }
    put(w, "data", 4);
    put32(w, data_size_override ? data_size_override : (uint32_t)bytes);
    put(w, data, bytes);
}

static void expect(const buf *w, size_t want_n, int want_rate, const float *want, float tol)
{
    float *pcm = NULL;
    size_t n = 0;
    int rate = 0, rc = pn_wav_decode(w->b, w->n, &pcm, &n, &rate);
    CHECK(rc == PN_WAV_OK && n == want_n && rate == want_rate);
    for (size_t i = 0; rc == PN_WAV_OK && i < n && i < want_n; i++)
        if (fabsf(pcm[i] - want[i]) > tol) {
            fprintf(stderr, "FAIL sample %zu: %g want %g\n", i, pcm[i], want[i]);
            failures++;
        }
    free(pcm);
}

int main(void)
{
    buf w;
    int16_t s16[4] = { 0, 16384, -32768, 32767 };
    float w16[4] = { 0.0f, 0.5f, -1.0f, 32767.0f / 32768.0f };
    wav(&w, 1, 1, 16, 16000, s16, sizeof(s16), 0, 0, 0);
    expect(&w, 4, 16000, w16, 0.0f);
    wav(&w, 1, 1, 16, 16000, s16, sizeof(s16), 1, 1, 0);
    expect(&w, 4, 16000, w16, 0.0f);
    int16_t st[4] = { 16384, 0, -16384, -16384 };   /* L, R frames: means 0.25, -0.5 */
    float wst[2] = { 0.25f, -0.5f };
    wav(&w, 1, 2, 16, 44100, st, sizeof(st), 0, 0, 0);
    expect(&w, 2, 44100, wst, 0.0f);
    unsigned char s24[6] = { 0x00, 0x00, 0x40, 0x00, 0x00, 0xc0 };   /* +0.5, -0.5 */
    float w24[2] = { 0.5f, -0.5f };
    wav(&w, 1, 1, 24, 8000, s24, sizeof(s24), 0, 0, 0);
    expect(&w, 2, 8000, w24, 0.0f);
    int32_t s32[2] = { 1 << 30, -(1 << 30) };
    wav(&w, 1, 1, 32, 8000, s32, sizeof(s32), 0, 0, 0);
    expect(&w, 2, 8000, w24, 0.0f);
    unsigned char s8[3] = { 128, 192, 0 };
    float w8[3] = { 0.0f, 0.5f, -1.0f };
    wav(&w, 1, 1, 8, 8000, s8, sizeof(s8), 0, 0, 0);
    expect(&w, 3, 8000, w8, 0.0f);
    float f32[3] = { 0.125f, -0.75f, 1.5f };
    wav(&w, 3, 1, 32, 16000, f32, sizeof(f32), 0, 0, 0);
    expect(&w, 3, 16000, f32, 0.0f);
    double f64[2] = { 0.25, -0.125 };
    float w64[2] = { 0.25f, -0.125f };
    wav(&w, 3, 1, 64, 16000, f64, sizeof(f64), 1, 0, 0);
    expect(&w, 2, 16000, w64, 0.0f);
    wav(&w, 1, 1, 16, 16000, s16, sizeof(s16), 0, 0, 0xffffffffu);   /* open-ended data size */
    expect(&w, 4, 16000, w16, 0.0f);
    float *pcm = NULL;
    size_t n = 0;
    int rate = 0;
    CHECK(pn_wav_decode("RIFF....WAVX", 12, &pcm, &n, &rate) == PN_WAV_ENOTWAV);
    wav(&w, 2, 1, 16, 16000, s16, sizeof(s16), 0, 0, 0);   /* ADPCM: refused */
    CHECK(pn_wav_decode(w.b, w.n, &pcm, &n, &rate) == PN_WAV_EFORMAT);
    wav(&w, 1, 1, 16, 16000, s16, sizeof(s16), 0, 0, 0);
    CHECK(pn_wav_decode(w.b, 30, &pcm, &n, &rate) == PN_WAV_ETRUNCATED);   /* fmt chunk cut short */
    CHECK(pn_wav_decode(w.b, 36, &pcm, &n, &rate) == PN_WAV_ENOTWAV);      /* no data chunk */
    if (failures) {
        fprintf(stderr, "test_audio_wav: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_audio_wav: ok\n");
    return 0;
}
