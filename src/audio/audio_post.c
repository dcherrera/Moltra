/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   audio_post.c
 * @brief  Implementation of the PCM post-processing helpers.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "audio_post.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

size_t pn_audio_ms_frames(int rate, double ms)
{
    double f = (double)rate * ms / 1000.0;

    return f <= 0.0 ? 0 : (size_t)(f + 0.5);
}

float pn_audio_peak(const float *x, size_t n)
{
    float peak = 0.0f;

    for (size_t i = 0; i < n; i++)
        if (fabsf(x[i]) > peak)
            peak = fabsf(x[i]);
    return peak;
}

double pn_audio_normalize_peak(float *x, size_t n, double target_dbfs)
{
    float peak = pn_audio_peak(x, n);
    double gain;

    if (peak <= 0.0f)
        return 1.0;
    gain = pow(10.0, target_dbfs / 20.0) / peak;
    for (size_t i = 0; i < n; i++)
        x[i] = (float)(x[i] * gain);
    return gain;
}

/* Raised-cosine rise: 0 at i = 0, 1 at i = len (exclusive end of the ramp). */
static float rise(size_t i, size_t len)
{
    return (float)(0.5 - 0.5 * cos(M_PI * (double)i / (double)len));
}

void pn_audio_fade(float *x, size_t frames, int channels, size_t fade_in, size_t fade_out)
{
    if (fade_in > frames)
        fade_in = frames;
    if (fade_out > frames)
        fade_out = frames;
    for (size_t i = 0; i < fade_in; i++)
        for (int c = 0; c < channels; c++)
            x[i * (size_t)channels + (size_t)c] *= rise(i, fade_in);
    for (size_t i = 0; i < fade_out; i++) {
        size_t f = frames - 1 - i;
        for (int c = 0; c < channels; c++)
            x[f * (size_t)channels + (size_t)c] *= rise(i, fade_out);
    }
}

void pn_audio_trim_span(const float *x, size_t frames, int channels, int rate,
                        double threshold_dbfs, double keep_ms, size_t *start, size_t *end)
{
    size_t win = pn_audio_ms_frames(rate, 10.0), keep = pn_audio_ms_frames(rate, keep_ms);
    double threshold = pow(10.0, threshold_dbfs / 20.0);
    size_t first = (size_t)-1, last = 0;

    if (win == 0)
        win = 1;
    for (size_t w = 0; w * win < frames; w++) {
        size_t lo = w * win, hi = lo + win < frames ? lo + win : frames;
        double sum = 0.0;

        for (size_t i = lo * (size_t)channels; i < hi * (size_t)channels; i++)
            sum += (double)x[i] * x[i];
        if (sqrt(sum / (double)((hi - lo) * (size_t)channels)) > threshold) {
            if (first == (size_t)-1)
                first = lo;
            last = hi;
        }
    }
    if (first == (size_t)-1) {
        *start = *end = 0;
        return;
    }
    *start = first > keep ? first - keep : 0;
    *end = last + keep < frames ? last + keep : frames;
}

static int pcm_reserve(pn_pcm_buf *b, size_t frames)
{
    size_t need = b->frames + frames;
    float *grown;

    if (b->channels < 1)
        return -1;
    if (need <= b->cap)
        return 0;
    if (need < 2 * b->cap)
        need = 2 * b->cap;
    grown = realloc(b->data, sizeof(float) * need * (size_t)b->channels);
    if (!grown)
        return -1;
    b->data = grown;
    b->cap = need;
    return 0;
}

int pn_pcm_append(pn_pcm_buf *b, const float *x, size_t frames)
{
    if (pcm_reserve(b, frames) != 0)
        return -1;
    memcpy(b->data + b->frames * (size_t)b->channels, x, sizeof(float) * frames * (size_t)b->channels);
    b->frames += frames;
    return 0;
}

int pn_pcm_append_silence(pn_pcm_buf *b, size_t frames)
{
    if (pcm_reserve(b, frames) != 0)
        return -1;
    memset(b->data + b->frames * (size_t)b->channels, 0, sizeof(float) * frames * (size_t)b->channels);
    b->frames += frames;
    return 0;
}

int pn_pcm_append_crossfade(pn_pcm_buf *b, const float *x, size_t frames, size_t overlap)
{
    size_t ch = (size_t)b->channels, base;

    if (overlap > b->frames)
        overlap = b->frames;
    if (overlap > frames)
        overlap = frames;
    base = b->frames - overlap;
    for (size_t i = 0; i < overlap; i++) {
        float in = rise(i + 1, overlap + 1), out = 1.0f - in;
        for (size_t c = 0; c < ch; c++)
            b->data[(base + i) * ch + c] = b->data[(base + i) * ch + c] * out + x[i * ch + c] * in;
    }
    return pn_pcm_append(b, x + overlap * ch, frames - overlap);
}

void pn_pcm_free(pn_pcm_buf *b)
{
    if (!b)
        return;
    free(b->data);
    b->data = NULL;
    b->frames = b->cap = 0;
}
