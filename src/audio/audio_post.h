/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   audio_post.h
 * @brief  Post-processing on interleaved f32 PCM: peak normalise to a dBFS target, raised-cosine
 *         fades, energy-based silence trim, silence insert and crossfade joins into a growable
 *         buffer (the narration joins and the music -1 dBFS normalise).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_AUDIO_POST_H
#define PN_AUDIO_POST_H

#include <stddef.h>

typedef struct {
    float *data;      /* interleaved */
    size_t frames, cap;
    int channels;
} pn_pcm_buf;

/** Frames in ms milliseconds at rate (rounded to nearest). */
size_t pn_audio_ms_frames(int rate, double ms);

/** Largest |sample| over n interleaved samples. */
float pn_audio_peak(const float *x, size_t n);

/** Scale so the peak sits at target_dbfs (e.g. -1.0). Silence (peak 0) is left alone.
 *  Returns the gain applied. */
double pn_audio_normalize_peak(float *x, size_t n, double target_dbfs);

/** Raised-cosine fade in over the first fade_in frames and out over the last fade_out. */
void pn_audio_fade(float *x, size_t frames, int channels, size_t fade_in, size_t fade_out);

/** Find the speech span: 10 ms windows whose RMS is above threshold_dbfs; the span is widened
 *  by keep_ms on each side. All-quiet input gives start == end == 0. */
void pn_audio_trim_span(const float *x, size_t frames, int channels, int rate,
                        double threshold_dbfs, double keep_ms, size_t *start, size_t *end);

int pn_pcm_append(pn_pcm_buf *b, const float *x, size_t frames);
int pn_pcm_append_silence(pn_pcm_buf *b, size_t frames);
/** Append x, overlapping its first `overlap` frames with the buffer's last ones under
 *  complementary raised-cosine gains (they sum to 1). overlap is capped by both lengths. */
int pn_pcm_append_crossfade(pn_pcm_buf *b, const float *x, size_t frames, size_t overlap);
void pn_pcm_free(pn_pcm_buf *b);

#endif /* PN_AUDIO_POST_H */
