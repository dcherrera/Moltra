/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_split.c
 * @brief  Long-audio split points for Qwen3-ASR (the reference split_audio_into_chunks): near every max_sec, at the
 *         quietest 100 ms window within 5 s of the cut (sum of |x|, first minimum), its quietest sample.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stddef.h>

#include "qwen3_asr.h"

size_t pn_asr_split_points(const float *x, size_t n, int sr, double max_sec, size_t *starts, size_t cap)
{
    size_t max_len = (size_t)(max_sec * sr), expand = (size_t)(5.0 * sr), win = (size_t)(0.1 * sr), k = 0;
    win = win < 4 ? 4 : win;
    if (cap == 0)
        return 0;
    starts[k++] = 0;
    for (size_t start = 0; n - start > max_len && k < cap;) {
        size_t cut = start + max_len, left = cut > start + expand ? cut - expand : start;
        size_t right = cut + expand < n ? cut + expand : n, boundary = cut;
        if (right - left > win) {   /* the first lowest |x| window, then its first lowest sample (np.argmin) */
            double sum = 0, best = 0;
            size_t best_at = 0;
            for (size_t i = 0; i < win; i++)
                sum += fabsf(x[left + i]);
            best = sum;
            for (size_t p = 1; p + win <= right - left; p++) {
                sum += fabsf(x[left + p + win - 1]) - fabsf(x[left + p - 1]);
                if (sum < best) {
                    best = sum;
                    best_at = p;
                }
            }
            size_t inner = 0;
            for (size_t i = 1; i < win; i++)
                if (fabsf(x[left + best_at + i]) < fabsf(x[left + best_at + inner]))
                    inner = i;
            boundary = left + best_at + inner;
        }
        boundary = boundary < start + 1 ? start + 1 : boundary > n ? n : boundary;
        starts[k++] = boundary;
        start = boundary;
    }
    return k;
}
