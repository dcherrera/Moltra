/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   log_mel.c
 * @brief  Whisper log-mel (see log_mel.h) on the shared STFT and mel filterbank. Mel sums in double.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "log_mel.h"

#include <math.h>
#include <stdlib.h>

#include "mel_fb.h"
#include "stft.h"

size_t pn_log_mel_frames(size_t n, int hop)
{
    return hop > 0 ? n / (size_t)hop : 0;
}

int pn_log_mel(const float *pcm, size_t n, int sample_rate, int n_fft, int hop, int n_mels, float *mel)
{
    pn_stft_cfg cfg = { n_fft, hop, n_fft, 1, PN_STFT_PAD_REFLECT };
    size_t frames = pn_log_mel_frames(n, hop), all = pn_stft_frames(&cfg, n), nf = (size_t)n_fft / 2 + 1;
    if (frames == 0 || n <= (size_t)n_fft / 2 || all < frames)
        return -1;
    float *win = malloc((size_t)n_fft * sizeof(float)), *re = malloc(nf * all * sizeof(float));
    float *im = malloc(nf * all * sizeof(float)), *fb = malloc((size_t)n_mels * nf * sizeof(float));
    int rc = -1;
    if (!win || !re || !im || !fb)
        goto out;
    pn_window_hann(win, n_fft, 1);
    if (pn_stft(&cfg, win, pcm, n, re, im) != 0 ||
        pn_mel_filterbank(fb, n_mels, n_fft, sample_rate, 0.0, sample_rate / 2.0, PN_MEL_SLANEY, PN_MEL_NORM_SLANEY) != 0)
        goto out;
    for (size_t k = 0; k < nf * all; k++)   /* power spectrum, in place */
        re[k] = re[k] * re[k] + im[k] * im[k];
    float mx = -1e30f;
    for (int m = 0; m < n_mels; m++) {
        for (size_t t = 0; t < frames; t++) {
            double acc = 0.0;
            for (size_t k = 0; k < nf; k++)
                acc += (double)fb[(size_t)m * nf + k] * (double)re[k * all + t];
            float v = (float)log10(acc > 1e-10 ? acc : 1e-10);
            mel[(size_t)m * frames + t] = v;
            mx = v > mx ? v : mx;
        }
    }
    for (size_t i = 0; i < (size_t)n_mels * frames; i++)
        mel[i] = ((mel[i] > mx - 8.0f ? mel[i] : mx - 8.0f) + 4.0f) / 4.0f;
    rc = 0;
out:
    free(win);
    free(re);
    free(im);
    free(fb);
    return rc;
}
