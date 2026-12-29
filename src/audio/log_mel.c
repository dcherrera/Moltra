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

int pn_log_mel_raw(const float *pcm, size_t n, int sample_rate, int n_fft, int hop, int n_mels, size_t t0, float *raw)
{
    pn_stft_cfg cfg = { n_fft, hop, n_fft, 1, PN_STFT_PAD_REFLECT };
    size_t frames = pn_log_mel_frames(n, hop), nf = (size_t)n_fft / 2 + 1;
    if (frames == 0 || n <= (size_t)n_fft / 2 || t0 >= frames)
        return -1;
    /* From frame t0 >= 2: the STFT of pcm[(t0 - 2) * hop ..], whose frame 2 is frame t0 (its window starts past the
     * slice start, so no start padding reaches it; the end padding is the same). */
    size_t skip = t0 >= 2 ? 2 : t0, s = (t0 - skip) * (size_t)hop, ns = n - s, all = pn_stft_frames(&cfg, ns);
    size_t out_n = frames - t0;
    if (all < skip + out_n)
        return -1;
    float *win = malloc((size_t)n_fft * sizeof(float)), *re = malloc(nf * all * sizeof(float));
    float *im = malloc(nf * all * sizeof(float)), *fb = malloc((size_t)n_mels * nf * sizeof(float));
    int rc = -1;
    if (!win || !re || !im || !fb)
        goto out;
    pn_window_hann(win, n_fft, 1);
    if (pn_stft(&cfg, win, pcm + s, ns, re, im) != 0 ||
        pn_mel_filterbank(fb, n_mels, n_fft, sample_rate, 0.0, sample_rate / 2.0, PN_MEL_SLANEY, PN_MEL_NORM_SLANEY) != 0)
        goto out;
    for (size_t k = 0; k < nf * all; k++)   /* power spectrum, in place */
        re[k] = re[k] * re[k] + im[k] * im[k];
    for (int m = 0; m < n_mels; m++) {
        for (size_t t = 0; t < out_n; t++) {
            double acc = 0.0;
            for (size_t k = 0; k < nf; k++)
                acc += (double)fb[(size_t)m * nf + k] * (double)re[k * all + skip + t];
            raw[(size_t)m * out_n + t] = (float)log10(acc > 1e-10 ? acc : 1e-10);
        }
    }
    rc = 0;
out:
    free(win);
    free(re);
    free(im);
    free(fb);
    return rc;
}

float pn_log_mel_floor(float mx)
{
    return mx - 8.0f;
}

float pn_log_mel_scale(float raw, float floor)
{
    return ((raw > floor ? raw : floor) + 4.0f) / 4.0f;
}

int pn_log_mel(const float *pcm, size_t n, int sample_rate, int n_fft, int hop, int n_mels, float *mel)
{
    size_t frames = pn_log_mel_frames(n, hop);
    if (pn_log_mel_raw(pcm, n, sample_rate, n_fft, hop, n_mels, 0, mel) != 0)
        return -1;
    float mx = -1e30f;
    for (size_t i = 0; i < (size_t)n_mels * frames; i++)
        mx = mel[i] > mx ? mel[i] : mx;
    float floor = pn_log_mel_floor(mx);
    for (size_t i = 0; i < (size_t)n_mels * frames; i++)
        mel[i] = pn_log_mel_scale(mel[i], floor);
    return 0;
}
