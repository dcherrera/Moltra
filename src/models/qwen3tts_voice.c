/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_voice.c
 * @brief  Qwen3-TTS speaker encoder: log-mel front end (host) and ECAPA-TDNN (op table + host pooling), as
 *         qwen3tts_voice.h describes.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "qwen3tts_voice.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../audio/mel_fb.h"
#include "../audio/stft.h"

#define MEL_N_FFT 1024
#define MEL_HOP 256
#define MEL_BINS 128
#define MEL_PAD ((MEL_N_FFT - MEL_HOP) / 2)

size_t pn_q3tts_spk_mel_frames(size_t n)
{
    size_t padded = n + 2 * MEL_PAD;
    return n > MEL_PAD && padded >= MEL_N_FFT ? 1 + (padded - MEL_N_FFT) / MEL_HOP : 0;
}

int pn_q3tts_spk_mel(const float *wav, size_t n, float *mel)
{
    const size_t frames = pn_q3tts_spk_mel_frames(n), np = n + 2 * MEL_PAD, nf = MEL_N_FFT / 2 + 1;
    pn_stft_cfg cfg = { .n_fft = MEL_N_FFT, .hop = MEL_HOP, .center = 0 };
    float *x = frames ? malloc(sizeof(float) * np) : NULL, *win = malloc(sizeof(float) * MEL_N_FFT);
    float *re = malloc(sizeof(float) * nf * (frames ? frames : 1)), *im = malloc(sizeof(float) * nf * (frames ? frames : 1));
    float *fb = malloc(sizeof(float) * MEL_BINS * nf);
    int rc = -1;

    if (!x || !win || !re || !im || !fb ||
        pn_mel_filterbank(fb, MEL_BINS, MEL_N_FFT, 24000.0, 0.0, 12000.0, PN_MEL_SLANEY, PN_MEL_NORM_SLANEY) != 0)
        goto out;
    for (size_t i = 0; i < MEL_PAD; i++) {   /* reflect, as F.pad(mode="reflect") */
        x[i] = wav[MEL_PAD - i];
        x[MEL_PAD + n + i] = wav[n - 2 - i];
    }
    memcpy(x + MEL_PAD, wav, sizeof(float) * n);
    pn_window_hann(win, MEL_N_FFT, 1);
    if (pn_stft(&cfg, win, x, np, re, im) != 0)
        goto out;
    for (size_t i = 0; i < nf * frames; i++)
        re[i] = sqrtf(re[i] * re[i] + im[i] * im[i] + 1e-9f);
    for (int m = 0; m < MEL_BINS; m++)
        for (size_t t = 0; t < frames; t++) {
            double s = 0.0;
            for (size_t f = 0; f < nf; f++)
                s += (double)fb[(size_t)m * nf + f] * re[f * frames + t];
            mel[(size_t)m * frames + t] = logf(fmaxf((float)s, 1e-5f));
        }
    rc = 0;
out:
    free(x);
    free(win);
    free(re);
    free(im);
    free(fb);
    return rc;
}

/* TDNN: "same" reflect padding, conv, ReLU. x [c_in][t] -> y [c_out][t]; pad is scratch [c_in][t + k - 1]. */
static void tdnn(const pn_voc_ops *ops, const pn_vbuf *x, int c_in, int t, const q3v_conv *cv, int c_out, int k,
                 int dil, pn_vbuf *pad, pn_vbuf *y)
{
    const int p = dil * (k - 1) / 2;
    const pn_vbuf *src = x;
    if (p > 0) {
        ops->pad_reflect(c_in, t, p, p, x, pad);
        src = pad;
    }
    pn_voc_conv1d cp = { .batch = 1, .c_in = c_in, .t_in = t + 2 * p, .c_out = c_out, .kernel = k, .dilation = dil,
                         .t_out = t };
    ops->conv1d(&cp, src, &cv->w, &cv->b, y);
    ops->act(PN_VOC_ACT_RELU, 0.0f, (size_t)c_out * t, y, y);
}

static pn_vbuf view(const pn_vbuf *b, size_t off, size_t n)
{
    return (pn_vbuf){ b->ptr + off, n };
}

/* One SE-Res2Net block: x [c][t] -> y [c][t] (residual added). */
static void se_block(const pn_voc_ops *ops, const pn_q3tts_spk *s, const q3v_se_block *B, int t, const pn_vbuf *x,
                     pn_vbuf *h, pn_vbuf *r, pn_vbuf *pad, const pn_vbuf *ones, pn_vbuf *stat, pn_vbuf *y)
{
    const int c = s->channels, cs = c / Q3V_SCALE;
    const size_t part = (size_t)cs * t;

    tdnn(ops, x, c, t, &B->tdnn1, c, 1, 1, pad, h);
    pn_vbuf in0 = view(h, 0, part), out0 = view(r, 0, part);
    ops->axpbz(part, 1.0f, &in0, 0.0f, NULL, &out0);
    for (int i = 1; i < Q3V_SCALE; i++) {
        pn_vbuf in = view(h, (size_t)i * part, part), out = view(r, (size_t)i * part, part);
        if (i >= 2) {
            pn_vbuf prev = view(r, (size_t)(i - 1) * part, part);
            ops->axpbz(part, 1.0f, &in, 1.0f, &prev, &in);
        }
        tdnn(ops, &in, cs, t, &B->res[i - 1], cs, B->kernel, B->dilation, pad, &out);
    }
    tdnn(ops, r, c, t, &B->tdnn2, c, 1, 1, pad, h);
    pn_vbuf m = view(stat, 0, (size_t)c), e = view(stat, (size_t)c, (size_t)s->se_channels);
    ops->linear(c, t, 1, h, ones, NULL, &m);   /* mean over time: the ones row holds 1 / t */
    ops->linear(1, c, s->se_channels, &m, &B->se1.w, &B->se1.b, &e);
    ops->act(PN_VOC_ACT_RELU, 0.0f, (size_t)s->se_channels, &e, &e);
    ops->linear(1, s->se_channels, c, &e, &B->se2.w, &B->se2.b, &m);
    ops->act(PN_VOC_ACT_SIGMOID, 0.0f, (size_t)c, &m, &m);
    ops->channel_affine(1, c, t, h, &m, NULL, h);
    ops->axpbz((size_t)c * t, 1.0f, h, 1.0f, x, y);
}

/* Weighted mean and std over time of x [c][t] with weights w [c][t] (each row sums to 1), std floor eps. */
static void stats(const float *x, const float *w, int c, int t, double eps, float *mean, float *std)
{
    for (int i = 0; i < c; i++) {
        const float *xr = x + (size_t)i * t, *wr = w + (size_t)i * t;
        double m = 0.0, v = 0.0;
        for (int j = 0; j < t; j++)
            m += (double)wr[j] * xr[j];
        for (int j = 0; j < t; j++)
            v += (double)wr[j] * (xr[j] - m) * (xr[j] - m);
        mean[i] = (float)m;
        std[i] = (float)sqrt(v > eps ? v : eps);
    }
}

int pn_q3tts_spk_embed(const pn_voc_ops *ops, const pn_q3tts_spk *s, const float *mel, int t, float *out)
{
    const int c = s->channels, mf = s->mfa_channels;
    const size_t big = (size_t)(3 * mf > s->n_mels ? 3 * mf : s->n_mels) * (t + 2 * 8 * 4);
    pn_vbuf in = { 0 }, a = { 0 }, cat = { 0 }, h = { 0 }, r = { 0 }, pad = { 0 }, ones = { 0 }, st = { 0 },
            m = { 0 }, att = { 0 }, pooled = { 0 }, emb = { 0 };
    float *hx = malloc(sizeof(float) * (size_t)mf * t), *hw = malloc(sizeof(float) * (size_t)mf * t);
    float *ones_h = malloc(sizeof(float) * (size_t)t), *ps = malloc(sizeof(float) * 2 * (size_t)mf);
    float *ac = malloc(sizeof(float) * (size_t)3 * mf * t);
    int rc = -1;

    if (t < 1 || !hx || !hw || !ones_h || !ps || !ac || ops->alloc(&in, (size_t)s->n_mels * t) ||
        ops->alloc(&a, (size_t)c * t) || ops->alloc(&cat, (size_t)3 * c * t) || ops->alloc(&h, (size_t)c * t) ||
        ops->alloc(&r, (size_t)c * t) || ops->alloc(&pad, big) || ops->alloc(&ones, (size_t)t) ||
        ops->alloc(&st, (size_t)c + s->se_channels) || ops->alloc(&m, (size_t)mf * t) ||
        ops->alloc(&att, (size_t)3 * mf * t) || ops->alloc(&pooled, 2 * (size_t)mf) || ops->alloc(&emb, (size_t)s->dim))
        goto out;
    for (int j = 0; j < t; j++)
        ones_h[j] = 1.0f / (float)t;
    ops->upload(&ones, ones_h, (size_t)t);
    ops->upload(&in, mel, (size_t)s->n_mels * t);
    tdnn(ops, &in, s->n_mels, t, &s->b0, c, s->k0, 1, &pad, &a);
    /* block b writes its slice of cat (the MFA input); block b + 1 reads it */
    pn_vbuf slice[Q3V_SE_BLOCKS];
    for (int b = 0; b < Q3V_SE_BLOCKS; b++) {
        slice[b] = view(&cat, (size_t)b * c * t, (size_t)c * t);
        se_block(ops, s, &s->blk[b], t, b == 0 ? &a : &slice[b - 1], &h, &r, &pad, &ones, &st, &slice[b]);
    }
    tdnn(ops, &cat, 3 * c, t, &s->mfa, mf, 1, 1, &pad, &m);
    ops->download(hx, &m, (size_t)mf * t);
    for (size_t i = 0; i < (size_t)mf * t; i++)
        hw[i] = 1.0f / (float)t;
    stats(hx, hw, mf, t, 1e-12, ps, ps + mf);
    memcpy(ac, hx, sizeof(float) * (size_t)mf * t);
    for (int i = 0; i < mf; i++)
        for (int j = 0; j < t; j++) {
            ac[(size_t)(mf + i) * t + j] = ps[i];
            ac[(size_t)(2 * mf + i) * t + j] = ps[mf + i];
        }
    ops->upload(&att, ac, (size_t)3 * mf * t);
    pn_vbuf a1 = view(&cat, 0, (size_t)s->att_channels * t);
    tdnn(ops, &att, 3 * mf, t, &s->asp_tdnn, s->att_channels, 1, 1, &pad, &a1);
    ops->act(PN_VOC_ACT_TANH, 0.0f, (size_t)s->att_channels * t, &a1, &a1);
    pn_voc_conv1d cp = { .batch = 1, .c_in = s->att_channels, .t_in = t, .c_out = mf, .kernel = 1, .t_out = t };
    ops->conv1d(&cp, &a1, &s->asp_conv.w, &s->asp_conv.b, &att);
    ops->download(hw, &att, (size_t)mf * t);
    for (int i = 0; i < mf; i++) {   /* softmax over time */
        float *wr = hw + (size_t)i * t, mx = wr[0];
        double sum = 0.0;
        for (int j = 1; j < t; j++)
            mx = fmaxf(mx, wr[j]);
        for (int j = 0; j < t; j++)
            sum += (wr[j] = expf(wr[j] - mx));
        for (int j = 0; j < t; j++)
            wr[j] = (float)(wr[j] / sum);
    }
    stats(hx, hw, mf, t, 1e-12, ps, ps + mf);
    ops->upload(&pooled, ps, 2 * (size_t)mf);
    ops->linear(1, 2 * mf, s->dim, &pooled, &s->fc.w, &s->fc.b, &emb);
    rc = ops->download(out, &emb, (size_t)s->dim);
out:
    free(hx);
    free(hw);
    free(ones_h);
    free(ps);
    free(ac);
    pn_vbuf *all[] = { &in, &a, &cat, &h, &r, &pad, &ones, &st, &m, &att, &pooled, &emb };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++)
        if (all[i]->ptr)
            ops->release(all[i]);
    return rc;
}
