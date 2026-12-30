/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   kokoro_decoder.c
 * @brief  Kokoro's audio side and the chunk entry point: alignment expansion (each phoneme's
 *         features repeated for its frames), the decoder (F0 / N stride-2 convs, encode block,
 *         4 decode blocks with the asr residual, the last upsampling x2) and the iSTFTNet
 *         generator (harmonic source -> STFT 20 / 5 -> noise convs + res-blocks; upsample x10,
 *         x6 with 3 AdaIN res-blocks each; LeakyReLU 0.01, conv_post, exp / sin iSTFT).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "kokoro_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const int RES_KERNELS[3] = { 3, 7, 11 };
static const int RES_DILATIONS[3] = { 1, 3, 5 };

/* (1 + gamma) * IN(x) + beta (no activation) */
static pn_vbuf *adain(pn_kokoro *m, kk_scratch *s, const char *fc, pn_vbuf *x, int c, int t, const pn_vbuf *style)
{
    pn_vbuf *beta, *g1 = kk_style_proj(m, s, fc, style, c, &beta), *y = kk_new(s, (size_t)c * t);
    pn_voc_norm p = { .batch = 1, .channels = c, .t = t, .eps = 1e-5f };

    if (!g1 || !y)
        return NULL;
    m->ops->instance_norm(&p, x, g1, beta, y);
    kk_drop(s, g1);
    kk_drop(s, beta);
    return y;
}

static void snake(pn_kokoro *m, const char *alpha, pn_vbuf *x, int c, int t)
{
    pn_voc_snake p = { .batch = 1, .channels = c, .t = t };
    m->ops->snake(&p, x, kk_w(m, "%s", alpha), NULL, x);
}

/* AdaINResBlock1: x += conv2(snake(adain2(conv1_d(snake(adain1(x)))))) for d in 1, 3, 5. */
static pn_vbuf *resblock1(pn_kokoro *m, kk_scratch *s, const char *pre, pn_vbuf *x, int c, int t, int k,
                          const pn_vbuf *style)
{
    char a[200], w[200], b[200];

    for (int i = 0; i < 3 && x; i++) {
        int d = RES_DILATIONS[i];
        pn_vbuf *xt, *h;

        snprintf(a, sizeof(a), "%s.adain1.%d.fc", pre, i);
        xt = adain(m, s, a, x, c, t, style);
        if (!xt)
            return NULL;
        snprintf(a, sizeof(a), "%s.alpha1.%d", pre, i);
        snake(m, a, xt, c, t);
        snprintf(w, sizeof(w), "%s.convs1.%d.weight", pre, i);
        snprintf(b, sizeof(b), "%s.convs1.%d.bias", pre, i);
        h = kk_conv1d(m, s, w, b, xt, c, c, t, k, 1, d, (k * d - d) / 2, t);
        kk_drop(s, xt);
        if (!h)
            return NULL;
        snprintf(a, sizeof(a), "%s.adain2.%d.fc", pre, i);
        xt = adain(m, s, a, h, c, t, style);
        kk_drop(s, h);
        if (!xt)
            return NULL;
        snprintf(a, sizeof(a), "%s.alpha2.%d", pre, i);
        snake(m, a, xt, c, t);
        snprintf(w, sizeof(w), "%s.convs2.%d.weight", pre, i);
        snprintf(b, sizeof(b), "%s.convs2.%d.bias", pre, i);
        h = kk_conv1d(m, s, w, b, xt, c, c, t, k, 1, 1, (k - 1) / 2, t);
        kk_drop(s, xt);
        if (!h)
            return NULL;
        m->ops->axpbz((size_t)c * t, 1.0f, h, 1.0f, x, x);
        kk_drop(s, h);
    }
    return x;
}

static void fill_normal(float *x, size_t n, uint64_t seed)
{
    uint64_t st = seed;

    for (size_t i = 0; i < n; i += 2) {
        uint64_t z1 = (st += 0x9E3779B97F4A7C15ull), z2;
        double u1, u2, r;

        z1 = (z1 ^ (z1 >> 30)) * 0xBF58476D1CE4E5B9ull;
        z1 = (z1 ^ (z1 >> 27)) * 0x94D049BB133111EBull;
        z1 ^= z1 >> 31;
        z2 = (st += 0x9E3779B97F4A7C15ull);
        z2 = (z2 ^ (z2 >> 30)) * 0xBF58476D1CE4E5B9ull;
        z2 = (z2 ^ (z2 >> 27)) * 0x94D049BB133111EBull;
        z2 ^= z2 >> 31;
        u1 = ((z1 >> 11) + 1.0) / 9007199254740993.0;
        u2 = (z2 >> 11) / 9007199254740992.0;
        r = sqrt(-2.0 * log(u1));
        x[i] = (float)(r * cos(2.0 * M_PI * u2));
        if (i + 1 < n)
            x[i + 1] = (float)(r * sin(2.0 * M_PI * u2));
    }
}

static void *noise_main(void *arg)
{
    kk_scratch *s = arg;

    fill_normal(s->noise, s->noise_n, s->noise_seed);
    return NULL;
}

/* Start drawing the n normals of seed on a host thread (on the 2-core K80 host the draw was ~13 ms per second of
 * audio, serial before the harmonic source); harmonic_spec takes them. Without a thread it draws them there. */
static void noise_start(kk_scratch *s, size_t n, uint64_t seed)
{
    if (!(s->noise = malloc(sizeof(float) * n)))
        return;
    s->noise_n = n;
    s->noise_seed = seed;
    s->noise_live = pthread_create(&s->noise_th, NULL, noise_main, s) == 0;
    if (!s->noise_live) {
        free(s->noise);
        s->noise = NULL;
    }
}

/* The drawn normals when they are the n of seed (malloc'd; the caller frees), else NULL. */
static float *noise_take(kk_scratch *s, size_t n, uint64_t seed)
{
    float *x = NULL;

    if (s->noise_live) {
        pthread_join(s->noise_th, NULL);
        s->noise_live = 0;
    }
    if (s->noise && s->noise_n == n && s->noise_seed == seed)
        x = s->noise;
    else
        free(s->noise);
    s->noise = NULL;
    return x;
}

/* Harmonic source -> har [22][frames 120 L + 1] (magnitude rows, then phase rows). */
static pn_vbuf *harmonic_spec(pn_kokoro *m, kk_scratch *s, pn_vbuf *f0, int f0_len, uint64_t seed, int *har_t)
{
    size_t samples = (size_t)f0_len * 300;
    pn_voc_sinegen p = { .mode = PN_VOC_SINEGEN_KOKORO, .frames = f0_len, .upsample = 300, .harmonics = 9,
                         .sample_rate = 24000.0f, .sine_amp = 0.1f, .noise_std = 0.003f, .voiced_threshold = 10.0f };
    float *noise_host = noise_take(s, 9 * samples, seed), lw[9], lb;
    pn_vbuf *noise = kk_new(s, 9 * samples), *src = kk_new(s, samples), *mag, *ph, *har, *w;
    const kk_tensor *lin_w = kk_find(m, "decoder.generator.m_source.l_linear.weight");
    const kk_tensor *lin_b = kk_find(m, "decoder.generator.m_source.l_linear.bias");
    int frames = (int)(samples / 5) + 1;

    int drawn = noise_host != NULL;

    if (!drawn)
        noise_host = malloc(sizeof(float) * 9 * samples);
    if (!noise_host || !noise || !src || !lin_w || !lin_b) {
        free(noise_host);
        s->failed = 1;
        return NULL;
    }
    if (!drawn)
        fill_normal(noise_host, 9 * samples, seed);
    m->ops->upload(noise, noise_host, 9 * samples);
    free(noise_host);
    m->ops->download(lw, &lin_w->buf, 9);
    m->ops->download(&lb, &lin_b->buf, 1);
    w = kk_new(s, 9);
    if (!w)
        return NULL;
    m->ops->upload(w, lw, 9);
    m->ops->sinegen(&p, f0, NULL, noise, w, lb, src, NULL);
    kk_drop(s, noise);
    mag = kk_new(s, 11 * (size_t)frames);
    ph = kk_new(s, 11 * (size_t)frames);
    har = kk_new(s, 22 * (size_t)frames);
    if (!mag || !ph || !har)
        return NULL;
    m->ops->stft_mag_phase(1, 20, 5, (int)samples, src, mag, ph);
    m->ops->concat_rows(1, 11, 11, frames, mag, ph, har);
    kk_drop(s, src);
    kk_drop(s, mag);
    kk_drop(s, ph);
    *har_t = frames;
    return har;
}

static pn_vbuf *generator(pn_kokoro *m, kk_scratch *s, pn_vbuf *x, int t, pn_vbuf *f0, const pn_vbuf *style,
                          uint64_t seed)
{
    static const int ch[3] = { 512, 256, 128 }, up_k[2] = { 20, 12 }, up_s[2] = { 10, 6 };
    int har_t, cur_t = t;
    pn_vbuf *har = harmonic_spec(m, s, f0, t, seed, &har_t), *out;
    char pre[200], w[200], b[200];

    if (!har)
        return NULL;
    for (int i = 0; i < 2; i++) {
        int c = ch[i + 1], next_t = (cur_t - 1) * up_s[i] - 2 * ((up_k[i] - up_s[i]) / 2) + up_k[i];
        int src_t = i == 0 ? next_t : har_t;
        pn_voc_conv_t1d up = { .batch = 1, .c_in = ch[i], .t_in = cur_t, .c_out = c, .kernel = up_k[i],
                               .stride = up_s[i], .pad_left = (up_k[i] - up_s[i]) / 2, .t_out = next_t };
        pn_vbuf *xs, *xu, *sum = NULL;

        m->ops->act(PN_VOC_ACT_LEAKY_RELU, 0.1f, (size_t)ch[i] * cur_t, x, x);
        snprintf(w, sizeof(w), "decoder.generator.noise_convs.%d.weight", i);
        snprintf(b, sizeof(b), "decoder.generator.noise_convs.%d.bias", i);
        xs = i == 0 ? kk_conv1d(m, s, w, b, har, 22, c, har_t, 12, 6, 1, 3, src_t)
                    : kk_conv1d(m, s, w, b, har, 22, c, har_t, 1, 1, 1, 0, src_t);
        snprintf(pre, sizeof(pre), "decoder.generator.noise_res.%d", i);
        xs = xs ? resblock1(m, s, pre, xs, c, src_t, i == 0 ? 7 : 11, style) : NULL;
        xu = kk_new(s, (size_t)c * next_t);
        if (!xs || !xu)
            return NULL;
        m->ops->conv_transpose1d(&up, x, kk_w(m, "decoder.generator.ups.%d.weight", i),
                                 kk_w(m, "decoder.generator.ups.%d.bias", i), xu);
        kk_drop(s, x);
        if (i == 1) {
            pn_vbuf *padded = kk_new(s, (size_t)c * (next_t + 1));
            if (!padded)
                return NULL;
            m->ops->pad_reflect(c, next_t, 1, 0, xu, padded);
            kk_drop(s, xu);
            xu = padded;
            next_t++;
        }
        m->ops->axpbz((size_t)c * next_t, 1.0f, xu, 1.0f, xs, xu);
        kk_drop(s, xs);
        for (int j = 0; j < 3; j++) {
            pn_vbuf *copy = kk_new(s, (size_t)c * next_t), *r;

            if (!copy)
                return NULL;
            m->ops->axpbz((size_t)c * next_t, 1.0f, xu, 0.0f, NULL, copy);
            snprintf(pre, sizeof(pre), "decoder.generator.resblocks.%d", i * 3 + j);
            r = resblock1(m, s, pre, copy, c, next_t, RES_KERNELS[j], style);
            if (!r)
                return NULL;
            if (!sum) {
                sum = r;
            } else {
                m->ops->axpbz((size_t)c * next_t, 1.0f, sum, 1.0f, r, sum);
                kk_drop(s, r);
            }
        }
        kk_drop(s, xu);
        m->ops->axpbz((size_t)c * next_t, 1.0f / 3.0f, sum, 0.0f, NULL, sum);
        x = sum;
        cur_t = next_t;
    }
    kk_drop(s, har);
    m->ops->act(PN_VOC_ACT_LEAKY_RELU, 0.01f, 128 * (size_t)cur_t, x, x);
    {
        pn_vbuf *post = kk_conv1d(m, s, "decoder.generator.conv_post.weight", "decoder.generator.conv_post.bias", x,
                                  128, 22, cur_t, 7, 1, 1, 3, cur_t);
        pn_voc_istft ip = { .batch = 1, .n_fft = 20, .hop = 5, .frames = cur_t };

        kk_drop(s, x);
        out = post ? kk_new(s, 5 * (size_t)(cur_t - 1)) : NULL;
        if (!out)
            return NULL;
        m->ops->istft_head(&ip, post, out);
        kk_drop(s, post);
    }
    return out;
}

int kk_decoder_forward(pn_kokoro *m, kk_scratch *s, pn_vbuf *asr, pn_vbuf *f0, pn_vbuf *n, int frames,
                       const pn_vbuf *style, uint64_t seed, pn_vbuf **pcm)
{
    pn_vbuf *f0c = kk_conv1d(m, s, "decoder.F0_conv.weight", "decoder.F0_conv.bias", f0, 1, 1, 2 * frames, 3, 2, 1, 1,
                             frames);
    pn_vbuf *nc = kk_conv1d(m, s, "decoder.N_conv.weight", "decoder.N_conv.bias", n, 1, 1, 2 * frames, 3, 2, 1, 1,
                            frames);
    pn_vbuf *x = kk_new(s, 514 * (size_t)frames), *fn = kk_new(s, 2 * (size_t)frames), *asr_res, *y;
    char pre[64];

    if (!f0c || !nc || !x || !fn)
        return -1;
    m->ops->concat_rows(1, 1, 1, frames, f0c, nc, fn);
    m->ops->concat_rows(1, 512, 2, frames, asr, fn, x);
    y = kk_adain_resblk1d(m, s, "decoder.encode", x, 514, 1024, frames, 0, style);
    kk_drop(s, x);
    asr_res = kk_conv1d(m, s, "decoder.asr_res.0.weight", "decoder.asr_res.0.bias", asr, 512, 64, frames, 1, 1, 1, 0,
                        frames);
    if (!y || !asr_res)
        return -1;
    for (int i = 0; i < 4; i++) {
        pn_vbuf *cat = kk_new(s, 1090 * (size_t)frames), *tail = kk_new(s, 66 * (size_t)frames), *z;

        if (!cat || !tail)
            return -1;
        m->ops->concat_rows(1, 64, 2, frames, asr_res, fn, tail);
        m->ops->concat_rows(1, 1024, 66, frames, y, tail, cat);
        kk_drop(s, tail);
        kk_drop(s, y);
        snprintf(pre, sizeof(pre), "decoder.decode.%d", i);
        z = kk_adain_resblk1d(m, s, pre, cat, 1090, i == 3 ? 512 : 1024, frames, i == 3, style);
        kk_drop(s, cat);
        if (!z)
            return -1;
        y = z;
    }
    kk_drop(s, asr_res);
    *pcm = generator(m, s, y, 2 * frames, f0, style, seed);
    return *pcm ? 0 : -1;
}

/* en[c][f] = x[c][phoneme of frame f] */
static pn_vbuf *expand(pn_kokoro *m, kk_scratch *s, pn_vbuf *x, int c, int t, const int *dur, int frames)
{
    float *src = malloc(sizeof(float) * (size_t)c * t), *dst = malloc(sizeof(float) * (size_t)c * frames);
    pn_vbuf *y = kk_new(s, (size_t)c * frames);

    if (!src || !dst || !y) {
        free(src);
        free(dst);
        s->failed = 1;
        return NULL;
    }
    m->ops->download(src, x, (size_t)c * t);
    for (int ch = 0; ch < c; ch++) {
        int f = 0;
        for (int i = 0; i < t; i++)
            for (int k = 0; k < dur[i]; k++)
                dst[(size_t)ch * frames + f++] = src[(size_t)ch * t + i];
    }
    m->ops->upload(y, dst, (size_t)c * frames);
    free(src);
    free(dst);
    return y;
}

/* PN_TTS_PROFILE=1: each chunk's stages on stderr (each stage ends on a download, so a device has finished it). */
static double prof_now(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int prof_on(void)
{
    static int on = -1;

    if (on < 0)
        on = getenv("PN_TTS_PROFILE") && atoi(getenv("PN_TTS_PROFILE")) > 0;
    return on;
}

static void prof_sync(const pn_kokoro *m, const pn_vbuf *b)
{
    float one;

    if (b)
        m->ops->download(&one, b, 1);
}

int pn_kokoro_synth(pn_kokoro *m, const int *ids, int n, const float *style_row, float speed, uint64_t noise_seed,
                    pn_kokoro_out *out, char *err, size_t err_cap)
{
    kk_scratch *s = calloc(1, sizeof(kk_scratch));
    int t = n + 2, *padded = malloc(sizeof(int) * (size_t)(n + 2)), rc = -1;
    kk_text_out text = { 0 };
    pn_vbuf *en, *asr, *f0 = NULL, *nn = NULL, *pcm = NULL, *style_pred, *style_dec;
    double p0 = prof_on() ? prof_now() : 0, p1 = 0, p2 = 0, p3 = 0;

    memset(out, 0, sizeof(*out));
    if (!s || !padded || n < 1 || n > PN_KOKORO_MAX_IDS - 2 || speed <= 0.0f) {
        snprintf(err, err_cap, n < 1 || n > PN_KOKORO_MAX_IDS - 2 ? "chunk must have 1..510 phonemes" :
                               speed <= 0.0f ? "speed must be > 0" : "out of memory");
        goto done;
    }
    s->ops = m->ops;
    padded[0] = padded[t - 1] = 0;
    memcpy(padded + 1, ids, sizeof(int) * (size_t)n);
    if (kk_text_forward(m, s, padded, t, style_row, speed, &text) != 0)
        goto fail;
    noise_start(s, (size_t)9 * PN_KOKORO_SAMPLES_PER_FRAME * (size_t)text.frames, noise_seed);
    if (p0)
        p1 = prof_now();
    en = expand(m, s, text.d, 640, t, text.dur, text.frames);
    asr = expand(m, s, text.t_en, 512, t, text.dur, text.frames);
    style_pred = kk_new(s, 128);
    style_dec = kk_new(s, 128);
    if (!en || !asr || !style_pred || !style_dec)
        goto fail;
    m->ops->upload(style_pred, style_row + 128, 128);
    m->ops->upload(style_dec, style_row, 128);
    kk_drop(s, text.d);
    kk_drop(s, text.t_en);
    if (kk_f0n_forward(m, s, en, text.frames, style_pred, &f0, &nn) != 0)
        goto fail;
    if (p0) {
        prof_sync(m, nn);
        p2 = prof_now();
    }
    kk_drop(s, en);
    if (kk_decoder_forward(m, s, asr, f0, nn, text.frames, style_dec, noise_seed, &pcm) != 0)
        goto fail;
    if (p0) {
        prof_sync(m, pcm);
        p3 = prof_now();
    }
    out->samples = (size_t)text.frames * PN_KOKORO_SAMPLES_PER_FRAME;
    out->pcm = malloc(sizeof(float) * out->samples);
    if (!out->pcm)
        goto fail;
    m->ops->download(out->pcm, pcm, out->samples);
    if (p0)
        fprintf(stderr, "kokoro profile: phonemes %d frames %d audio %.2f s: text %.1f f0n %.1f decoder %.1f out %.1f ms\n",
                n, text.frames, (double)out->samples / PN_KOKORO_RATE, (p1 - p0) * 1e3, (p2 - p1) * 1e3, (p3 - p2) * 1e3,
                (prof_now() - p3) * 1e3);
    out->durations = text.dur;
    out->n_durations = t;
    text.dur = NULL;
    out->durations_raw = text.dur_raw;
    text.dur_raw = NULL;
    rc = 0;
    goto done;
fail:
    snprintf(err, err_cap, "kokoro forward failed (out of memory or a missing tensor)");
done:
    free(text.dur);
    free(text.dur_raw);
    if (s) {
        free(noise_take(s, 0, 0));   /* a forward that failed before the harmonic source: join the draw */
        kk_scratch_free(s);
    }
    free(s);
    free(padded);
    return rc;
}

int pn_kokoro_durations(pn_kokoro *m, const int *ids, int n, const float *style_row, float speed, pn_kokoro_out *out,
                        char *err, size_t err_cap)
{
    kk_scratch *s = calloc(1, sizeof(kk_scratch));
    int t = n + 2, *padded = malloc(sizeof(int) * (size_t)(n + 2)), rc = -1;
    kk_text_out text = { 0 };

    memset(out, 0, sizeof(*out));
    if (!s || !padded || n < 1 || n > PN_KOKORO_MAX_IDS - 2 || speed <= 0.0f) {
        snprintf(err, err_cap, n < 1 || n > PN_KOKORO_MAX_IDS - 2 ? "chunk must have 1..510 phonemes" :
                               speed <= 0.0f ? "speed must be > 0" : "out of memory");
    } else {
        s->ops = m->ops;
        padded[0] = padded[t - 1] = 0;
        memcpy(padded + 1, ids, sizeof(int) * (size_t)n);
        if (kk_text_forward(m, s, padded, t, style_row, speed, &text) == 0) {
            out->samples = (size_t)text.frames * PN_KOKORO_SAMPLES_PER_FRAME;
            out->durations = text.dur;
            out->durations_raw = text.dur_raw;
            out->n_durations = t;
            text.dur = NULL;
            text.dur_raw = NULL;
            rc = 0;
        } else {
            snprintf(err, err_cap, "kokoro forward failed (out of memory or a missing tensor)");
        }
    }
    free(text.dur);
    free(text.dur_raw);
    if (s)
        kk_scratch_free(s);
    free(s);
    free(padded);
    return rc;
}

void pn_kokoro_out_free(pn_kokoro_out *out)
{
    free(out->pcm);
    free(out->durations_raw);
    free(out->durations);
    out->pcm = NULL;
    out->durations = NULL;
    out->durations_raw = NULL;
}
