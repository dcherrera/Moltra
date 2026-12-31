/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   kokoro_internal.h
 * @brief  Kokoro model state shared by the loader and the forward files (kokoro_text.c:
 *         ALBERT, duration path, text encoder; kokoro_decoder.c: decoder + generator), and the
 *         scratch-buffer helpers the forward uses.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_MODELS_KOKORO_INTERNAL_H
#define PN_MODELS_KOKORO_INTERNAL_H

#include <pthread.h>
#include <stdint.h>

#include "kokoro.h"

typedef struct {
    char name[200];
    int ndim;
    int64_t shape[4];   /* PyTorch order */
    pn_vbuf buf;
} kk_tensor;

typedef struct {
    uint32_t cp;
    int id;
} kk_vocab;

struct pn_kokoro {
    const pn_voc_ops *ops;
    kk_tensor *tensors;
    int n_tensors;
    kk_vocab *vocab;
    int n_vocab;
    char **voice_names;
    float *voices;      /* host [n_voices][510][256] */
    int n_voices;
};

const kk_tensor *kk_find(const pn_kokoro *m, const char *name);
/** Weight by printf-style name; NULL (and a message on stderr) when missing. */
const pn_vbuf *kk_w(const pn_kokoro *m, const char *fmt, ...);

/* Scratch buffers of one synthesis call, all released by kk_scratch_free. */
#define KK_MAX_SCRATCH 4096
typedef struct {
    const pn_voc_ops *ops;
    pn_vbuf bufs[KK_MAX_SCRATCH];
    int n;
    int failed;
    /* the harmonic source's normals, drawn on a host thread while the device runs the text and F0 / N stages */
    float *noise;
    size_t noise_n;
    uint64_t noise_seed;
    pthread_t noise_th;
    int noise_live;
} kk_scratch;

pn_vbuf *kk_new(kk_scratch *s, size_t count);
/** Release b now (it stays in the list as an empty slot). */
void kk_drop(kk_scratch *s, pn_vbuf *b);
void kk_scratch_free(kk_scratch *s);

/* Forward pieces (channel-first [C][T] unless noted). */
typedef struct {
    pn_vbuf *d;      /* duration-encoder output [640][T] */
    pn_vbuf *t_en;   /* text encoder output [512][T] */
    int *dur;        /* [T] */
    float *dur_raw;   /* [T] before rounding */
    int frames;      /* sum of dur */
} kk_text_out;

int kk_text_forward(pn_kokoro *m, kk_scratch *s, const int *ids, int t, const float *style_row,
                    float speed, kk_text_out *out);
/** F0 / N curves [2 * frames] from the expanded duration features en [640][frames]. */
int kk_f0n_forward(pn_kokoro *m, kk_scratch *s, pn_vbuf *en, int frames, const pn_vbuf *style,
                   pn_vbuf **f0, pn_vbuf **n);
/** Decoder + generator: asr [512][frames], f0 / n [2 * frames] -> pcm [600 * frames]. */
int kk_decoder_forward(pn_kokoro *m, kk_scratch *s, pn_vbuf *asr, pn_vbuf *f0, pn_vbuf *n, int frames,
                       const pn_vbuf *style_dec, uint64_t noise_seed, pn_vbuf **pcm);

/* Shared blocks (kokoro_blocks.c). */
pn_vbuf *kk_style_proj(pn_kokoro *m, kk_scratch *s, const char *fc, const pn_vbuf *style, int channels,
                       pn_vbuf **beta);
pn_vbuf *kk_adain_resblk1d(pn_kokoro *m, kk_scratch *s, const char *pre, pn_vbuf *x, int c_in, int c_out,
                           int t, int upsample, const pn_vbuf *style);
pn_vbuf *kk_conv1d(pn_kokoro *m, kk_scratch *s, const char *wname, const char *bname, pn_vbuf *x,
                   int c_in, int c_out, int t, int k, int stride, int dilation, int pad, int t_out);
pn_vbuf *kk_bilstm(pn_kokoro *m, kk_scratch *s, const char *pre, pn_vbuf *x, int c_in, int hidden, int t);

#endif /* PN_MODELS_KOKORO_INTERNAL_H */
