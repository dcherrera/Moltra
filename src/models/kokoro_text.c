/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   kokoro_text.c
 * @brief  Kokoro's text side: ALBERT (one shared layer applied 12 times, LayerNorm eps 1e-12,
 *         gelu_new), bert_encoder, the duration encoder (3 x BiLSTM + AdaLayerNorm with the
 *         style re-concatenated), the duration readout round(sum(sigmoid(proj)) / speed) >= 1,
 *         the text encoder (3 x conv5 + channel LayerNorm + LeakyReLU 0.2, BiLSTM) and the
 *         F0 / N predictor (shared BiLSTM, 3 AdainResBlk1d each, 1x1 projection).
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

#define KK_BERT "bert.encoder.albert_layer_groups.0.albert_layers.0"
#define KK_HIDDEN 768
#define KK_HEADS 12
#define KK_FFN 2048

/* rows x in -> rows x out with the named linear layer */
static pn_vbuf *linear(pn_kokoro *m, kk_scratch *s, const char *pre, pn_vbuf *x, int rows, int in, int out)
{
    const pn_vbuf *w = kk_w(m, "%s.weight", pre), *b = kk_w(m, "%s.bias", pre);
    pn_vbuf *y = kk_new(s, (size_t)rows * out);

    if (!w || !b || !y || !x) {
        s->failed = 1;
        return NULL;
    }
    m->ops->linear(rows, in, out, x, w, b, y);
    return y;
}

static void layer_norm_rows(pn_kokoro *m, const char *pre, pn_vbuf *x, int rows, int ch, float eps)
{
    pn_voc_norm p = { .batch = 1, .channels = ch, .t = rows, .eps = eps };
    m->ops->layer_norm_cl(&p, x, kk_w(m, "%s.weight", pre), kk_w(m, "%s.bias", pre), x);
}

/* ALBERT on ids [t] -> hidden [t][768] (channel-last). */
static pn_vbuf *albert(pn_kokoro *m, kk_scratch *s, const int *ids, int t)
{
    const kk_tensor *word = kk_find(m, "bert.embeddings.word_embeddings.weight");
    const kk_tensor *pos = kk_find(m, "bert.embeddings.position_embeddings.weight");
    const kk_tensor *type = kk_find(m, "bert.embeddings.token_type_embeddings.weight");
    float *host = malloc(sizeof(float) * (size_t)t * 128), *wh = malloc(sizeof(float) * 178 * 128);
    float *ph = malloc(sizeof(float) * (size_t)t * 128), *th = malloc(sizeof(float) * 128);
    pn_vbuf *e = kk_new(s, (size_t)t * 128), *h;
    pn_voc_attn ap = { .heads = KK_HEADS, .t_q = t, .t_k = t, .dim = 64, .scale = 0.125f };

    if (!host || !wh || !ph || !th || !e || !word || !pos || !type) {
        s->failed = 1;
        free(host); free(wh); free(ph); free(th);
        return NULL;
    }
    m->ops->download(wh, &word->buf, 178 * 128);
    m->ops->download(ph, &pos->buf, (size_t)t * 128);
    m->ops->download(th, &type->buf, 128);
    for (int i = 0; i < t; i++)
        for (int c = 0; c < 128; c++)
            host[(size_t)i * 128 + c] = wh[(size_t)ids[i] * 128 + c] + ph[(size_t)i * 128 + c] + th[c];
    m->ops->upload(e, host, (size_t)t * 128);
    free(host); free(wh); free(ph); free(th);
    layer_norm_rows(m, "bert.embeddings.LayerNorm", e, t, 128, 1e-12f);
    h = linear(m, s, "bert.encoder.embedding_hidden_mapping_in", e, t, 128, KK_HIDDEN);
    kk_drop(s, e);
    for (int layer = 0; layer < 12 && h; layer++) {
        pn_vbuf *q = linear(m, s, KK_BERT ".attention.query", h, t, KK_HIDDEN, KK_HIDDEN);
        pn_vbuf *k = linear(m, s, KK_BERT ".attention.key", h, t, KK_HIDDEN, KK_HIDDEN);
        pn_vbuf *v = linear(m, s, KK_BERT ".attention.value", h, t, KK_HIDDEN, KK_HIDDEN);
        pn_vbuf *ctx = kk_new(s, (size_t)t * KK_HIDDEN), *o, *f1, *f2;

        if (!q || !k || !v || !ctx)
            return NULL;
        m->ops->attn(&ap, q, k, v, NULL, ctx);
        kk_drop(s, q); kk_drop(s, k); kk_drop(s, v);
        o = linear(m, s, KK_BERT ".attention.dense", ctx, t, KK_HIDDEN, KK_HIDDEN);
        kk_drop(s, ctx);
        if (!o)
            return NULL;
        m->ops->axpbz((size_t)t * KK_HIDDEN, 1.0f, o, 1.0f, h, o);
        layer_norm_rows(m, KK_BERT ".attention.LayerNorm", o, t, KK_HIDDEN, 1e-12f);
        kk_drop(s, h);
        f1 = linear(m, s, KK_BERT ".ffn", o, t, KK_HIDDEN, KK_FFN);
        if (!f1)
            return NULL;
        m->ops->act(PN_VOC_ACT_GELU_TANH, 0.0f, (size_t)t * KK_FFN, f1, f1);
        f2 = linear(m, s, KK_BERT ".ffn_output", f1, t, KK_FFN, KK_HIDDEN);
        kk_drop(s, f1);
        if (!f2)
            return NULL;
        m->ops->axpbz((size_t)t * KK_HIDDEN, 1.0f, f2, 1.0f, o, f2);
        layer_norm_rows(m, KK_BERT ".full_layer_layer_norm", f2, t, KK_HIDDEN, 1e-12f);
        kk_drop(s, o);
        h = f2;
    }
    return h;
}

/* [c][t] buffer of the style vector repeated over t. */
static pn_vbuf *style_columns(pn_kokoro *m, kk_scratch *s, const float *style, int c, int t)
{
    float *host = malloc(sizeof(float) * (size_t)c * t);
    pn_vbuf *y = kk_new(s, (size_t)c * t);

    if (!host || !y) {
        free(host);
        s->failed = 1;
        return NULL;
    }
    for (int i = 0; i < c; i++)
        for (int j = 0; j < t; j++)
            host[(size_t)i * t + j] = style[i];
    m->ops->upload(y, host, (size_t)c * t);
    free(host);
    return y;
}

/* DurationEncoder: d_en [512][t] + style -> d [640][t]. */
static pn_vbuf *duration_encoder(pn_kokoro *m, kk_scratch *s, pn_vbuf *d_en, int t, const float *style,
                                 const pn_vbuf *style_buf)
{
    pn_vbuf *sc = style_columns(m, s, style, 128, t), *x = kk_new(s, (size_t)640 * t);
    char pre[160];

    if (!sc || !x)
        return NULL;
    m->ops->concat_rows(1, 512, 128, t, d_en, sc, x);
    for (int l = 0; l < 3; l++) {
        pn_vbuf *h, *beta, *g1, *cat;
        pn_voc_norm p = { .batch = 1, .channels = 512, .t = t, .eps = 1e-5f };

        snprintf(pre, sizeof(pre), "predictor.text_encoder.lstms.%d", 2 * l);
        h = kk_bilstm(m, s, pre, x, 640, 256, t);
        kk_drop(s, x);
        snprintf(pre, sizeof(pre), "predictor.text_encoder.lstms.%d.fc", 2 * l + 1);
        g1 = kk_style_proj(m, s, pre, style_buf, 512, &beta);
        if (!h || !g1)
            return NULL;
        m->ops->layer_norm_cf(&p, h, g1, beta, h);
        cat = kk_new(s, (size_t)640 * t);
        if (!cat)
            return NULL;
        m->ops->concat_rows(1, 512, 128, t, h, sc, cat);
        kk_drop(s, h);
        kk_drop(s, g1);
        kk_drop(s, beta);
        x = cat;
    }
    kk_drop(s, sc);
    return x;
}

static int durations(pn_kokoro *m, kk_scratch *s, pn_vbuf *d, int t, float speed, int *dur, float *raw,
                     int *frames)
{
    pn_vbuf *x = kk_bilstm(m, s, "predictor.lstm", d, 640, 256, t), *proj;
    float *host;

    if (!x)
        return -1;
    proj = kk_conv1d(m, s, "predictor.duration_proj.linear_layer.weight", "predictor.duration_proj.linear_layer.bias",
                     x, 512, 50, t, 1, 1, 1, 0, t);
    kk_drop(s, x);
    host = malloc(sizeof(float) * 50 * (size_t)t);
    if (!proj || !host) {
        free(host);
        return -1;
    }
    m->ops->download(host, proj, 50 * (size_t)t);
    *frames = 0;
    for (int i = 0; i < t; i++) {
        double sum = 0.0;
        long r;

        for (int k = 0; k < 50; k++)
            sum += 1.0 / (1.0 + exp(-(double)host[(size_t)k * t + i]));
        r = (long)rint(sum / speed);   /* torch.round rounds half to even, as rint does */
        raw[i] = (float)(sum / speed);
        dur[i] = r < 1 ? 1 : (int)r;
        *frames += dur[i];
    }
    free(host);
    kk_drop(s, proj);
    return 0;
}

static pn_vbuf *text_encoder(pn_kokoro *m, kk_scratch *s, const int *ids, int t)
{
    const kk_tensor *emb = kk_find(m, "text_encoder.embedding.weight");
    float *table = malloc(sizeof(float) * 178 * 512), *host = malloc(sizeof(float) * 512 * (size_t)t);
    pn_vbuf *x = kk_new(s, 512 * (size_t)t), *y;
    char w[160], b[160], g[160];

    if (!emb || !table || !host || !x) {
        free(table);
        free(host);
        s->failed = 1;
        return NULL;
    }
    m->ops->download(table, &emb->buf, 178 * 512);
    for (int c = 0; c < 512; c++)
        for (int i = 0; i < t; i++)
            host[(size_t)c * t + i] = table[(size_t)ids[i] * 512 + c];
    m->ops->upload(x, host, 512 * (size_t)t);
    free(table);
    free(host);
    for (int l = 0; l < 3; l++) {
        pn_voc_norm p = { .batch = 1, .channels = 512, .t = t, .eps = 1e-5f };

        snprintf(w, sizeof(w), "text_encoder.cnn.%d.0.weight", l);
        snprintf(b, sizeof(b), "text_encoder.cnn.%d.0.bias", l);
        y = kk_conv1d(m, s, w, b, x, 512, 512, t, 5, 1, 1, 2, t);
        kk_drop(s, x);
        if (!y)
            return NULL;
        snprintf(g, sizeof(g), "text_encoder.cnn.%d.1", l);
        m->ops->layer_norm_cf(&p, y, kk_w(m, "%s.gamma", g), kk_w(m, "%s.beta", g), y);
        m->ops->act(PN_VOC_ACT_LEAKY_RELU, 0.2f, 512 * (size_t)t, y, y);
        x = y;
    }
    y = kk_bilstm(m, s, "text_encoder.lstm", x, 512, 256, t);
    kk_drop(s, x);
    return y;
}

int kk_text_forward(pn_kokoro *m, kk_scratch *s, const int *ids, int t, const float *style_row, float speed,
                    kk_text_out *out)
{
    pn_vbuf *h = albert(m, s, ids, t), *d_en_cl, *d_en, *style_buf;

    memset(out, 0, sizeof(*out));
    if (!h)
        return -1;
    d_en_cl = linear(m, s, "bert_encoder", h, t, KK_HIDDEN, 512);
    kk_drop(s, h);
    d_en = kk_new(s, 512 * (size_t)t);
    style_buf = kk_new(s, 128);
    if (!d_en_cl || !d_en || !style_buf)
        return -1;
    m->ops->transpose(1, t, 512, d_en_cl, d_en);
    kk_drop(s, d_en_cl);
    m->ops->upload(style_buf, style_row + 128, 128);
    out->d = duration_encoder(m, s, d_en, t, style_row + 128, style_buf);
    kk_drop(s, d_en);
    out->dur = malloc(sizeof(int) * (size_t)t);
    out->dur_raw = malloc(sizeof(float) * (size_t)t);
    if (!out->d || !out->dur || !out->dur_raw ||
        durations(m, s, out->d, t, speed, out->dur, out->dur_raw, &out->frames) != 0)
        return -1;
    out->t_en = text_encoder(m, s, ids, t);
    kk_drop(s, style_buf);
    return out->t_en ? 0 : -1;
}

int kk_f0n_forward(pn_kokoro *m, kk_scratch *s, pn_vbuf *en, int frames, const pn_vbuf *style, pn_vbuf **f0,
                   pn_vbuf **n)
{
    pn_vbuf *x = kk_bilstm(m, s, "predictor.shared", en, 640, 256, frames);
    const char *branch[2] = { "F0", "N" };
    pn_vbuf **outs[2] = { f0, n };

    if (!x)
        return -1;
    for (int b = 0; b < 2; b++) {
        char pre[64], w[64], bias[64];
        pn_vbuf *y = kk_adain_resblk1d(m, s, (snprintf(pre, sizeof(pre), "predictor.%s.0", branch[b]), pre), x,
                                       512, 512, frames, 0, style);
        pn_vbuf *y2 = y ? kk_adain_resblk1d(m, s, (snprintf(pre, sizeof(pre), "predictor.%s.1", branch[b]), pre),
                                            y, 512, 256, frames, 1, style) : NULL;
        pn_vbuf *y3;

        kk_drop(s, y);
        y3 = y2 ? kk_adain_resblk1d(m, s, (snprintf(pre, sizeof(pre), "predictor.%s.2", branch[b]), pre), y2,
                                    256, 256, 2 * frames, 0, style) : NULL;
        kk_drop(s, y2);
        snprintf(w, sizeof(w), "predictor.%s_proj.weight", branch[b]);
        snprintf(bias, sizeof(bias), "predictor.%s_proj.bias", branch[b]);
        *outs[b] = y3 ? kk_conv1d(m, s, w, bias, y3, 256, 1, 2 * frames, 1, 1, 1, 0, 2 * frames) : NULL;
        kk_drop(s, y3);
        if (!*outs[b])
            return -1;
    }
    kk_drop(s, x);
    return 0;
}
