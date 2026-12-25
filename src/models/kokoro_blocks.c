/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   kokoro_blocks.c
 * @brief  Kokoro building blocks on the op table: scratch buffers, conv1d by weight name, the
 *         style projections (AdaIN / AdaLN: fc(s) -> 1 + gamma, beta), AdainResBlk1d (with the
 *         x2 upsample variant) and the bidirectional LSTM.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "kokoro_internal.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

pn_vbuf *kk_new(kk_scratch *s, size_t count)
{
    pn_vbuf *b;

    if (s->failed || s->n >= KK_MAX_SCRATCH) {
        s->failed = 1;
        return NULL;
    }
    b = &s->bufs[s->n];
    if (s->ops->alloc(b, count) != 0) {
        s->failed = 1;
        return NULL;
    }
    s->n++;
    return b;
}

void kk_drop(kk_scratch *s, pn_vbuf *b)
{
    if (b && b->ptr)
        s->ops->release(b);
}

void kk_scratch_free(kk_scratch *s)
{
    for (int i = 0; i < s->n; i++)
        if (s->bufs[i].ptr)
            s->ops->release(&s->bufs[i]);
    s->n = 0;
}

pn_vbuf *kk_conv1d(pn_kokoro *m, kk_scratch *s, const char *wname, const char *bname, pn_vbuf *x,
                   int c_in, int c_out, int t, int k, int stride, int dilation, int pad, int t_out)
{
    const pn_vbuf *w = kk_w(m, "%s", wname), *b = bname ? kk_w(m, "%s", bname) : NULL;
    pn_voc_conv1d p = { .batch = 1, .c_in = c_in, .t_in = t, .c_out = c_out, .kernel = k,
                        .stride = stride, .dilation = dilation, .pad_left = pad, .t_out = t_out };
    pn_vbuf *y;

    if (!w || (bname && !b) || !x) {
        s->failed = 1;
        return NULL;
    }
    y = kk_new(s, (size_t)c_out * t_out);
    if (y)
        m->ops->conv1d(&p, x, w, b, y);
    return y;
}

/* fc(s) -> [2 * channels]; returns 1 + gamma [channels], *beta = beta [channels]. */
pn_vbuf *kk_style_proj(pn_kokoro *m, kk_scratch *s, const char *fc, const pn_vbuf *style, int channels,
                       pn_vbuf **beta)
{
    const pn_vbuf *w = kk_w(m, "%s.weight", fc), *b = kk_w(m, "%s.bias", fc);
    pn_vbuf *h = kk_new(s, 2 * (size_t)channels), *gamma1 = kk_new(s, (size_t)channels);
    pn_vbuf *bt = kk_new(s, (size_t)channels);
    pn_vbuf view;

    if (!w || !b || !h || !gamma1 || !bt) {
        s->failed = 1;
        return NULL;
    }
    m->ops->linear(1, 128, 2 * channels, style, w, b, h);
    m->ops->axpbz((size_t)channels, 1.0f, h, 1.0f, NULL, gamma1);
    view.ptr = h->ptr + channels;  /* the second half: beta (backends keep views addressable) */
    view.count = (size_t)channels;
    m->ops->axpbz((size_t)channels, 1.0f, &view, 0.0f, NULL, bt);
    kk_drop(s, h);
    *beta = bt;
    return gamma1;
}

/* AdaIN1d: (1 + gamma) * IN(x) + beta, then LeakyReLU(0.2). */
static pn_vbuf *adain_leaky(pn_kokoro *m, kk_scratch *s, const char *fc, pn_vbuf *x, int c, int t,
                            const pn_vbuf *style)
{
    pn_vbuf *beta, *g1 = kk_style_proj(m, s, fc, style, c, &beta), *y = kk_new(s, (size_t)c * t);
    pn_voc_norm p = { .batch = 1, .channels = c, .t = t, .eps = 1e-5f };

    if (!g1 || !y)
        return NULL;
    m->ops->instance_norm(&p, x, g1, beta, y);
    m->ops->act(PN_VOC_ACT_LEAKY_RELU, 0.2f, (size_t)c * t, y, y);
    kk_drop(s, g1);
    kk_drop(s, beta);
    return y;
}

pn_vbuf *kk_adain_resblk1d(pn_kokoro *m, kk_scratch *s, const char *pre, pn_vbuf *x, int c_in, int c_out,
                           int t, int upsample, const pn_vbuf *style)
{
    char n1[200], n2[200], w[200], b[200];
    int t2 = upsample ? 2 * t : t;
    pn_vbuf *h, *r, *sc = x, *y;
    const float rsqrt2 = 0.70710678118654752f;

    snprintf(n1, sizeof(n1), "%s.norm1.fc", pre);
    snprintf(n2, sizeof(n2), "%s.norm2.fc", pre);
    h = adain_leaky(m, s, n1, x, c_in, t, style);
    if (upsample && h) {
        pn_voc_conv_t1d p = { .batch = 1, .c_in = c_in, .t_in = t, .c_out = c_in, .kernel = 3, .stride = 2,
                              .groups = c_in, .pad_left = 1, .t_out = 2 * t };
        pn_vbuf *pooled = kk_new(s, (size_t)c_in * t2);
        const pn_vbuf *pw = kk_w(m, "%s.pool.weight", pre), *pb = kk_w(m, "%s.pool.bias", pre);

        if (!pooled || !pw || !pb)
            return NULL;
        m->ops->conv_transpose1d(&p, h, pw, pb, pooled);
        kk_drop(s, h);
        h = pooled;
    }
    snprintf(w, sizeof(w), "%s.conv1.weight", pre);
    snprintf(b, sizeof(b), "%s.conv1.bias", pre);
    r = kk_conv1d(m, s, w, b, h, c_in, c_out, t2, 3, 1, 1, 1, t2);
    kk_drop(s, h);
    h = r ? adain_leaky(m, s, n2, r, c_out, t2, style) : NULL;
    kk_drop(s, r);
    snprintf(w, sizeof(w), "%s.conv2.weight", pre);
    snprintf(b, sizeof(b), "%s.conv2.bias", pre);
    r = kk_conv1d(m, s, w, b, h, c_out, c_out, t2, 3, 1, 1, 1, t2);
    kk_drop(s, h);
    if (!r)
        return NULL;
    if (upsample) {
        sc = kk_new(s, (size_t)c_in * t2);
        if (!sc)
            return NULL;
        m->ops->upsample_nearest(c_in, t, 2, x, sc);
    }
    if (c_in != c_out) {
        pn_vbuf *proj;

        snprintf(w, sizeof(w), "%s.conv1x1.weight", pre);
        proj = kk_conv1d(m, s, w, NULL, sc, c_in, c_out, t2, 1, 1, 1, 0, t2);
        if (sc != x)
            kk_drop(s, sc);
        sc = proj;
        if (!sc)
            return NULL;
    }
    y = kk_new(s, (size_t)c_out * t2);
    if (!y)
        return NULL;
    m->ops->axpbz((size_t)c_out * t2, rsqrt2, r, rsqrt2, sc, y);
    kk_drop(s, r);
    if (sc != x)
        kk_drop(s, sc);
    return y;
}

/* One direction: gates_x = W_ih x + (b_ih + b_hh) as a k = 1 conv, then the recurrence. */
static int lstm_dir(pn_kokoro *m, kk_scratch *s, const char *pre, const char *suffix, pn_vbuf *x, int c_in,
                    int hidden, int t, int reverse, pn_vbuf *y)
{
    const pn_vbuf *wih = kk_w(m, "%s.weight_ih_l0%s", pre, suffix), *whh = kk_w(m, "%s.weight_hh_l0%s", pre, suffix);
    const pn_vbuf *bih = kk_w(m, "%s.bias_ih_l0%s", pre, suffix), *bhh = kk_w(m, "%s.bias_hh_l0%s", pre, suffix);
    pn_vbuf *bias = kk_new(s, 4 * (size_t)hidden), *gates = kk_new(s, 4 * (size_t)hidden * t);
    pn_voc_conv1d p = { .batch = 1, .c_in = c_in, .t_in = t, .c_out = 4 * hidden, .kernel = 1, .t_out = t };

    if (!wih || !whh || !bih || !bhh || !bias || !gates)
        return -1;
    m->ops->axpbz(4 * (size_t)hidden, 1.0f, bih, 1.0f, bhh, bias);
    m->ops->conv1d(&p, x, wih, bias, gates);
    m->ops->lstm_seq(t, hidden, reverse, gates, whh, y, reverse ? hidden : 0);
    kk_drop(s, bias);
    kk_drop(s, gates);
    return 0;
}

pn_vbuf *kk_bilstm(pn_kokoro *m, kk_scratch *s, const char *pre, pn_vbuf *x, int c_in, int hidden, int t)
{
    pn_vbuf *y = kk_new(s, 2 * (size_t)hidden * t);

    if (!y || !x || lstm_dir(m, s, pre, "", x, c_in, hidden, t, 0, y) != 0 ||
        lstm_dir(m, s, pre, "_reverse", x, c_in, hidden, t, 1, y) != 0) {
        s->failed = 1;
        return NULL;
    }
    return y;
}
