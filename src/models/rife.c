/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife.c
 * @brief  The RIFE 4.25 IFNet forward (rife.h) over the op table: Head per image, five IFBlocks
 *         coarse to fine, warp + sigmoid blend.
 *
 * @status None
 * @issues None
 * @todo   None
 *
 * Per block i at s = scale_list[i] / scale, all at the padded size P = hp x wp unless noted:
 *   cat [28][P] = warp(img0), warp(img1), warp(f0), warp(f1), t, mask, feat, flow  (block 0: the first
 *   15 channels with the unwarped images and features); x = resize(cat, 1/s), its flow channels / s;
 *   conv0 (two stride-2 convs + LeakyReLU) -> 8 ResConv -> ConvTranspose -> PixelShuffle(2) -> 13
 *   channels at 1/s; resize back x s, flow x s. Flow is added to the previous flow (block 0: set);
 *   mask and feat replace theirs. The output is warp(img0)·σ(mask) + warp(img1)·(1 − σ(mask)).
 */

#include "rife.h"
#include "rife_arch.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

enum { CAT_CH = 28, FLOW_AT = 24, BLOCK0_IN = 15 };

struct pn_rife_net {
    const pn_rife_ops *o;
    void *be;
    const float *const *t;            /* the 158 tensors */
    int h, w, hp, wp;
    float s[PN_RIFE_BLOCKS];          /* block scale divisors */
    float *img[2], *feat[2];          /* [3][P], [4][P] */
    float *cat, *xs, *flow, *up;      /* [28][P], resized input, [4][P], [13][P] */
    float *a, *b, *tmp, *lc, *sh;     /* per-block scratch at the largest block's sizes */
    float *head_a, *head_b, *pad_in;  /* Head scratch [16][P/4] x 2, padded input [3][P] */
};

static int fail(char *err, size_t cap, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    if (err && cap)
        vsnprintf(err, cap, fmt, ap);
    va_end(ap);
    return -1;
}

/* tensor index helpers (pn_rife_expected order: Head 8, then 30 per block) */
static const float *T(const pn_rife_net *n, int i) { return n->t[i]; }
static int blk(int b) { return 8 + 30 * b; }

void pn_rife_net_free(pn_rife_net *n)
{
    if (!n)
        return;
    float *bufs[] = {n->img[0], n->img[1], n->feat[0], n->feat[1], n->cat, n->xs, n->flow, n->up, n->a,
                     n->b, n->tmp, n->lc, n->sh, n->head_a, n->head_b, n->pad_in};
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++)
        if (bufs[i])
            n->o->free_buf(n->be, bufs[i]);
    free(n);
}

pn_rife_net *pn_rife_net_new(const pn_rife_ops *ops, const float *const *tensors, int h, int w, int pad_to,
                             float scale, char *err, size_t err_cap)
{
    if (!ops || !tensors || h <= 0 || w <= 0 || pad_to <= 0 || !(scale == 1.0f || scale == 0.5f)) {
        fail(err, err_cap, "rife: bad net arguments (%dx%d, pad %d, scale %g)", h, w, pad_to, (double)scale);
        return NULL;
    }
    for (int i = 0; i < PN_RIFE_TENSORS; i++)
        if (!tensors[i]) {
            fail(err, err_cap, "rife: tensor %d missing", i);
            return NULL;
        }
    pn_rife_net *n = calloc(1, sizeof(*n));
    if (!n) {
        fail(err, err_cap, "rife: out of memory");
        return NULL;
    }
    n->o = ops, n->be = ops->backend, n->t = tensors, n->h = h, n->w = w;
    int pad = scale < 1.0f ? (int)(pad_to / scale) : pad_to;
    n->hp = (h + pad - 1) / pad * pad, n->wp = (w + pad - 1) / pad * pad;
    size_t P = (size_t)n->hp * n->wp, xs = 0, a = 0, b = 0, lc = 0, sh = 0;
    for (int i = 0; i < PN_RIFE_BLOCKS; i++) {
        n->s[i] = (float)pn_rife_scale_list[i] / scale;
        size_t ps = P / (size_t)(n->s[i] * n->s[i]), c = (size_t)pn_rife_block_channels[i];
        if (n->s[i] > 1.0f && CAT_CH * ps > xs)
            xs = CAT_CH * ps;
        if (c / 2 * ps / 4 > a)
            a = c / 2 * ps / 4;
        if (c * ps / 16 > b)
            b = c * ps / 16;
        if (4 * PN_RIFE_OUT_CH * ps / 4 > lc)
            lc = 4 * PN_RIFE_OUT_CH * ps / 4;
        if (PN_RIFE_OUT_CH * ps > sh)
            sh = PN_RIFE_OUT_CH * ps;
    }
    int ok = 1;
#define ALLOC(f, cnt) ok = ok && ((f) = ops->alloc(n->be, (cnt))) != NULL
    for (int s = 0; s < 2; s++) {
        ALLOC(n->img[s], 3 * P);
        ALLOC(n->feat[s], PN_RIFE_HEAD_CH * P);
    }
    ALLOC(n->cat, CAT_CH * P);
    if (xs)
        ALLOC(n->xs, xs);
    ALLOC(n->flow, 4 * P);
    ALLOC(n->up, PN_RIFE_OUT_CH * P);
    ALLOC(n->a, a);
    ALLOC(n->b, b);
    ALLOC(n->tmp, b);
    ALLOC(n->lc, lc);
    ALLOC(n->sh, sh);
    ALLOC(n->head_a, 16 * P / 4);
    ALLOC(n->head_b, 16 * P / 4);
    ALLOC(n->pad_in, 3 * P);
#undef ALLOC
    if (!ok) {
        fail(err, err_cap, "rife: out of backend memory for %dx%d", n->hp, n->wp);
        pn_rife_net_free(n);
        return NULL;
    }
    return n;
}

void pn_rife_net_padded(const pn_rife_net *n, int *hp, int *wp)
{
    *hp = n->hp;
    *wp = n->wp;
}

/* Head: cnn0 (s2) -> leaky -> cnn1 -> leaky -> cnn2 -> leaky -> cnn3 (ConvTranspose, no activation) */
int pn_rife_net_set_image(pn_rife_net *n, int slot, const float *rgb)
{
    if (!n || !rgb || slot < 0 || slot > 1)
        return -1;
    const pn_rife_ops *o = n->o;
    int hp = n->hp, wp = n->wp;
    if (o->pad(n->be, n->img[slot], rgb, 3, n->h, n->w, hp, wp))
        return -1;
    pn_rife_conv c0 = {3, hp, wp, 16, 2, 1}, c1 = {16, hp / 2, wp / 2, 16, 1, 1};
    pn_rife_convt c3 = {16, hp / 2, wp / 2, PN_RIFE_HEAD_CH};
    return o->conv3x3(n->be, &c0, n->head_a, n->img[slot], T(n, 0), T(n, 1)) ||
           o->conv3x3(n->be, &c1, n->head_b, n->head_a, T(n, 2), T(n, 3)) ||
           o->conv3x3(n->be, &c1, n->head_a, n->head_b, T(n, 4), T(n, 5)) ||
           o->convt4x4s2(n->be, &c3, n->feat[slot], n->head_a, T(n, 6), T(n, 7)) ? -1 : 0;
}

void pn_rife_net_shift(pn_rife_net *n)
{
    float *i0 = n->img[0], *f0 = n->feat[0];
    n->img[0] = n->img[1], n->feat[0] = n->feat[1];
    n->img[1] = i0, n->feat[1] = f0;
}

/* One IFBlock on n->cat (n_in channels, flow at FLOW_AT when n_in == 28) -> n->up [13][P] at full size. */
static int block(pn_rife_net *n, int i, int n_in)
{
    const pn_rife_ops *o = n->o;
    void *be = n->be;
    float s = n->s[i];
    int hp = n->hp, wp = n->wp, hs = (int)(hp / s), ws = (int)(wp / s), c = pn_rife_block_channels[i], k = blk(i);
    size_t P = (size_t)hp * wp, Ps = (size_t)hs * ws;
    const float *x = n->cat;
    if (s > 1.0f) {
        int plain = n_in == CAT_CH ? FLOW_AT : n_in;
        if (o->resize(be, n->xs, n->cat, plain, hp, wp, hs, ws, 1.0f))
            return -1;
        if (n_in == CAT_CH && o->resize(be, n->xs + FLOW_AT * Ps, n->cat + FLOW_AT * P, 4, hp, wp, hs, ws, 1.0f / s))
            return -1;
        x = n->xs;
    }
    pn_rife_conv c0 = {n_in, hs, ws, c / 2, 2, 1}, c1 = {c / 2, hs / 2, ws / 2, c, 2, 1};
    pn_rife_conv cr = {c, hs / 4, ws / 4, c, 1, 0};
    if (o->conv3x3(be, &c0, n->a, x, T(n, k), T(n, k + 1)) || o->conv3x3(be, &c1, n->b, n->a, T(n, k + 2), T(n, k + 3)))
        return -1;
    int q = (hs / 4) * (ws / 4);
    for (int r = 0; r < PN_RIFE_RESCONVS; r++) {
        int at = k + 4 + 3 * r;
        if (o->conv3x3(be, &cr, n->tmp, n->b, T(n, at), T(n, at + 1)) ||
            o->resconv(be, n->b, n->tmp, n->b, T(n, at + 2), c, q))
            return -1;
    }
    pn_rife_convt ct = {c, hs / 4, ws / 4, 4 * PN_RIFE_OUT_CH};
    if (o->convt4x4s2(be, &ct, n->lc, n->b, T(n, k + 28), T(n, k + 29)) ||
        o->pixel_shuffle2(be, n->sh, n->lc, PN_RIFE_OUT_CH, hs / 2, ws / 2))
        return -1;
    if (s > 1.0f)
        return o->resize(be, n->up, n->sh, 4, hs, ws, hp, wp, s) ||
               o->resize(be, n->up + 4 * P, n->sh + 4 * Ps, PN_RIFE_OUT_CH - 4, hs, ws, hp, wp, 1.0f) ? -1 : 0;
    return o->copy(be, n->up, n->sh, PN_RIFE_OUT_CH * P);
}

/* cat channels 0-5: the images warped by the current flow (img0 by flow 0-1, img1 by flow 2-3) */
static int warp_images(pn_rife_net *n)
{
    size_t P = (size_t)n->hp * n->wp;
    return n->o->warp(n->be, n->cat, n->img[0], n->flow, 3, n->hp, n->wp) ||
           n->o->warp(n->be, n->cat + 3 * P, n->img[1], n->flow + 2 * P, 3, n->hp, n->wp) ? -1 : 0;
}

int pn_rife_net_interp(pn_rife_net *n, float t, float *out, pn_rife_stage_fn stage, void *user)
{
    if (!n || !out || !(t > 0.0f && t < 1.0f))
        return -1;
    const pn_rife_ops *o = n->o;
    void *be = n->be;
    int hp = n->hp, wp = n->wp;
    size_t P = (size_t)hp * wp;
    float *cat = n->cat;
    /* block 0: img0, img1, f0, f1, t */
    if (o->copy(be, cat, n->img[0], 3 * P) || o->copy(be, cat + 3 * P, n->img[1], 3 * P) ||
        o->copy(be, cat + 6 * P, n->feat[0], 4 * P) || o->copy(be, cat + 10 * P, n->feat[1], 4 * P) ||
        o->fill(be, cat + 14 * P, t, P))
        return -1;
    for (int i = 0; i < PN_RIFE_BLOCKS; i++) {
        if (i > 0) {
            /* warped features, mask, feat and flow behind the warped images (t stays in channel 14) */
            if (o->warp(be, cat + 6 * P, n->feat[0], n->flow, 4, hp, wp) ||
                o->warp(be, cat + 10 * P, n->feat[1], n->flow + 2 * P, 4, hp, wp) ||
                o->copy(be, cat + 15 * P, n->up + 4 * P, 9 * P) || o->copy(be, cat + FLOW_AT * P, n->flow, 4 * P))
                return -1;
        }
        if (block(n, i, i == 0 ? BLOCK0_IN : CAT_CH))
            return -1;
        if (i == 0 ? o->copy(be, n->flow, n->up, 4 * P) : o->axpy(be, n->flow, n->up, 1.0f, 4 * P))
            return -1;
        if (stage)
            stage(i, n->flow, n->up + 4 * P, hp, wp, user);
        if (warp_images(n))
            return -1;
    }
    /* out = crop(blend(warped img0, warped img1, mask)) */
    float *bl = n->up + 5 * P;  /* feat channels (8P) are no longer needed */
    if (o->blend(be, bl, cat, cat + 3 * P, n->up + 4 * P, 3, (int)P))
        return -1;
    return o->crop(be, out, bl, 3, n->h, n->w, hp, wp);
}
