/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_codec.c
 * @brief  Qwen3-TTS-12Hz codec decoder on the vocoder op table (codes -> 24 kHz), as qwen3tts_codec.h describes.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "qwen3tts_codec.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static const pn_vbuf *bias_of(const q3c_lin *l)
{
    return l->b.ptr ? &l->b : NULL;
}

/* Causal conv (stride 1): left pad (k - 1) * dilation, same length out. */
static void conv(const pn_voc_ops *ops, const pn_vbuf *x, int c_in, int t, const q3c_lin *l, int c_out, int k,
                 int dil, int groups, pn_vbuf *y)
{
    pn_voc_conv1d p = { .batch = 1, .c_in = c_in, .t_in = t, .c_out = c_out, .kernel = k, .dilation = dil,
                        .groups = groups, .pad_left = (k - 1) * dil, .t_out = t };
    ops->conv1d(&p, x, &l->w, bias_of(l), y);
}

/* Causal transposed conv: the last k - stride samples dropped, t * stride out. */
static void convt(const pn_voc_ops *ops, const pn_vbuf *x, int c_in, int t, const q3c_lin *l, int c_out, int k,
                  int s, pn_vbuf *y)
{
    pn_voc_conv_t1d p = { .batch = 1, .c_in = c_in, .t_in = t, .c_out = c_out, .kernel = k, .stride = s,
                          .t_out = t * s };
    ops->conv_transpose1d(&p, x, &l->w, bias_of(l), y);
}

static void snake(const pn_voc_ops *ops, const pn_vbuf *x, int c, int t, const q3c_snake *s, pn_vbuf *y)
{
    pn_voc_snake p = { .batch = 1, .channels = c, .t = t, .log_scale = 1, .has_beta = 1, .eps = 1e-9f };
    ops->snake(&p, x, &s->alpha, &s->beta, y);
}

int pn_q3tts_codec_upsample(const pn_q3tts_codec *c)
{
    int u = 1;
    for (int i = 0; i < Q3C_UPS; i++)
        u *= c->up_ratios[i];
    for (int i = 0; i < Q3C_BLOCKS; i++)
        u *= c->rates[i];
    return u;
}

/* Every buffer of a stage is a pn_vbuf with ptr NULL until allocated; drop() is safe on either. */
static int grab(const pn_voc_ops *ops, pn_vbuf *b, size_t count)
{
    return ops->alloc(b, count);
}

static void drop(const pn_voc_ops *ops, pn_vbuf *b)
{
    if (b->ptr)
        ops->release(b);
    b->ptr = NULL;
}

/* codes [t][16] -> x [t][vq_out] (channel-last): codebook rows summed per group, each group projected. */
static int dequant(const pn_voc_ops *ops, const pn_q3tts_codec *c, const int *codes, int t, pn_vbuf *x)
{
    int *ids = malloc(sizeof(int) * (size_t)t), rc = -1;
    pn_vbuf g = { 0 }, proj = { 0 };
    if (!ids || grab(ops, &g, (size_t)t * c->vq_dim) || grab(ops, &proj, (size_t)t * c->vq_out) ||
        grab(ops, x, (size_t)t * c->vq_out))
        goto out;
    for (int grp = 0; grp < 2; grp++) {
        int first = grp == 0 ? 0 : 1, last = grp == 0 ? 1 : Q3C_CODEBOOKS;
        for (int q = first; q < last; q++) {
            for (int f = 0; f < t; f++) {
                ids[f] = codes[f * Q3C_CODEBOOKS + q];
                if (ids[f] < 0 || ids[f] >= c->codebook_size)
                    goto out;
            }
            ops->gather_rows(t, c->vq_dim, &c->codebook[q], ids, q != first, &g);
        }
        ops->linear(t, c->vq_dim, c->vq_out, &g, &c->group_proj[grp], NULL, grp == 0 ? x : &proj);
    }
    ops->axpbz((size_t)t * c->vq_out, 1.0f, x, 1.0f, &proj, x);
    rc = 0;
out:
    free(ids);
    drop(ops, &g);
    drop(ops, &proj);
    if (rc != 0)
        drop(ops, x);
    return rc;
}

/* Causal sliding-window mask [heads][t][t]: key j is seen by query i when i - window < j <= i. */
static void fill_mask(int heads, int t, int window, float *m)
{
    for (int i = 0; i < t; i++)
        for (int j = 0; j < t; j++)
            m[(size_t)i * t + j] = j <= i && j > i - window ? 0.0f : -1e30f;
    for (int h = 1; h < heads; h++)
        memcpy(m + (size_t)h * t * t, m, sizeof(float) * (size_t)t * t);
}

/* x [t][latent] -> y [t][latent] through the pre-transformer. */
static int transformer(const pn_voc_ops *ops, const pn_q3tts_codec *c, int t, const pn_vbuf *x, pn_vbuf *y)
{
    const int d = c->hidden, qd = c->heads * c->head_dim, n = t * d;
    const size_t nm = (size_t)c->heads * t * t;
    pn_vbuf h = { 0 }, xn = { 0 }, q = { 0 }, k = { 0 }, v = { 0 }, a = { 0 }, f1 = { 0 }, f2 = { 0 }, mask = { 0 };
    float *mh = malloc(sizeof(float) * nm);
    int rc = -1;
    if (!mh || grab(ops, &h, (size_t)n) || grab(ops, &xn, (size_t)n) || grab(ops, &q, (size_t)t * qd) ||
        grab(ops, &k, (size_t)t * qd) || grab(ops, &v, (size_t)t * qd) || grab(ops, &a, (size_t)t * qd) ||
        grab(ops, &f1, (size_t)t * c->ffn) || grab(ops, &f2, (size_t)t * c->ffn) || grab(ops, &mask, nm) ||
        grab(ops, y, (size_t)t * c->latent))
        goto out;
    fill_mask(c->heads, t, c->window, mh);
    ops->upload(&mask, mh, nm);
    ops->linear(t, c->latent, d, x, &c->t_in.w, bias_of(&c->t_in), &h);
    pn_voc_attn ap = { .heads = c->heads, .t_q = t, .t_k = t, .dim = c->head_dim,
                       .scale = 1.0f / sqrtf((float)c->head_dim) };
    for (int l = 0; l < c->layers; l++) {
        const q3c_layer *L = &c->layer[l];
        ops->rms_norm(t, d, c->rms_eps, &h, &L->in_norm, &xn);
        ops->linear(t, d, qd, &xn, &L->q, NULL, &q);
        ops->linear(t, d, qd, &xn, &L->k, NULL, &k);
        ops->linear(t, d, qd, &xn, &L->v, NULL, &v);
        ops->rope_neox(t, c->heads, c->head_dim, 0, c->rope_theta, &q);
        ops->rope_neox(t, c->heads, c->head_dim, 0, c->rope_theta, &k);
        ops->attn(&ap, &q, &k, &v, &mask, &a);
        ops->linear(t, qd, d, &a, &L->o, NULL, &xn);
        ops->axpbz((size_t)n, 1.0f, &h, 1.0f, &xn, &h);
        ops->rms_norm(t, d, c->rms_eps, &h, &L->post_norm, &xn);
        ops->linear(t, d, c->ffn, &xn, &L->gate, NULL, &f1);
        ops->linear(t, d, c->ffn, &xn, &L->up, NULL, &f2);
        ops->act(PN_VOC_ACT_SILU, 0.0f, (size_t)t * c->ffn, &f1, &f1);
        ops->mul((size_t)t * c->ffn, &f1, &f2, &f1);
        ops->linear(t, c->ffn, d, &f1, &L->down, NULL, &xn);
        ops->axpbz((size_t)n, 1.0f, &h, 1.0f, &xn, &h);
    }
    ops->rms_norm(t, d, c->rms_eps, &h, &c->t_norm, &xn);
    ops->linear(t, d, c->latent, &xn, &c->t_out.w, bias_of(&c->t_out), y);
    rc = 0;
out:
    free(mh);
    pn_vbuf *all[] = { &h, &xn, &q, &k, &v, &a, &f1, &f2, &mask };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++)
        drop(ops, all[i]);
    if (rc != 0)
        drop(ops, y);
    return rc;
}

/* x [latent][t] (channel-first, released) -> x [latent][2t]: transposed conv k2 s2, then ConvNeXt (residual). */
static int upstage(const pn_voc_ops *ops, const pn_q3tts_codec *c, const q3c_upstage *u, int t, pn_vbuf *x)
{
    const int ch = c->latent, t2 = t * 2;
    pn_vbuf up = { 0 }, dw = { 0 }, cl = { 0 }, wide = { 0 };
    int rc = -1;
    if (grab(ops, &up, (size_t)ch * t2) || grab(ops, &dw, (size_t)ch * t2) || grab(ops, &cl, (size_t)ch * t2) ||
        grab(ops, &wide, (size_t)4 * ch * t2))
        goto out;
    convt(ops, x, ch, t, &u->up, ch, 2, 2, &up);
    conv(ops, &up, ch, t2, &u->dw, ch, 7, 1, ch, &dw);
    ops->transpose(1, ch, t2, &dw, &cl);
    pn_voc_norm np = { .batch = 1, .channels = ch, .t = t2, .eps = 1e-6f };
    ops->layer_norm_cl(&np, &cl, &u->ln_w, &u->ln_b, &cl);
    ops->linear(t2, ch, 4 * ch, &cl, &u->pw1.w, bias_of(&u->pw1), &wide);
    ops->act(PN_VOC_ACT_GELU_ERF, 0.0f, (size_t)4 * ch * t2, &wide, &wide);
    ops->linear(t2, 4 * ch, ch, &wide, &u->pw2.w, bias_of(&u->pw2), &cl);
    ops->transpose(1, t2, ch, &cl, &dw);
    ops->axpbz((size_t)ch * t2, 1.0f, &up, 1.0f, &dw, &up);
    rc = 0;
out:
    drop(ops, &dw);
    drop(ops, &cl);
    drop(ops, &wide);
    drop(ops, x);
    if (rc == 0)
        *x = up;
    else
        drop(ops, &up);
    return rc;
}

/* One decoder block on x [c_in][t] (released) -> x [c_in / 2][t * rate]: SnakeBeta, transposed conv, 3 residual
 * units. */
static int block(const pn_voc_ops *ops, const pn_q3tts_codec *c, int i, int c_in, int t, pn_vbuf *x)
{
    static const int dil[3] = { 1, 3, 9 };
    const q3c_block *B = &c->blk[i];
    const int r = c->rates[i], c_out = c_in / 2, t2 = t * r;
    pn_vbuf s = { 0 }, y = { 0 }, h1 = { 0 }, h2 = { 0 };
    int rc = -1;
    if (grab(ops, &s, (size_t)c_in * t))
        goto out;
    snake(ops, x, c_in, t, &B->act, &s);
    drop(ops, x);
    if (grab(ops, &y, (size_t)c_out * t2))
        goto out;
    convt(ops, &s, c_in, t, &B->up, c_out, 2 * r, r, &y);
    drop(ops, &s);
    if (grab(ops, &h1, (size_t)c_out * t2) || grab(ops, &h2, (size_t)c_out * t2))
        goto out;
    for (int u = 0; u < 3; u++) {
        const q3c_resunit *R = &B->res[u];
        snake(ops, &y, c_out, t2, &R->a1, &h1);
        conv(ops, &h1, c_out, t2, &R->c1, c_out, 7, dil[u], 1, &h2);
        snake(ops, &h2, c_out, t2, &R->a2, &h1);
        conv(ops, &h1, c_out, t2, &R->c2, c_out, 1, 1, 1, &h2);
        ops->axpbz((size_t)c_out * t2, 1.0f, &y, 1.0f, &h2, &y);
    }
    rc = 0;
out:
    drop(ops, x);
    drop(ops, &s);
    drop(ops, &h1);
    drop(ops, &h2);
    if (rc == 0)
        *x = y;
    else
        drop(ops, &y);
    return rc;
}

/* Move src into dst after transposing [rows][cols] -> [cols][rows]; src released. */
static int transpose_into(const pn_voc_ops *ops, int rows, int cols, pn_vbuf *src, pn_vbuf *dst)
{
    if (grab(ops, dst, (size_t)rows * cols)) {
        drop(ops, src);
        return -1;
    }
    ops->transpose(1, rows, cols, src, dst);
    drop(ops, src);
    return 0;
}

int pn_q3tts_codec_decode(const pn_voc_ops *ops, const pn_q3tts_codec *c, const int *codes, int t, float *pcm)
{
    pn_vbuf a = { 0 }, b = { 0 };
    int rc = -1, tt = t, ch;
    if (t < 1 || dequant(ops, c, codes, t, &a) != 0 || transpose_into(ops, t, c->vq_out, &a, &b) != 0)
        goto out;
    if (grab(ops, &a, (size_t)c->latent * t))
        goto out;
    conv(ops, &b, c->vq_out, t, &c->pre_conv, c->latent, 3, 1, 1, &a);
    drop(ops, &b);
    if (transpose_into(ops, c->latent, t, &a, &b) != 0 || transformer(ops, c, t, &b, &a) != 0)
        goto out;
    drop(ops, &b);
    if (transpose_into(ops, t, c->latent, &a, &b) != 0)
        goto out;
    for (int u = 0; u < Q3C_UPS; u++, tt *= 2)
        if (upstage(ops, c, &c->stage[u], tt, &b) != 0)
            goto out;
    if (grab(ops, &a, (size_t)c->decoder_dim * tt))
        goto out;
    conv(ops, &b, c->latent, tt, &c->dec_in, c->decoder_dim, 7, 1, 1, &a);
    drop(ops, &b);
    ch = c->decoder_dim;
    for (int i = 0; i < Q3C_BLOCKS; i++, ch /= 2) {
        if (block(ops, c, i, ch, tt, &a) != 0)
            goto out;
        tt *= c->rates[i];
    }
    if (grab(ops, &b, (size_t)ch * tt))
        goto out;
    snake(ops, &a, ch, tt, &c->final_act, &b);
    drop(ops, &a);
    if (grab(ops, &a, (size_t)tt))
        goto out;
    conv(ops, &b, ch, tt, &c->dec_out, 1, 7, 1, 1, &a);
    ops->act(PN_VOC_ACT_CLAMP, 1.0f, (size_t)tt, &a, &a);
    rc = ops->download(pcm, &a, (size_t)tt);
out:
    drop(ops, &a);
    drop(ops, &b);
    return rc;
}

int pn_q3tts_codec_decode_chunked(const pn_voc_ops *ops, const pn_q3tts_codec *c, const int *codes, int t,
                                  int chunk, int left, float *pcm)
{
    const int up = pn_q3tts_codec_upsample(c);
    float *tmp = malloc(sizeof(float) * (size_t)(chunk + left) * up);
    int rc = tmp ? 0 : -1;
    for (int start = 0; rc == 0 && start < t; start += chunk) {
        int end = start + chunk < t ? start + chunk : t;
        int ctx = start - left > 0 ? left : start;
        rc = pn_q3tts_codec_decode(ops, c, codes + (size_t)(start - ctx) * Q3C_CODEBOOKS, end - start + ctx, tmp);
        if (rc == 0)
            memcpy(pcm + (size_t)start * up, tmp + (size_t)ctx * up, sizeof(float) * (size_t)(end - start) * up);
    }
    free(tmp);
    return rc;
}
