/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_vae.c
 * @brief  ACE-Step Oobleck VAE (see acestep_vae.h): GGUF load with shape checks, the decoder chain on the vocoder
 *         ops and its overlap-discard tiling; the encoder (audio -> latent mean) and the reference's tiled encode.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "acestep_vae.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/pn_log.h"

static int load_encoder(pn_ace_vae *v, pn_gguf_file *f, int dc, const int32_t *m, const int32_t *s, int n);
static void free_encoder(pn_ace_vae *v);

static float bf16f(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* Tensor `name` (GGUF dims d0, d1, d2; 0 = absent) into a new backend buffer as f32. 0 or -1. */
static int load(const pn_ace_vae *v, pn_gguf_file *f, const char *name, uint64_t d0, uint64_t d1, uint64_t d2,
                pn_vbuf *out)
{
    const pn_gguf_tensor_info *ti = pn_gguf_find_tensor(f, name);
    const uint64_t want[3] = { d0, d1, d2 };
    size_t n = 1;
    if (!ti) {
        pn_logf("acestep vae: missing tensor %s\n", name);
        return -1;
    }
    for (uint32_t i = 0; i < ti->n_dims; i++)
        n *= (size_t)ti->dims[i];
    for (int i = 0; i < 3; i++)
        if ((i < (int)ti->n_dims ? ti->dims[i] : 1) != (want[i] ? want[i] : 1)) {
            pn_logf("acestep vae: %s has the wrong shape (dim %d)\n", name, i);
            return -1;
        }
    if (ti->n_dims > 3 || (ti->type != GGUF_QUANT_F32 && ti->type != GGUF_QUANT_BF16)) {
        pn_logf("acestep vae: %s has an unexpected type %d\n", name, (int)ti->type);
        return -1;
    }
    const void *d = pn_gguf_tensor_data(f, name);
    float *h = malloc(n * sizeof(float));
    if (!d || !h) {
        free(h);
        return -1;
    }
    for (size_t i = 0; i < n; i++)
        h[i] = ti->type == GGUF_QUANT_BF16 ? bf16f(((const uint16_t *)d)[i]) : ((const float *)d)[i];
    int rc = v->ops->alloc(out, n) || v->ops->upload(out, h, n);
    free(h);
    return rc ? -1 : 0;
}

/* Snake alpha / beta of `prefix` ([1, C, 1] in HF). */
static int snake_params(const pn_ace_vae *v, pn_gguf_file *f, const char *prefix, int c, pn_vbuf *a, pn_vbuf *b)
{
    char n[128];
    if (snprintf(n, sizeof(n), "%s.alpha", prefix) >= (int)sizeof(n))
        return -1;   /* a cut name would load another tensor */
    if (load(v, f, n, 1, (uint64_t)c, 1, a))
        return -1;
    if (snprintf(n, sizeof(n), "%s.beta", prefix) >= (int)sizeof(n))
        return -1;
    return load(v, f, n, 1, (uint64_t)c, 1, b);
}

/* A conv `prefix` with weight [c_out][c_in][k] and bias [c_out] (bias NULL: none). */
static int conv(const pn_ace_vae *v, pn_gguf_file *f, const char *prefix, int c_out, int c_in, int k, pn_vbuf *w,
                pn_vbuf *bias)
{
    char n[128];
    if (snprintf(n, sizeof(n), "%s.weight", prefix) >= (int)sizeof(n))
        return -1;   /* a cut name would load another tensor */
    if (load(v, f, n, (uint64_t)k, (uint64_t)c_in, (uint64_t)c_out, w))
        return -1;
    if (!bias)
        return 0;
    if (snprintf(n, sizeof(n), "%s.bias", prefix) >= (int)sizeof(n))
        return -1;
    return load(v, f, n, (uint64_t)c_out, 0, 0, bias);
}

/* The three dilated residual units `<p>.res_unit{1,2,3}` at C channels (decoder and encoder alike). */
static int load_res(const pn_ace_vae *v, pn_gguf_file *f, const char *p, int C, pn_ace_vae_res *res)
{
    char q[128];
    const int dil[3] = { 1, 3, 9 };
    for (int r = 0; r < 3; r++) {
        pn_ace_vae_res *u = &res[r];
        u->dilation = dil[r];
        snprintf(q, sizeof(q), "%s.res_unit%d.snake1", p, r + 1);
        if (snake_params(v, f, q, C, &u->a1, &u->b1))
            return -1;
        snprintf(q, sizeof(q), "%s.res_unit%d.conv1", p, r + 1);
        if (conv(v, f, q, C, C, 7, &u->w1, &u->c1))
            return -1;
        snprintf(q, sizeof(q), "%s.res_unit%d.snake2", p, r + 1);
        if (snake_params(v, f, q, C, &u->a2, &u->b2))
            return -1;
        snprintf(q, sizeof(q), "%s.res_unit%d.conv2", p, r + 1);
        if (conv(v, f, q, C, C, 1, &u->w2, &u->c2))
            return -1;
    }
    return 0;
}

static int load_block(pn_ace_vae *v, pn_gguf_file *f, int i)
{
    pn_ace_vae_block *b = &v->blk[i];
    char p[96], q[128];
    snprintf(p, sizeof(p), "decoder.block.%d", i);
    snprintf(q, sizeof(q), "%s.snake1", p);
    if (snake_params(v, f, q, b->c_in, &b->alpha, &b->beta))
        return -1;
    /* ConvTranspose1d weight [c_in][c_out][2s] */
    snprintf(q, sizeof(q), "%s.conv_t1.weight", p);
    if (load(v, f, q, 2 * (uint64_t)b->stride, (uint64_t)b->c_out, (uint64_t)b->c_in, &b->w))
        return -1;
    snprintf(q, sizeof(q), "%s.conv_t1.bias", p);
    if (load(v, f, q, (uint64_t)b->c_out, 0, 0, &b->bias))
        return -1;
    return load_res(v, f, p, b->c_out, b->res);
}

int pn_ace_vae_load(pn_ace_vae *v, pn_gguf_file *f, const pn_voc_ops *ops)
{
    memset(v, 0, sizeof(*v));
    v->ops = ops;
    const char *arch = pn_gguf_get_str(f, "general.architecture");
    pn_gguf_arr *mult = pn_gguf_get_arr(f, "oobleck.channel_multiples");
    pn_gguf_arr *ratio = pn_gguf_get_arr(f, "oobleck.downsampling_ratios");
    const int dc = (int)pn_gguf_get_u32(f, "oobleck.decoder_channels", 0);
    v->latent_ch = (int)pn_gguf_get_u32(f, "oobleck.decoder_input_channels", 0);
    v->audio_ch = (int)pn_gguf_get_u32(f, "oobleck.audio_channels", 0);
    if (!arch || strcmp(arch, "oobleck-vae") != 0 || !mult || !ratio || mult->elem_type != GGUF_TYPE_INT32 ||
        ratio->elem_type != GGUF_TYPE_INT32 || mult->n != ratio->n || mult->n < 1 ||
        mult->n > PN_ACE_VAE_MAX_BLOCKS || dc <= 0 || v->latent_ch <= 0 || v->audio_ch <= 0) {
        pn_logf("acestep vae: not an oobleck-vae GGUF or bad oobleck.* keys\n");
        return -1;
    }
    /* decoder: channels dc * [1, m...] reversed, strides reversed (diffusers OobleckDecoder) */
    const int32_t *m = (const int32_t *)mult->data, *s = (const int32_t *)ratio->data;
    const int n = (int)mult->n;
    v->n_blocks = n;
    v->hop = 1;
    v->max_ch = dc * m[n - 1];
    for (int i = 0; i < n; i++) {
        pn_ace_vae_block *b = &v->blk[i];
        b->c_in = dc * m[n - 1 - i];
        b->c_out = dc * (i == n - 1 ? 1 : m[n - 2 - i]);
        b->stride = s[n - 1 - i];
        if (b->stride <= 0 || b->stride % 2) {
            pn_logf("acestep vae: stride %d (odd strides are not supported)\n", b->stride);
            return -1;
        }
        v->hop *= b->stride;
    }
    if (conv(v, f, "decoder.conv1", v->blk[0].c_in, v->latent_ch, 7, &v->w1, &v->b1))
        goto fail;
    for (int i = 0; i < n; i++)
        if (load_block(v, f, i))
            goto fail;
    if (snake_params(v, f, "decoder.snake1", dc, &v->alpha, &v->beta) ||
        conv(v, f, "decoder.conv2", v->audio_ch, dc, 7, &v->w2, NULL))
        goto fail;
    if (pn_gguf_find_tensor(f, "encoder.conv1.weight") && load_encoder(v, f, dc, m, s, n))
        goto fail;
    if (pn_gguf_get_u32(f, "oobleck.hop_length", (uint32_t)v->hop) != (uint32_t)v->hop) {
        pn_logf("acestep vae: oobleck.hop_length disagrees with the strides (%d)\n", v->hop);
        goto fail;
    }
    return 0;
fail:
    pn_ace_vae_free(v);
    return -1;
}

void pn_ace_vae_free(pn_ace_vae *v)
{
    const pn_voc_ops *o = v->ops;
    if (!o)
        return;
    pn_vbuf *top[] = { &v->w1, &v->b1, &v->alpha, &v->beta, &v->w2 };
    for (size_t i = 0; i < sizeof(top) / sizeof(top[0]); i++)
        o->release(top[i]);
    for (int i = 0; i < PN_ACE_VAE_MAX_BLOCKS; i++) {
        pn_ace_vae_block *b = &v->blk[i];
        o->release(&b->alpha), o->release(&b->beta), o->release(&b->w), o->release(&b->bias);
        for (int r = 0; r < 3; r++) {
            pn_ace_vae_res *u = &b->res[r];
            pn_vbuf *all[] = { &u->a1, &u->b1, &u->w1, &u->c1, &u->a2, &u->b2, &u->w2, &u->c2 };
            for (size_t k = 0; k < 8; k++)
                o->release(all[k]);
        }
    }
    free_encoder(v);
    memset(v, 0, sizeof(*v));
}

int pn_ace_vae_reach(const pn_ace_vae *v)
{
    double reach = 3.0, rate = 1.0;  /* conv1: +-3 latent frames */
    for (int i = 0; i < v->n_blocks; i++) {
        reach += 1.0 / rate;          /* transposed conv: one input sample each side */
        rate *= v->blk[i].stride;
        reach += 3.0 * (1 + 3 + 9) / rate;
    }
    return (int)ceil(reach + 3.0 / rate);
}

static void snake(const pn_ace_vae *v, int c, int t, const pn_vbuf *a, const pn_vbuf *b, const pn_vbuf *x, pn_vbuf *y)
{
    const pn_voc_snake p = { 1, c, t, 1, 1, 1e-9f };
    v->ops->snake(&p, x, a, b, y);
}

static void conv1d(const pn_ace_vae *v, int c_in, int c_out, int t, int k, int dil, const pn_vbuf *w,
                   const pn_vbuf *bias, const pn_vbuf *x, pn_vbuf *y)
{
    const pn_voc_conv1d p = { 1, c_in, t, c_out, k, 1, dil, 1, (k - 1) / 2 * dil, t };
    v->ops->conv1d(&p, x, w, bias, y);
}

int pn_ace_vae_decode(const pn_ace_vae *v, const float *latent, int T, float *audio)
{
    const pn_voc_ops *o = v->ops;
    if (T <= 0)
        return -1;
    /* the largest activation: channels x samples over the stages */
    size_t cap = (size_t)v->blk[0].c_in * T, t = (size_t)T;
    for (int i = 0; i < v->n_blocks; i++) {
        t *= (size_t)v->blk[i].stride;
        if ((size_t)v->blk[i].c_out * t > cap)
            cap = (size_t)v->blk[i].c_out * t;
    }
    float *in = malloc(sizeof(float) * (size_t)v->latent_ch * T);
    pn_vbuf x = { 0 }, y = { 0 }, z = { 0 }, lat = { 0 };
    int rc = !in || o->alloc(&x, cap) || o->alloc(&y, cap) || o->alloc(&z, cap) ||
             o->alloc(&lat, (size_t)v->latent_ch * T);
    if (!rc) {
        for (int c = 0; c < v->latent_ch; c++)  /* [T][C] -> channel-first [C][T] */
            for (int i = 0; i < T; i++)
                in[(size_t)c * T + i] = latent[(size_t)i * v->latent_ch + c];
        rc = o->upload(&lat, in, (size_t)v->latent_ch * T);
    }
    if (!rc) {
        int len = T, ch = v->blk[0].c_in;
        conv1d(v, v->latent_ch, ch, len, 7, 1, &v->w1, &v->b1, &lat, &x);
        for (int i = 0; i < v->n_blocks; i++) {
            const pn_ace_vae_block *b = &v->blk[i];
            snake(v, ch, len, &b->alpha, &b->beta, &x, &y);
            const pn_voc_conv_t1d ct = { 1, b->c_in, len, b->c_out, 2 * b->stride, b->stride, 1, b->stride / 2,
                                         len * b->stride };
            o->conv_transpose1d(&ct, &y, &b->w, &b->bias, &x);
            len *= b->stride;
            ch = b->c_out;
            for (int r = 0; r < 3; r++) {
                const pn_ace_vae_res *u = &b->res[r];
                snake(v, ch, len, &u->a1, &u->b1, &x, &y);
                conv1d(v, ch, ch, len, 7, u->dilation, &u->w1, &u->c1, &y, &z);
                snake(v, ch, len, &u->a2, &u->b2, &z, &z);
                conv1d(v, ch, ch, len, 1, 1, &u->w2, &u->c2, &z, &y);
                o->axpbz((size_t)ch * len, 1.0f, &x, 1.0f, &y, &x);
            }
        }
        snake(v, ch, len, &v->alpha, &v->beta, &x, &y);
        conv1d(v, ch, v->audio_ch, len, 7, 1, &v->w2, NULL, &y, &z);
        rc = o->download(audio, &z, (size_t)v->audio_ch * len);
    }
    free(in);
    o->release(&x), o->release(&y), o->release(&z), o->release(&lat);
    return rc ? -1 : 0;
}

int pn_ace_vae_decode_tiled(const pn_ace_vae *v, const float *latent, int T, int chunk, int overlap, float *audio,
                            int (*cancel)(void *), void *user)
{
    while (chunk - 2 * overlap <= 0 && overlap > 0)
        overlap /= 2;
    if (T <= chunk || chunk <= 0)
        return pn_ace_vae_decode(v, latent, T, audio);
    const int stride = chunk - 2 * overlap, hop = v->hop;
    const size_t total = (size_t)T * hop;
    float *tile = malloc(sizeof(float) * (size_t)v->audio_ch * (stride + 2 * overlap) * hop);
    if (!tile)
        return -1;
    int rc = 0;
    for (int core = 0; core < T && !rc; core += stride) {
        if (cancel && cancel(user)) {
            rc = -2;
            break;
        }
        const int core_end = core + stride < T ? core + stride : T;
        const int w0 = core - overlap > 0 ? core - overlap : 0;
        const int w1 = core_end + overlap < T ? core_end + overlap : T;
        const size_t wlen = (size_t)(w1 - w0) * hop, keep0 = (size_t)(core - w0) * hop;
        const size_t keep = (size_t)(core_end - core) * hop;
        if ((rc = pn_ace_vae_decode(v, latent + (size_t)w0 * v->latent_ch, w1 - w0, tile)))
            break;
        for (int c = 0; c < v->audio_ch; c++)
            memcpy(audio + c * total + (size_t)core * hop, tile + c * wlen + keep0, keep * sizeof(float));
    }
    free(tile);
    return rc;
}

/* ---- encoder (audio -> latents) --------------------------------------------------------------------------- */

/* `encoder.*` with channels dc * [1, m...] and the strides in order (diffusers OobleckEncoder). 0 or -1. */
static int load_encoder(pn_ace_vae *v, pn_gguf_file *f, int dc, const int32_t *m, const int32_t *s, int n)
{
    pn_ace_vae_enc *e = &v->enc;
    char p[96], q[128];
    if (conv(v, f, "encoder.conv1", dc, v->audio_ch, 7, &e->w1, &e->b1))
        return -1;
    for (int i = 0; i < n; i++) {
        pn_ace_vae_eblock *b = &e->blk[i];
        b->c_in = dc * (i == 0 ? 1 : m[i - 1]);
        b->c_out = dc * m[i];
        b->stride = s[i];
        snprintf(p, sizeof(p), "encoder.block.%d", i);
        if (load_res(v, f, p, b->c_in, b->res))
            return -1;
        snprintf(q, sizeof(q), "%s.snake1", p);
        if (snake_params(v, f, q, b->c_in, &b->alpha, &b->beta))
            return -1;
        snprintf(q, sizeof(q), "%s.conv1", p);
        if (conv(v, f, q, b->c_out, b->c_in, 2 * b->stride, &b->w, &b->bias))
            return -1;
    }
    const int top = dc * m[n - 1];
    if (snake_params(v, f, "encoder.snake1", top, &e->alpha, &e->beta) ||
        conv(v, f, "encoder.conv2", 2 * v->latent_ch, top, 3, &e->w2, &e->b2))
        return -1;
    e->loaded = 1;
    return 0;
}

static void free_encoder(pn_ace_vae *v)
{
    const pn_voc_ops *o = v->ops;
    pn_ace_vae_enc *e = &v->enc;
    pn_vbuf *top[] = { &e->w1, &e->b1, &e->alpha, &e->beta, &e->w2, &e->b2 };
    for (size_t i = 0; i < sizeof(top) / sizeof(top[0]); i++)
        o->release(top[i]);
    for (int i = 0; i < PN_ACE_VAE_MAX_BLOCKS; i++) {
        pn_ace_vae_eblock *b = &e->blk[i];
        o->release(&b->alpha), o->release(&b->beta), o->release(&b->w), o->release(&b->bias);
        for (int r = 0; r < 3; r++) {
            pn_ace_vae_res *u = &b->res[r];
            pn_vbuf *all[] = { &u->a1, &u->b1, &u->w1, &u->c1, &u->a2, &u->b2, &u->w2, &u->c2 };
            for (size_t k = 0; k < 8; k++)
                o->release(all[k]);
        }
    }
}

/* Output length of a Conv1d with kernel k, stride s, padding p (PyTorch). */
static int conv_out(int len, int k, int s, int p) { return len + 2 * p < k ? 0 : (len + 2 * p - k) / s + 1; }

int pn_ace_vae_encode(const pn_ace_vae *v, const float *audio, int n, float *latent)
{
    const pn_voc_ops *o = v->ops;
    const pn_ace_vae_enc *e = &v->enc;
    if (!e->loaded || n <= 0)
        return -1;
    size_t cap = (size_t)v->audio_ch * n;
    int len = n;
    for (int i = 0; i < v->n_blocks; i++) {  /* the widest activation over the stages */
        const pn_ace_vae_eblock *b = &e->blk[i];
        if ((size_t)b->c_in * len > cap)
            cap = (size_t)b->c_in * len;
        len = conv_out(len, 2 * b->stride, b->stride, (b->stride + 1) / 2);
        if ((size_t)b->c_out * len > cap)
            cap = (size_t)b->c_out * len;
    }
    const int T = len;
    if (T <= 0)
        return -1;
    if ((size_t)2 * v->latent_ch * T > cap)
        cap = (size_t)2 * v->latent_ch * T;
    pn_vbuf x = { 0 }, y = { 0 }, z = { 0 };
    float *out = malloc(sizeof(float) * 2 * (size_t)v->latent_ch * T);
    int rc = !out || o->alloc(&x, cap) || o->alloc(&y, cap) || o->alloc(&z, cap) ||
             o->upload(&z, audio, (size_t)v->audio_ch * n);
    if (!rc) {
        int ch = e->blk[0].c_in;
        len = n;
        conv1d(v, v->audio_ch, ch, len, 7, 1, &e->w1, &e->b1, &z, &x);
        for (int i = 0; i < v->n_blocks; i++) {
            const pn_ace_vae_eblock *b = &e->blk[i];
            for (int r = 0; r < 3; r++) {
                const pn_ace_vae_res *u = &b->res[r];
                snake(v, ch, len, &u->a1, &u->b1, &x, &y);
                conv1d(v, ch, ch, len, 7, u->dilation, &u->w1, &u->c1, &y, &z);
                snake(v, ch, len, &u->a2, &u->b2, &z, &z);
                conv1d(v, ch, ch, len, 1, 1, &u->w2, &u->c2, &z, &y);
                o->axpbz((size_t)ch * len, 1.0f, &x, 1.0f, &y, &x);
            }
            snake(v, ch, len, &b->alpha, &b->beta, &x, &y);
            const int pad = (b->stride + 1) / 2, k = 2 * b->stride, lo = conv_out(len, k, b->stride, pad);
            const pn_voc_conv1d p = { 1, ch, len, b->c_out, k, b->stride, 1, 1, pad, lo };
            o->conv1d(&p, &y, &b->w, &b->bias, &x);
            len = lo;
            ch = b->c_out;
        }
        snake(v, ch, len, &e->alpha, &e->beta, &x, &y);
        conv1d(v, ch, 2 * v->latent_ch, len, 3, 1, &e->w2, &e->b2, &y, &z);
        rc = o->download(out, &z, (size_t)2 * v->latent_ch * len);
    }
    for (int t = 0; !rc && t < T; t++)  /* channel-first mean [C][T] -> time-major [T][C] */
        for (int c = 0; c < v->latent_ch; c++)
            latent[(size_t)t * v->latent_ch + c] = out[(size_t)c * T + t];
    free(out);
    o->release(&x), o->release(&y), o->release(&z);
    return rc ? -1 : T;
}

int pn_ace_vae_encode_tiled(const pn_ace_vae *v, const float *audio, int n, int chunk, int overlap, float *latent,
                            int (*cancel)(void *), void *user)
{
    const int hop = v->hop;
    int a_chunk = chunk * hop, a_ov = overlap * hop;
    while (a_chunk - 2 * a_ov <= 0 && a_ov > 0)
        a_ov /= 2;
    if (n <= a_chunk || chunk <= 0)
        return pn_ace_vae_encode(v, audio, n, latent);
    const int stride = a_chunk - 2 * a_ov, max_win = stride + 2 * a_ov;
    float *win = malloc(sizeof(float) * (size_t)v->audio_ch * max_win);
    float *lat = malloc(sizeof(float) * (size_t)v->latent_ch * (max_win / hop + 2));
    int pos = 0, rc = win && lat ? 0 : -1;
    double per_sample = 0;
    for (int i = 0; !rc && i * stride < n; i++) {
        if (cancel && cancel(user)) {
            rc = -2;
            break;
        }
        const int core = i * stride, core_end = core + stride < n ? core + stride : n;
        const int w0 = core - a_ov > 0 ? core - a_ov : 0, w1 = core_end + a_ov < n ? core_end + a_ov : n;
        const int wl = w1 - w0;
        for (int c = 0; c < v->audio_ch; c++)
            memcpy(win + (size_t)c * wl, audio + (size_t)c * n + w0, sizeof(float) * (size_t)wl);
        const int tt = pn_ace_vae_encode(v, win, wl, lat);
        if (tt < 0) {
            rc = -1;
            break;
        }
        if (i == 0)
            per_sample = (double)tt / wl;  /* the reference reads the rate off the first window */
        const int trim0 = (int)lroundf((float)(core - w0) * (float)per_sample);
        const int trim1 = (int)lroundf((float)(w1 - core_end) * (float)per_sample);
        const int keep = (trim1 > 0 ? tt - trim1 : tt) - trim0;
        if (keep > 0) {
            memcpy(latent + (size_t)pos * v->latent_ch, lat + (size_t)trim0 * v->latent_ch,
                   sizeof(float) * (size_t)keep * v->latent_ch);
            pos += keep;
        }
    }
    free(win);
    free(lat);
    return rc ? rc : pos;
}
