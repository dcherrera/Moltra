/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_encoder.c
 * @brief  The Qwen3-ASR audio tower in reference order, on the op table only: mel -> 100-frame chunks (tail zero
 *         padded) -> 3 x (conv 3x3 s2 + GELU) -> conv_out -> per-chunk sinusoid positions -> the valid tokens of
 *         each chunk -> 24 pre-LN layers with bidirectional attention inside windows of 8 chunks' tokens -> ln_post
 *         -> proj1 + GELU -> proj2.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <stdlib.h>
#include <string.h>

#include "qwen3_asr.h"

/* Python floor division for the reference length formula. */
static int floor_div(int a, int b)
{
    int q = a / b;
    return (a % b != 0 && (a < 0) != (b < 0)) ? q - 1 : q;
}

int pn_asr_encoder_tokens(int n_frames)
{
    int leave = n_frames % 100, feat = floor_div(leave - 1, 2) + 1;
    return floor_div(floor_div(feat - 1, 2) + 1 - 1, 2) + 1 + (n_frames / 100) * PN_ASR_CHUNK_TOKENS;
}

typedef struct {
    const pn_asr_ops *ops;
    pn_asr_buf bufs[8];
    int n;
} buf_set;

static pn_asr_buf *take(buf_set *s, size_t n)
{
    pn_asr_buf *b = &s->bufs[s->n];
    if (s->ops->alloc(s->ops->ctx, b, n) != 0)
        return NULL;
    s->n++;
    return b;
}

static void release_all(buf_set *s)
{
    for (int i = 0; i < s->n; i++)
        s->ops->release(s->ops->ctx, &s->bufs[i]);
    s->n = 0;
}

/* Stem on chunks [c0, c0 + n_chunks): mel [n_mels][n_frames] -> xh [n_chunks * 13][d] on the host (every chunk's
 * 13 tokens, before positions). */
static int stem(const pn_asr_ops *ops, const pn_asr_hparams *hp, const pn_asr_encoder_weights *w, const float *mel,
                int n_frames, int c0, int n_chunks, float *xh)
{
    int cf = hp->chunk_frames, nm = hp->n_mels, ch = hp->conv_ch;
    int h1 = (nm + 1) / 2, w1 = (cf + 1) / 2, h2 = (h1 + 1) / 2, w2 = (w1 + 1) / 2, h3 = (h2 + 1) / 2, w3 = (w2 + 1) / 2;
    float *in = calloc((size_t)n_chunks * (size_t)nm * (size_t)cf, sizeof(float));
    buf_set s = { ops, { { 0 } }, 0 };
    int rc = -1;
    if (!in)
        return -1;
    for (int c = 0; c < n_chunks; c++)   /* [chunk][1][mel][time], the tail chunk zero padded */
        for (int m = 0; m < nm; m++)
            for (int t = 0; t < cf && (c0 + c) * cf + t < n_frames; t++)
                in[((size_t)c * (size_t)nm + (size_t)m) * (size_t)cf + (size_t)t] =
                    mel[(size_t)m * (size_t)n_frames + (size_t)((c0 + c) * cf + t)];
    pn_asr_buf *a = take(&s, (size_t)n_chunks * (size_t)nm * (size_t)cf), *b1 = take(&s, (size_t)n_chunks * (size_t)ch * (size_t)h1 * (size_t)w1);
    pn_asr_buf *b2 = take(&s, (size_t)n_chunks * (size_t)ch * (size_t)h2 * (size_t)w2), *b3 = take(&s, (size_t)n_chunks * (size_t)ch * (size_t)h3 * (size_t)w3);
    pn_asr_buf *flat = take(&s, (size_t)n_chunks * (size_t)w3 * (size_t)ch * (size_t)h3);
    pn_asr_buf *x = take(&s, (size_t)n_chunks * (size_t)w3 * (size_t)hp->d_model);
    float *f3 = malloc((size_t)n_chunks * (size_t)ch * (size_t)h3 * (size_t)w3 * sizeof(float));
    float *ff = malloc((size_t)n_chunks * (size_t)w3 * (size_t)ch * (size_t)h3 * sizeof(float));
    if (!a || !b1 || !b2 || !b3 || !flat || !f3 || !ff || ops->upload(ops->ctx, a, in, a->n) != 0 ||
        ops->conv3x3s2_gelu(ops->ctx, b1, a, &w->conv[0], &w->conv_b[0], n_chunks, 1, nm, cf) != 0 ||
        ops->conv3x3s2_gelu(ops->ctx, b2, b1, &w->conv[1], &w->conv_b[1], n_chunks, ch, h1, w1) != 0 ||
        ops->conv3x3s2_gelu(ops->ctx, b3, b2, &w->conv[2], &w->conv_b[2], n_chunks, ch, h2, w2) != 0 ||
        ops->download(ops->ctx, f3, b3, b3->n) != 0)
        goto out;
    /* permute (chunk, c, f, t) -> (chunk, t, c * h3 + f): the conv_out input */
    for (int c = 0; c < n_chunks; c++)
        for (int t = 0; t < w3; t++)
            for (int k = 0; k < ch; k++)
                for (int f = 0; f < h3; f++)
                    ff[(((size_t)c * (size_t)w3 + (size_t)t) * (size_t)ch + (size_t)k) * (size_t)h3 + (size_t)f] =
                        f3[(((size_t)c * (size_t)ch + (size_t)k) * (size_t)h3 + (size_t)f) * (size_t)w3 + (size_t)t];
    rc = !x || ops->upload(ops->ctx, flat, ff, flat->n) != 0 ||
                 ops->gemm_bias(ops->ctx, x, flat, &w->conv_out, NULL, n_chunks * w3) != 0 ||
                 ops->download(ops->ctx, xh, x, x->n) != 0
             ? -1
             : 0;
out:
    free(in);
    free(f3);
    free(ff);
    release_all(&s);
    return rc;
}

#define STEM_BATCH 32

/* Device buffers of the transformer pass. */
typedef struct {
    pn_asr_buf h, t, q, k, v, a, f;
} enc_bufs;

static int layer(const pn_asr_ops *ops, const pn_asr_hparams *hp, const pn_asr_enc_layer *l, enc_bufs *b, int n,
                 const int *win, int n_win)
{
    size_t nd = (size_t)n * (size_t)hp->d_model;
    void *c = ops->ctx;
    return ops->layer_norm_bias(c, &b->t, &b->h, &l->ln1_g, &l->ln1_b, n, hp->d_model, hp->ln_eps) ||
                   ops->gemm_bias(c, &b->q, &b->t, &l->wq, &l->bq, n) || ops->gemm_bias(c, &b->k, &b->t, &l->wk, &l->bk, n) ||
                   ops->gemm_bias(c, &b->v, &b->t, &l->wv, &l->bv, n) ||
                   ops->attn_window_bidir(c, &b->a, &b->q, &b->k, &b->v, n, hp->n_head, hp->d_model / hp->n_head, win,
                                          n_win) ||
                   ops->gemm_bias(c, &b->t, &b->a, &l->wo, &l->bo, n) || ops->add(c, &b->h, &b->t, nd) ||
                   ops->layer_norm_bias(c, &b->t, &b->h, &l->ln2_g, &l->ln2_b, n, hp->d_model, hp->ln_eps) ||
                   ops->gemm_bias(c, &b->f, &b->t, &l->w1, &l->b1, n) ||
                   ops->gelu_erf(c, &b->f, (size_t)n * (size_t)hp->ffn) ||
                   ops->gemm_bias(c, &b->t, &b->f, &l->w2, &l->b2, n) || ops->add(c, &b->h, &b->t, nd)
               ? -1
               : 0;
}

/* Window boundaries over n valid tokens: windows of `per` tokens, the last one shorter. Returns the count. */
static int windows(int n, int per, int *win)
{
    int k = 0;
    for (int s = 0; s < n; s += per)
        win[k++] = s;
    win[k] = n;
    return k;
}

/* Stem every chunk, add positions, keep each chunk's valid tokens: host xv [n_tok][d]. */
static int stem_tokens(const pn_asr_ops *ops, const pn_asr_hparams *hp, const pn_asr_encoder_weights *w,
                       const float *mel, int n_frames, int n_chunks, float *xv, int *n_tok)
{
    int d = hp->d_model, per = PN_ASR_CHUNK_TOKENS, total = n_chunks * per, rc = -1;
    float *xh = malloc((size_t)total * (size_t)d * sizeof(float));
    int *starts = malloc((size_t)n_chunks * sizeof(int));
    pn_asr_buf all = { 0 };
    if (!xh || !starts || ops->alloc(ops->ctx, &all, (size_t)total * (size_t)d) != 0)
        goto out;
    for (int c0 = 0; c0 < n_chunks; c0 += STEM_BATCH) {
        int nb = n_chunks - c0 < STEM_BATCH ? n_chunks - c0 : STEM_BATCH;
        if (stem(ops, hp, w, mel, n_frames, c0, nb, xh + (size_t)c0 * (size_t)per * (size_t)d) != 0)
            goto out;
    }
    for (int c = 0; c < n_chunks; c++)
        starts[c] = c * per;
    if (ops->upload(ops->ctx, &all, xh, all.n) || ops->sinusoid_pe_add(ops->ctx, &all, total, d, starts, n_chunks) ||
        ops->download(ops->ctx, xh, &all, all.n))
        goto out;
    int n = 0;
    for (int c = 0; c < n_chunks; c++) {
        int frames = n_frames - c * hp->chunk_frames, keep = frames >= hp->chunk_frames ? per : pn_asr_encoder_tokens(frames);
        memcpy(xv + (size_t)n * (size_t)d, xh + (size_t)c * (size_t)per * (size_t)d, (size_t)keep * (size_t)d * sizeof(float));
        n += keep;
    }
    *n_tok = n;
    rc = 0;
out:
    if (all.p)
        ops->release(ops->ctx, &all);
    free(xh);
    free(starts);
    return rc;
}

int pn_asr_encode(const pn_asr_ops *ops, const pn_asr_hparams *hp, const pn_asr_encoder_weights *w,
                  const float *mel, int n_frames, float *out, int *n_tok)
{
    if (n_frames <= 0 || hp->n_layer > PN_ASR_MAX_ENC_LAYERS)
        return -1;
    int n_chunks = (n_frames + hp->chunk_frames - 1) / hp->chunk_frames, d = hp->d_model, n = 0, rc = -1;
    float *xv = malloc((size_t)n_chunks * PN_ASR_CHUNK_TOKENS * (size_t)d * sizeof(float));
    int *win = malloc(((size_t)n_chunks + 2) * sizeof(int));
    enc_bufs b;
    void *c = ops->ctx;
    memset(&b, 0, sizeof(b));
    pn_asr_buf p1 = { 0 }, p2 = { 0 };
    if (!xv || !win || stem_tokens(ops, hp, w, mel, n_frames, n_chunks, xv, &n) != 0)
        goto out;
    /* window = the most tokens a chunk keeps x chunks per window (the reference cu_seqlens) */
    int chunk_max = n_chunks > 1 || n_frames >= hp->chunk_frames ? PN_ASR_CHUNK_TOKENS : n;
    int n_win = windows(n, chunk_max * (hp->window_frames / hp->chunk_frames), win);
    size_t nd = (size_t)n * (size_t)d;
    if (ops->alloc(c, &b.h, nd) || ops->alloc(c, &b.t, nd) || ops->alloc(c, &b.q, nd) || ops->alloc(c, &b.k, nd) ||
        ops->alloc(c, &b.v, nd) || ops->alloc(c, &b.a, nd) || ops->alloc(c, &b.f, (size_t)n * (size_t)hp->ffn) ||
        ops->alloc(c, &p1, nd) || ops->alloc(c, &p2, (size_t)n * (size_t)hp->out_dim) || ops->upload(c, &b.h, xv, nd))
        goto out;
    for (int i = 0; i < hp->n_layer; i++)
        if (layer(ops, hp, &w->layer[i], &b, n, win, n_win) != 0)
            goto out;
    if (ops->layer_norm_bias(c, &b.t, &b.h, &w->ln_post_g, &w->ln_post_b, n, d, hp->ln_eps) ||
        ops->gemm_bias(c, &p1, &b.t, &w->proj1, &w->proj1_b, n) || ops->gelu_erf(c, &p1, nd) ||
        ops->gemm_bias(c, &p2, &p1, &w->proj2, &w->proj2_b, n) || ops->download(c, out, &p2, p2.n))
        goto out;
    *n_tok = n;
    rc = 0;
out:
    for (pn_asr_buf *bb = &b.h; bb <= &b.f; bb++)
        if (bb->p)
            ops->release(c, bb);
    if (p1.p)
        ops->release(ops->ctx, &p1);
    if (p2.p)
        ops->release(ops->ctx, &p2);
    free(xv);
    free(win);
    return rc;
}
