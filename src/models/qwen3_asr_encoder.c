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
    int cf = hp->chunk_frames, nm = hp->n_mels, rc = -1;
    size_t n_in = (size_t)n_chunks * (size_t)nm * (size_t)cf;
    float *in = calloc(n_in, sizeof(float));
    buf_set s = { ops, { { 0 } }, 0 };
    if (!in)
        return -1;
    for (int c = 0; c < n_chunks; c++)   /* [chunk][mel][time], the tail chunk zero padded */
        for (int m = 0; m < nm; m++)
            for (int t = 0; t < cf && (c0 + c) * cf + t < n_frames; t++)
                in[((size_t)c * (size_t)nm + (size_t)m) * (size_t)cf + (size_t)t] =
                    mel[(size_t)m * (size_t)n_frames + (size_t)((c0 + c) * cf + t)];
    pn_asr_buf *a = take(&s, n_in), *x = a ? take(&s, (size_t)n_chunks * PN_ASR_CHUNK_TOKENS * (size_t)hp->d_model) : NULL;
    if (x && ops->upload(ops->ctx, a, in, n_in) == 0 && ops->stem(ops->ctx, x, a, w, n_chunks, nm, cf) == 0 &&
        ops->download(ops->ctx, xh, x, x->n) == 0)
        rc = 0;
    free(in);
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

/* Stem chunks [c0, c0 + n_chunks), add positions, keep each chunk's valid tokens: host xv [n_tok][d]. */
static int stem_tokens(const pn_asr_ops *ops, const pn_asr_hparams *hp, const pn_asr_encoder_weights *w,
                       const float *mel, int n_frames, int c0, int n_chunks, float *xv, int *n_tok)
{
    int d = hp->d_model, per = PN_ASR_CHUNK_TOKENS, total = n_chunks * per, rc = -1;
    float *xh = malloc((size_t)total * (size_t)d * sizeof(float));
    int *starts = malloc((size_t)n_chunks * sizeof(int));
    pn_asr_buf all = { 0 };
    if (!xh || !starts || ops->alloc(ops->ctx, &all, (size_t)total * (size_t)d) != 0)
        goto out;
    for (int cb = 0; cb < n_chunks; cb += STEM_BATCH) {
        int nb = n_chunks - cb < STEM_BATCH ? n_chunks - cb : STEM_BATCH;
        if (stem(ops, hp, w, mel, n_frames, c0 + cb, nb, xh + (size_t)cb * (size_t)per * (size_t)d) != 0)
            goto out;
    }
    for (int c = 0; c < n_chunks; c++)
        starts[c] = c * per;
    if (ops->upload(ops->ctx, &all, xh, all.n) || ops->sinusoid_pe_add(ops->ctx, &all, total, d, starts, n_chunks) ||
        ops->download(ops->ctx, xh, &all, all.n))
        goto out;
    int n = 0;
    for (int c = 0; c < n_chunks; c++) {
        int frames = n_frames - (c0 + c) * hp->chunk_frames;
        int keep = frames >= hp->chunk_frames ? per : pn_asr_encoder_tokens(frames);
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

/* Each attention window (window_frames of mel: its chunks' tokens) runs alone, start to end. Attention stays inside
 * a window (the reference cu_seqlens: 8 chunks x 13 tokens, every chunk but the clip's last full) and every other op
 * is per row, so this is the whole-clip encoder; and a window's rows come from the same calls, with the same row
 * count, whatever comes before it, so a window-aligned tail encoded alone equals that tail of the whole clip, bit for
 * bit, on any op table (a BLAS GEMM's rounding may depend on its row count and thread split). */
int pn_asr_encode(const pn_asr_ops *ops, const pn_asr_hparams *hp, const pn_asr_encoder_weights *w,
                  const float *mel, int n_frames, float *out, int *n_tok)
{
    if (n_frames <= 0 || hp->n_layer > PN_ASR_MAX_ENC_LAYERS || hp->window_frames < hp->chunk_frames)
        return -1;
    int n_chunks = (n_frames + hp->chunk_frames - 1) / hp->chunk_frames, per_win = hp->window_frames / hp->chunk_frames;
    int d = hp->d_model, od = hp->out_dim, n = 0, rc = -1;
    int cap = (per_win < n_chunks ? per_win : n_chunks) * PN_ASR_CHUNK_TOKENS;   /* one window's tokens at most */
    size_t nd = (size_t)cap * (size_t)d;
    float *xv = malloc(nd * sizeof(float));
    enc_bufs b;
    void *c = ops->ctx;
    memset(&b, 0, sizeof(b));
    pn_asr_buf p1 = { 0 }, p2 = { 0 };
    if (!xv || ops->alloc(c, &b.h, nd) || ops->alloc(c, &b.t, nd) || ops->alloc(c, &b.q, nd) ||
        ops->alloc(c, &b.k, nd) || ops->alloc(c, &b.v, nd) || ops->alloc(c, &b.a, nd) ||
        ops->alloc(c, &b.f, (size_t)cap * (size_t)hp->ffn) || ops->alloc(c, &p1, nd) ||
        ops->alloc(c, &p2, (size_t)cap * (size_t)od))
        goto out;
    for (int c0 = 0; c0 < n_chunks; c0 += per_win) {
        int nc = n_chunks - c0 < per_win ? n_chunks - c0 : per_win, nt = 0;
        if (stem_tokens(ops, hp, w, mel, n_frames, c0, nc, xv, &nt) != 0)
            goto out;
        int win[2] = { 0, nt };
        size_t td = (size_t)nt * (size_t)d;
        if (ops->upload(c, &b.h, xv, td))
            goto out;
        for (int i = 0; i < hp->n_layer; i++)
            if (layer(ops, hp, &w->layer[i], &b, nt, win, 1) != 0)
                goto out;
        if (ops->layer_norm_bias(c, &b.t, &b.h, &w->ln_post_g, &w->ln_post_b, nt, d, hp->ln_eps) ||
            ops->gemm_bias(c, &p1, &b.t, &w->proj1, &w->proj1_b, nt) || ops->gelu_erf(c, &p1, td) ||
            ops->gemm_bias(c, &p2, &p1, &w->proj2, &w->proj2_b, nt) ||
            ops->download(c, out + (size_t)n * (size_t)od, &p2, (size_t)nt * (size_t)od))
            goto out;
        n += nt;
    }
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
    return rc;
}

/* pn_asr_encode_multi (qwen3_asr.h): each clip's windows stemmed as pn_asr_encode stems them, then every window of
 * every clip through one run of the layers (their windows side by side in the attention), ln_post and the
 * projections; each clip's rows back into its out. */
int pn_asr_encode_multi(const pn_asr_ops *ops, const pn_asr_hparams *hp, const pn_asr_encoder_weights *w,
                        const float *const *mel, const int *n_frames, int n, float *const *out, int *n_tok)
{
    if (n <= 0 || hp->window_frames < hp->chunk_frames || hp->n_layer > PN_ASR_MAX_ENC_LAYERS)
        return -1;
    if (n == 1 || !ops->rows_invariant) {
        for (int i = 0; i < n; i++)
            if (pn_asr_encode(ops, hp, w, mel[i], n_frames[i], out[i], &n_tok[i]) != 0)
                return -1;
        return 0;
    }
    int per_win = hp->window_frames / hp->chunk_frames, d = hp->d_model, od = hp->out_dim, nw = 0, total = 0;
    for (int i = 0; i < n; i++) {
        if (n_frames[i] <= 0)
            return -1;
        int nc = (n_frames[i] + hp->chunk_frames - 1) / hp->chunk_frames;
        nw += (nc + per_win - 1) / per_win;
        total += nc * PN_ASR_CHUNK_TOKENS;   /* at most: a tail chunk keeps fewer */
    }
    int *win = malloc((size_t)(nw + 1) * sizeof(int)), *owner = malloc((size_t)nw * sizeof(int)), rc = -1;
    size_t nd = (size_t)total * (size_t)d;
    float *xv = malloc(nd * sizeof(float)), *yo = malloc((size_t)total * (size_t)od * sizeof(float));
    enc_bufs b;
    void *c = ops->ctx;
    memset(&b, 0, sizeof(b));
    pn_asr_buf p1 = { 0 }, p2 = { 0 };
    if (!win || !owner || !xv || !yo || ops->alloc(c, &b.h, nd) || ops->alloc(c, &b.t, nd) || ops->alloc(c, &b.q, nd) ||
        ops->alloc(c, &b.k, nd) || ops->alloc(c, &b.v, nd) || ops->alloc(c, &b.a, nd) ||
        ops->alloc(c, &b.f, (size_t)total * (size_t)hp->ffn) || ops->alloc(c, &p1, nd) ||
        ops->alloc(c, &p2, (size_t)total * (size_t)od))
        goto out;
    int k = 0, t = 0;
    for (int i = 0; i < n; i++) {   /* every window's stem, alone, as pn_asr_encode runs it */
        int nc = (n_frames[i] + hp->chunk_frames - 1) / hp->chunk_frames;
        for (int c0 = 0; c0 < nc; c0 += per_win) {
            int m = nc - c0 < per_win ? nc - c0 : per_win, nt = 0;
            if (stem_tokens(ops, hp, w, mel[i], n_frames[i], c0, m, xv + (size_t)t * (size_t)d, &nt) != 0)
                goto out;
            win[k] = t;
            owner[k++] = i;
            t += nt;
        }
    }
    win[nw] = t;
    size_t td = (size_t)t * (size_t)d;
    if (ops->upload(c, &b.h, xv, td))
        goto out;
    for (int l = 0; l < hp->n_layer; l++)
        if (layer(ops, hp, &w->layer[l], &b, t, win, nw) != 0)
            goto out;
    if (ops->layer_norm_bias(c, &b.t, &b.h, &w->ln_post_g, &w->ln_post_b, t, d, hp->ln_eps) ||
        ops->gemm_bias(c, &p1, &b.t, &w->proj1, &w->proj1_b, t) || ops->gelu_erf(c, &p1, td) ||
        ops->gemm_bias(c, &p2, &p1, &w->proj2, &w->proj2_b, t) || ops->download(c, yo, &p2, (size_t)t * (size_t)od))
        goto out;
    for (int i = 0; i < n; i++)
        n_tok[i] = 0;
    for (int j = 0; j < nw; j++) {   /* each window's rows to its clip, in order */
        int i = owner[j], rows = win[j + 1] - win[j];
        memcpy(out[i] + (size_t)n_tok[i] * (size_t)od, yo + (size_t)win[j] * (size_t)od,
               (size_t)rows * (size_t)od * sizeof(float));
        n_tok[i] += rows;
    }
    rc = 0;
out:
    for (pn_asr_buf *bb = &b.h; bb <= &b.f; bb++)
        if (bb->p)
            ops->release(c, bb);
    if (p1.p)
        ops->release(c, &p1);
    if (p2.p)
        ops->release(c, &p2);
    free(win);
    free(owner);
    free(xv);
    free(yo);
    return rc;
}
