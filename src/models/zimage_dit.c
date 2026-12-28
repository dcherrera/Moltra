/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_dit.c
 * @brief  Z-Image DiT forward on the op table: patchify, embedders, timestep embedding, pad
 *         tokens, 3-axis RoPE tables, the context and noise refiners, the main blocks over
 *         [caption; image], the final layer and unpatchify.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "zimage.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../diffusion/pn_dit_host.h"

/* probe only (not for main): PN_ZIMAGE_XEMB_BF16=1 rounds the patches to bf16 (nearest even), as sd.cpp's x_embedder
 * input is */
static float probe_bf16(float v) {
    unsigned u;
    memcpy(&u, &v, sizeof(u));
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    memcpy(&v, &u, sizeof(v));
    return v;
}

/* Per-forward buffers, sized for the longest row count. */
typedef struct {
    const pn_dit_ops *o;
    pn_dit_buf *h, *q, *k, *v, *att, *a, *b, *mod;
} dit_scratch;

#define OPS (s->o)
#define BE (s->o->backend)

static int scratch_new(dit_scratch *s, const zim_model *m, int rows) {
    memset(s, 0, sizeof(*s));
    s->o = m->ops;
    const size_t rd = (size_t)rows * (size_t)m->dim, rf = (size_t)rows * (size_t)m->ffn;
    s->h = OPS->alloc(BE, rd), s->q = OPS->alloc(BE, rd), s->k = OPS->alloc(BE, rd), s->v = OPS->alloc(BE, rd);
    s->att = OPS->alloc(BE, rd), s->a = OPS->alloc(BE, rf), s->b = OPS->alloc(BE, rf);
    s->mod = OPS->alloc(BE, 4 * (size_t)m->dim);
    return s->h && s->q && s->k && s->v && s->att && s->a && s->b && s->mod ? 0 : -1;
}

static void scratch_free(dit_scratch *s) {
    pn_dit_buf *all[] = { s->h, s->q, s->k, s->v, s->att, s->a, s->b, s->mod };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++)
        if (all[i])
            OPS->free_buf(BE, all[i]);
}

/* One block over x[rows][dim] (adaln NULL: unmodulated). */
static int run_block(const zim_model *m, const zim_block *b, pn_dit_buf *x, int rows, const pn_dit_buf *cos_t,
                     const pn_dit_buf *sin_t, const pn_dit_buf *adaln, dit_scratch *s) {
    const int d = m->dim, mod = adaln && b->ada.data;
    const size_t n = (size_t)rows * (size_t)d;
    const pn_dit_attn_shape sh = { rows, rows, m->heads, m->heads, m->head_dim, -1, NULL, 0.0f };
    int rc = 0;
    if (mod)
        rc |= OPS->gemm(BE, s->mod, adaln, &b->ada, 1);
    /* attention */
    rc |= OPS->rms_norm(BE, s->h, x, b->an1, rows, d, m->eps);
    if (mod)
        rc |= OPS->modulate(BE, s->h, s->mod, 0, NULL, 0, 1, rows, d);
    rc |= OPS->gemm(BE, s->q, s->h, &b->q, rows) | OPS->gemm(BE, s->k, s->h, &b->k, rows) |
          OPS->gemm(BE, s->v, s->h, &b->v, rows);
    rc |= OPS->head_rms_norm(BE, s->q, b->norm_q, rows, m->heads, m->head_dim, m->qk_eps);
    rc |= OPS->head_rms_norm(BE, s->k, b->norm_k, rows, m->heads, m->head_dim, m->qk_eps);
    rc |= OPS->rope(BE, s->q, cos_t, sin_t, rows, m->heads, m->head_dim, PN_DIT_ROPE_INTERLEAVED);
    rc |= OPS->rope(BE, s->k, cos_t, sin_t, rows, m->heads, m->head_dim, PN_DIT_ROPE_INTERLEAVED);
    rc |= OPS->attn(BE, s->att, s->q, s->k, s->v, &sh);
    rc |= OPS->gemm(BE, s->h, s->att, &b->o, rows);
    rc |= OPS->rms_norm(BE, s->h, s->h, b->an2, rows, d, m->eps);
    rc |= mod ? OPS->gated_add(BE, x, s->h, s->mod, (size_t)d, 1, rows, d) : OPS->add(BE, x, s->h, n);
    /* feed-forward */
    rc |= OPS->rms_norm(BE, s->h, x, b->fn1, rows, d, m->eps);
    if (mod)
        rc |= OPS->modulate(BE, s->h, s->mod, 2 * (size_t)d, NULL, 0, 1, rows, d);
    rc |= OPS->gemm(BE, s->a, s->h, &b->w1, rows) | OPS->gemm(BE, s->b, s->h, &b->w3, rows);
    rc |= OPS->swiglu(BE, s->a, s->a, s->b, (size_t)rows * (size_t)m->ffn);
    rc |= OPS->gemm(BE, s->h, s->a, &b->w2, rows);
    rc |= OPS->rms_norm(BE, s->h, s->h, b->fn2, rows, d, m->eps);
    rc |= mod ? OPS->gated_add(BE, x, s->h, s->mod, 3 * (size_t)d, 1, rows, d) : OPS->add(BE, x, s->h, n);
    return rc ? -1 : 0;
}

/* RoPE cos / sin buffers for `rows` positions [rows][3]. */
static int rope_tables(const zim_model *m, const int *pos, int rows, pn_dit_buf **cos_b, pn_dit_buf **sin_b) {
    const size_t n = (size_t)rows * (size_t)(m->head_dim / 2);
    float *c = malloc(n * sizeof(float)), *sn = malloc(n * sizeof(float));
    int rc = c && sn ? pn_dit_rope_table_axes(pos, rows, 3, m->axes_dims, (double)m->theta, c, sn) : -1;
    *cos_b = rc == 0 ? m->ops->alloc(m->ops->backend, n) : NULL;
    *sin_b = rc == 0 ? m->ops->alloc(m->ops->backend, n) : NULL;
    if (!*cos_b || !*sin_b || m->ops->upload(m->ops->backend, *cos_b, 0, c, n) ||
        m->ops->upload(m->ops->backend, *sin_b, 0, sn, n))
        rc = -1;
    free(c);
    free(sn);
    return rc;
}

/* Upload `n` rows of host x[n][in], embed through w, then fill rows [n, padded) with the pad row. */
static pn_dit_buf *embed_rows(const zim_model *m, const float *x, int n, int in, const pn_dit_weight *w,
                              const pn_dit_buf *norm, const float *pad, int padded) {
    const pn_dit_ops *o = m->ops;
    pn_dit_buf *xin = o->alloc(o->backend, (size_t)n * (size_t)in), *y = o->alloc(o->backend, (size_t)padded * m->dim);
    int rc = xin && y ? o->upload(o->backend, xin, 0, x, (size_t)n * (size_t)in) : -1;
    if (rc == 0 && norm)
        rc = o->rms_norm(o->backend, xin, xin, norm, n, in, m->eps);
    if (rc == 0)
        rc = o->gemm(o->backend, y, xin, w, n);
    for (int r = n; rc == 0 && r < padded; r++)
        rc = o->upload(o->backend, y, (size_t)r * m->dim, pad, (size_t)m->dim);
    if (xin)
        o->free_buf(o->backend, xin);
    if (rc != 0 && y) {
        o->free_buf(o->backend, y);
        y = NULL;
    }
    return y;
}

/* adaln[256] = mlp2(silu(mlp0(sinusoid(t)))), and final_scale = final_ada(silu(adaln)). */
static int timestep(const zim_model *m, float sigma, pn_dit_buf **adaln, pn_dit_buf **fscale) {
    const pn_dit_ops *o = m->ops;
    float emb[256];
    const float t = (1.0f - sigma) * m->t_scale;
    pn_dit_buf *e = o->alloc(o->backend, 256), *hid = o->alloc(o->backend, (size_t)m->t_mlp0.out),
               *tmp = o->alloc(o->backend, 256);
    *adaln = o->alloc(o->backend, 256);
    *fscale = o->alloc(o->backend, (size_t)m->dim);
    int rc = e && hid && tmp && *adaln && *fscale ? pn_dit_timestep_embed(t, 256, 10000.0f, emb) : -1;
    rc = rc ? rc : o->upload(o->backend, e, 0, emb, 256);
    rc = rc ? rc : o->gemm(o->backend, hid, e, &m->t_mlp0, 1);
    rc = rc ? rc : o->silu(o->backend, hid, (size_t)m->t_mlp0.out);
    rc = rc ? rc : o->gemm(o->backend, *adaln, hid, &m->t_mlp2, 1);
    rc = rc ? rc : o->copy(o->backend, tmp, 0, *adaln, 0, 256);
    rc = rc ? rc : o->silu(o->backend, tmp, 256);
    /* probe only: PN_ZIMAGE_FADA_BF16=1 rounds final_ada's input to bf16, as sd.cpp's final_layer.adaLN_modulation.1 */
    if (rc == 0 && getenv("PN_ZIMAGE_FADA_BF16")) {
        rc = o->download(o->backend, emb, tmp, 0, 256);
        for (int i = 0; i < 256; i++)
            emb[i] = probe_bf16(emb[i]);
        rc = rc ? rc : o->upload(o->backend, tmp, 0, emb, 256);
    }
    rc = rc ? rc : o->gemm(o->backend, *fscale, tmp, &m->final_ada, 1);
    pn_dit_buf *tmpf[] = { e, hid, tmp };
    for (int i = 0; i < 3; i++)
        if (tmpf[i])
            o->free_buf(o->backend, tmpf[i]);
    return rc ? -1 : 0;
}

static int pad_to(int n, int k) { return (n + k - 1) / k * k; }

void zim_dit_set_tap(zim_model *m, int (*fn)(void *user, const char *name, const float *v, int rows, int cols),
                     void *user) {
    if (m)
        m->tap = fn, m->tap_user = user;
}

/* The block tap (zim_dit_set_tap): rows [0, rows) of b to the host, then the tap. 0, or -1 (stopped or failed). */
static int tap(const zim_model *m, const char *name, const pn_dit_buf *b, int rows, int cols) {
    if (!m->tap)
        return 0;
    const size_t n = (size_t)rows * (size_t)cols;
    float *h = malloc(n * sizeof(float));
    int rc = h && m->ops->download(m->ops->backend, h, b, 0, n) == 0 ? 0 : -1;
    rc = rc ? rc : m->tap(m->tap_user, name, h, rows, cols) ? -1 : 0;
    free(h);
    return rc;
}

int zim_dit_forward(zim_model *m, const float *x, int lh, int lw, float sigma, const float *cap, int n_cap,
                    float *out) {
    if (!m)
        return -1;
    const int p = m->patch, C = m->in_ch, d = m->dim, pin = p * p * C;
    if (!x || !cap || !out || n_cap < 1 || lh < p || lw < p || lh % p || lw % p)
        return -1;
    const int th = lh / p, tw = lw / p, n_img = th * tw;
    const int capP = pad_to(n_cap, m->seq_multi), imgP = pad_to(n_img, m->seq_multi), rows = capP + imgP;
    const pn_dit_ops *o = m->ops;
    /* host: patchify (token (ty, tx), feature ((py * p + px) * C + c)) and positions */
    float *patches = malloc((size_t)n_img * pin * sizeof(float));
    int *pos = calloc((size_t)rows * 3, sizeof(int));
    float *vout = malloc((size_t)n_img * pin * sizeof(float));
    if (!patches || !pos || !vout) {
        free(patches), free(pos), free(vout);
        return -1;
    }
    for (int ty = 0; ty < th; ty++)
        for (int tx = 0; tx < tw; tx++)
            for (int py = 0; py < p; py++)
                for (int px = 0; px < p; px++)
                    for (int c = 0; c < C; c++)
                        patches[((size_t)(ty * tw + tx)) * pin + (py * p + px) * C + c] =
                            x[((size_t)c * lh + ty * p + py) * lw + tx * p + px];
    if (getenv("PN_ZIMAGE_XEMB_BF16"))
        for (size_t i = 0; i < (size_t)n_img * pin; i++)
            patches[i] = probe_bf16(patches[i]);
    for (int i = 0; i < capP; i++)
        pos[i * 3] = i + 1;
    for (int i = 0; i < n_img; i++) {
        int *q = pos + (size_t)(capP + i) * 3;
        q[0] = capP + 1, q[1] = i / tw, q[2] = i % tw;
    }
    pn_dit_buf *cos_t = NULL, *sin_t = NULL, *adaln = NULL, *fscale = NULL, *txt = NULL, *img = NULL, *seq = NULL,
               *fin = NULL;
    dit_scratch s;
    int rc = scratch_new(&s, m, rows);
    rc = rc ? rc : rope_tables(m, pos, rows, &cos_t, &sin_t);
    rc = rc ? rc : timestep(m, sigma, &adaln, &fscale);
    if (rc == 0) {
        txt = embed_rows(m, cap, n_cap, m->cap_dim, &m->cap_lin, m->cap_norm, m->cap_pad, capP);
        img = embed_rows(m, patches, n_img, pin, &m->x_emb, NULL, m->x_pad, imgP);
        seq = o->alloc(o->backend, (size_t)rows * d);
        fin = o->alloc(o->backend, (size_t)n_img * pin);
        rc = txt && img && seq && fin ? 0 : -1;
    }
    rc = rc ? rc : tap(m, "prelude.t_emb", adaln, 1, 256);
    rc = rc ? rc : tap(m, "prelude.txt", txt, n_cap, d);
    rc = rc ? rc : tap(m, "prelude.img", img, n_img, d);
    /* RoPE rows: the caption's are rows [0, capP) of the table, the image's follow */
    pn_dit_buf *icos = NULL, *isin = NULL;
    if (rc == 0) {
        const size_t hh = (size_t)(m->head_dim / 2);
        icos = o->alloc(o->backend, (size_t)imgP * hh), isin = o->alloc(o->backend, (size_t)imgP * hh);
        rc = icos && isin && o->copy(o->backend, icos, 0, cos_t, (size_t)capP * hh, (size_t)imgP * hh) == 0 &&
                     o->copy(o->backend, isin, 0, sin_t, (size_t)capP * hh, (size_t)imgP * hh) == 0
                 ? 0
                 : -1;
    }
    char nm[48];
    for (int i = 0; rc == 0 && i < m->n_refiners; i++) {
        rc = run_block(m, &m->ctx_ref[i], txt, capP, cos_t, sin_t, NULL, &s);
        snprintf(nm, sizeof(nm), "context_refiner.%d.txt", i);
        rc = rc ? rc : tap(m, nm, txt, capP, d);
    }
    for (int i = 0; rc == 0 && i < m->n_refiners; i++) {
        rc = run_block(m, &m->noise_ref[i], img, imgP, icos, isin, adaln, &s);
        snprintf(nm, sizeof(nm), "noise_refiner.%d.img", i);
        rc = rc ? rc : tap(m, nm, img, imgP, d);
    }
    if (rc == 0)
        rc = o->copy(o->backend, seq, 0, txt, 0, (size_t)capP * d) |
             o->copy(o->backend, seq, (size_t)capP * d, img, 0, (size_t)imgP * d);
    rc = rc ? rc : tap(m, "prelude.txt_img", seq, rows, d);
    for (int i = 0; rc == 0 && i < m->n_layers; i++) {
        rc = run_block(m, &m->layers[i], seq, rows, cos_t, sin_t, adaln, &s);
        snprintf(nm, sizeof(nm), "layers.%d.txt_img", i);
        rc = rc ? rc : tap(m, nm, seq, rows, d);
    }
    /* final layer on the real image rows only (row-wise, so the same values) */
    if (rc == 0) {
        rc = o->copy(o->backend, s.h, 0, seq, (size_t)capP * d, (size_t)n_img * d);
        rc |= o->layer_norm(o->backend, s.h, s.h, n_img, d, m->final_eps);
        rc |= o->modulate(o->backend, s.h, fscale, 0, NULL, 0, 1, n_img, d);
        rc |= o->gemm(o->backend, fin, s.h, &m->final_lin, n_img);
        rc |= o->download(o->backend, vout, fin, 0, (size_t)n_img * pin);
    }
    if (rc == 0)
        for (int ty = 0; ty < th; ty++)
            for (int tx = 0; tx < tw; tx++)
                for (int py = 0; py < p; py++)
                    for (int px = 0; px < p; px++)
                        for (int c = 0; c < C; c++)
                            out[((size_t)c * lh + ty * p + py) * lw + tx * p + px] =
                                vout[((size_t)(ty * tw + tx)) * pin + (py * p + px) * C + c];
    pn_dit_buf *all[] = { cos_t, sin_t, icos, isin, adaln, fscale, txt, img, seq, fin };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++)
        if (all[i])
            o->free_buf(o->backend, all[i]);
    scratch_free(&s);
    free(patches), free(pos), free(vout);
    return rc ? -1 : 0;
}
