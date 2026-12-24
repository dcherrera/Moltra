/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_vae.c
 * @brief  Z-Image VAE decoder (FLUX AutoencoderKL layout) on the op table + VAE ops: latent
 *         unscale, conv_in, mid block (resnet, single-head attention, resnet), up blocks
 *         (resnets, nearest 2x + conv), GroupNorm + SiLU, conv_out. Untiled: GroupNorm statistics
 *         and the mid attention are global, so tiling would change the output.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "zimage.h"

#include <stdlib.h>

/* Allocation helper: the ops' buffer of n floats. */
static pn_dit_buf *nb(const zim_model *m, size_t n) { return m->ops->alloc(m->ops->backend, n); }
static void fb(const zim_model *m, pn_dit_buf *b) {
    if (b)
        m->ops->free_buf(m->ops->backend, b);
}

/* 3x3 stride-1 same-padding conv. */
static int conv3(const zim_model *m, pn_dit_buf *y, const pn_dit_buf *x, const pn_dit_weight *w, int c, int h, int wd) {
    return m->vops->conv2d(m->ops->backend, y, x, w, c, h, wd, 3, 1, 1, 1, 1, 1);
}

/* One resnet over x[cin][h*w]: a new buffer [cout][h*w], or NULL. x is kept. */
static pn_dit_buf *resnet(const zim_model *m, const zim_resnet *r, const pn_dit_buf *x, int h, int w) {
    const zim_vae *v = &m->vae;
    const size_t hw = (size_t)h * w;
    void *be = m->ops->backend;
    pn_dit_buf *t = nb(m, (size_t)r->cin * hw), *y = nb(m, (size_t)r->cout * hw), *t2 = nb(m, (size_t)r->cout * hw);
    int rc = t && y && t2 ? 0 : -1;
    rc = rc ? rc : m->vops->group_norm(be, t, x, r->n1g, r->n1b, r->cin, hw, v->groups, v->eps, 1);
    rc = rc ? rc : conv3(m, y, t, &r->c1, r->cin, h, w);
    rc = rc ? rc : m->vops->group_norm(be, t2, y, r->n2g, r->n2b, r->cout, hw, v->groups, v->eps, 1);
    rc = rc ? rc : conv3(m, y, t2, &r->c2, r->cout, h, w);
    if (rc == 0 && r->shortcut.data) {
        rc = m->vops->conv2d(be, t2, x, &r->shortcut, r->cin, h, w, 1, 1, 0, 0, 0, 0);
        rc = rc ? rc : m->ops->add(be, y, t2, (size_t)r->cout * hw);
    } else if (rc == 0) {
        rc = m->ops->add(be, y, x, (size_t)r->cout * hw);
    }
    fb(m, t), fb(m, t2);
    if (rc != 0) {
        fb(m, y);
        return NULL;
    }
    return y;
}

/* x[c][hw] += out_proj(attn(GN(x))) over the hw pixels as tokens, one head of c dims. */
static int mid_attn(const zim_model *m, const zim_vae_attn *a, pn_dit_buf *x, int c, size_t hw) {
    const zim_vae *v = &m->vae;
    void *be = m->ops->backend;
    const size_t n = (size_t)c * hw;
    const pn_dit_attn_shape sh = { (int)hw, (int)hw, 1, 1, c, -1, NULL, 0.0f };
    pn_dit_buf *t = nb(m, n), *tt = nb(m, n), *q = nb(m, n), *k = nb(m, n), *vv = nb(m, n);
    int rc = t && tt && q && k && vv ? 0 : -1;
    rc = rc ? rc : m->vops->group_norm(be, t, x, a->ng, a->nb, c, hw, v->groups, v->eps, 0);
    rc = rc ? rc : m->vops->transpose(be, tt, t, c, (int)hw);
    rc = rc ? rc : m->ops->gemm(be, q, tt, &a->q, (int)hw) | m->ops->gemm(be, k, tt, &a->k, (int)hw) |
                       m->ops->gemm(be, vv, tt, &a->v, (int)hw);
    rc = rc ? rc : m->ops->attn(be, t, q, k, vv, &sh);
    rc = rc ? rc : m->ops->gemm(be, tt, t, &a->o, (int)hw);
    rc = rc ? rc : m->vops->transpose(be, t, tt, (int)hw, c);
    rc = rc ? rc : m->ops->add(be, x, t, n);
    fb(m, t), fb(m, tt), fb(m, q), fb(m, k), fb(m, vv);
    return rc ? -1 : 0;
}

/* Replace *x by r(*x). */
static int step(const zim_model *m, const zim_resnet *r, pn_dit_buf **x, int h, int w) {
    pn_dit_buf *y = resnet(m, r, *x, h, w);
    fb(m, *x);
    *x = y;
    return y ? 0 : -1;
}

int zim_vae_decode(zim_model *m, const float *latent, int lh, int lw, float *rgb) {
    if (!m || !latent || !rgb || lh < 1 || lw < 1)
        return -1;
    const zim_vae *v = &m->vae;
    void *be = m->ops->backend;
    const int top = v->ch[ZIM_VAE_LEVELS - 1];
    const size_t ln = (size_t)v->latent_ch * lh * lw;
    float *z = malloc(ln * sizeof(float));
    pn_dit_buf *zb = nb(m, ln), *x = nb(m, (size_t)top * lh * lw);
    int rc = z && zb && x ? 0 : -1;
    for (size_t i = 0; rc == 0 && i < ln; i++)
        z[i] = latent[i] / v->scaling + v->shift;
    rc = rc ? rc : m->ops->upload(be, zb, 0, z, ln);
    rc = rc ? rc : conv3(m, x, zb, &v->conv_in, v->latent_ch, lh, lw);
    free(z);
    fb(m, zb);
    int h = lh, w = lw, c = top;
    rc = rc ? rc : step(m, &v->mid[0], &x, h, w);
    rc = rc ? rc : mid_attn(m, &v->mid_attn, x, c, (size_t)h * w);
    rc = rc ? rc : step(m, &v->mid[1], &x, h, w);
    for (int lvl = 0; rc == 0 && lvl < ZIM_VAE_LEVELS; lvl++) {
        for (int r = 0; rc == 0 && r < v->n_res; r++)
            rc = step(m, &v->up[lvl][r], &x, h, w);
        c = v->ch[ZIM_VAE_LEVELS - 1 - lvl];
        if (rc == 0 && lvl < ZIM_VAE_LEVELS - 1) {
            pn_dit_buf *u = nb(m, (size_t)c * 4 * h * w), *y = nb(m, (size_t)c * 4 * h * w);
            rc = u && y ? m->vops->upsample2x(be, u, x, c, h, w) : -1;
            h *= 2, w *= 2;
            rc = rc ? rc : conv3(m, y, u, &v->up_conv[lvl], c, h, w);
            fb(m, u), fb(m, x);
            x = y;
        }
    }
    const size_t hw = (size_t)h * w;
    pn_dit_buf *t = rc == 0 ? nb(m, (size_t)c * hw) : NULL, *o = rc == 0 ? nb(m, (size_t)v->out_ch * hw) : NULL;
    rc = rc || !t || !o ? -1 : m->vops->group_norm(be, t, x, v->norm_out_g, v->norm_out_b, c, hw, v->groups, v->eps, 1);
    rc = rc ? rc : conv3(m, o, t, &v->conv_out, c, h, w);
    rc = rc ? rc : m->ops->download(be, rgb, o, 0, (size_t)v->out_ch * hw);
    fb(m, t), fb(m, o), fb(m, x);
    return rc ? -1 : 0;
}
