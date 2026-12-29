/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_dit.c
 * @brief  ACE-Step DiT forward on the op table (see acestep_dit.h): time embeddings, the condition cache, the 24
 *         layers and the output head, with the C reference's stage names for the dumps.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "acestep_dit.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../diffusion/pn_dit_host.h"

#define BE (m->ops->backend)

static pn_dit_buf *alloc(const pn_ace_dit *m, size_t n)
{
    return m->ops->alloc(BE, n);
}

static void release(const pn_ace_dit *m, pn_dit_buf **b)
{
    if (*b)
        m->ops->free_buf(BE, *b);
    *b = NULL;
}

/* Download rows x cols floats at element `at` of b and hand them to the dump hook. */
static void dump_buf(const pn_ace_dit *m, const pn_dit_buf *b, size_t at, int rows, int cols, const char *name,
                     pn_ace_dit_dump_fn dump, void *user)
{
    if (!dump)
        return;
    float *h = malloc((size_t)rows * cols * sizeof(float));
    if (h && m->ops->download(BE, h, b, at, (size_t)rows * cols) == 0)
        dump(name, h, rows, cols, user);
    free(h);
}

int pn_ace_dit_time(const pn_ace_dit *m, const pn_ace_temb_w *w, float t, float *temb, float *tproj)
{
    const int H = m->hidden;
    float sinus[256];
    if (pn_dit_timestep_embed(t * 1000.0f, 256, 10000.0f, sinus) != 0)
        return -1;
    pn_dit_buf *s = alloc(m, 256), *a = alloc(m, H), *e = alloc(m, H), *p = alloc(m, 6 * (size_t)H);
    const pn_dit_ops *o = m->ops;
    int rc = !s || !a || !e || !p || o->upload(BE, s, 0, sinus, 256) || o->gemm(BE, a, s, &w->lin1, 1) ||
             o->silu(BE, a, H) || o->gemm(BE, e, a, &w->lin2, 1) || o->download(BE, temb, e, 0, H) ||
             o->silu(BE, e, H) || o->gemm(BE, p, e, &w->proj, 1) || o->download(BE, tproj, p, 0, 6 * (size_t)H);
    release(m, &s);
    release(m, &a);
    release(m, &e);
    release(m, &p);
    return rc ? -1 : 0;
}

int pn_ace_dit_cond_build(const pn_ace_dit *m, const float *enc, int rows, pn_ace_dit_cond *c)
{
    memset(c, 0, sizeof(*c));
    const pn_dit_ops *o = m->ops;
    const size_t kvd = (size_t)m->kv_heads * m->head_dim;
    pn_dit_buf *in = alloc(m, (size_t)rows * m->enc_dim);
    c->rows = rows;
    c->enc = alloc(m, (size_t)rows * m->hidden);
    int rc = rows <= 0 || !in || !c->enc || o->upload(BE, in, 0, enc, (size_t)rows * m->enc_dim) ||
             o->gemm(BE, c->enc, in, &m->cond_emb, rows);
    release(m, &in);
    for (int l = 0; !rc && l < m->layers; l++) {
        const pn_ace_attn_w *a = &m->layer[l].ca;
        c->k[l] = alloc(m, rows * kvd);
        c->v[l] = alloc(m, rows * kvd);
        rc = !c->k[l] || !c->v[l] || o->gemm(BE, c->k[l], c->enc, &a->k, rows) ||
             o->gemm(BE, c->v[l], c->enc, &a->v, rows) ||
             o->head_rms_norm(BE, c->k[l], a->k_norm, rows, m->kv_heads, m->head_dim, m->eps);
    }
    if (rc)
        pn_ace_dit_cond_free(m, c);
    return rc ? -1 : 0;
}

void pn_ace_dit_cond_free(const pn_ace_dit *m, pn_ace_dit_cond *c)
{
    release(m, &c->enc);
    for (int l = 0; l < PN_ACE_DIT_MAX_LAYERS; l++) {
        release(m, &c->k[l]);
        release(m, &c->v[l]);
    }
}

int pn_ace_dit_run_init(const pn_ace_dit *m, int T, pn_ace_dit_run *r)
{
    memset(r, 0, sizeof(*r));
    if (T <= 0)
        return -1;
    const size_t S = (size_t)(T + m->patch - 1) / m->patch, H = m->hidden, hd = m->head_dim;
    const size_t qd = (size_t)m->heads * hd, kvd = (size_t)m->kv_heads * hd;
    r->T = T;
    r->S = (int)S;
    r->h = alloc(m, S * H);
    r->n = alloc(m, S * H);
    r->o = alloc(m, S * H);
    r->q = alloc(m, S * qd);
    r->att = alloc(m, S * qd);
    r->k = alloc(m, S * kvd);
    r->v = alloc(m, S * kvd);
    r->g = alloc(m, S * m->inter);
    r->u = alloc(m, S * m->inter);
    r->cos_t = alloc(m, S * hd / 2);
    r->sin_t = alloc(m, S * hd / 2);
    r->xin = alloc(m, S * m->patch * m->in_ch);
    r->out = alloc(m, S * m->patch * m->out_ch);
    r->vec[0] = alloc(m, (size_t)m->layers * 6 * H);
    r->vec[1] = alloc(m, 2 * H);
    r->host_in = calloc(S * m->patch * m->in_ch, sizeof(float));
    r->host_out = malloc(S * m->patch * m->out_ch * sizeof(float));
    r->adaln = malloc((size_t)m->layers * 6 * H * sizeof(float));
    int *pos = malloc(S * sizeof(int));
    float *cs = malloc(S * hd * sizeof(float));
    int rc = !r->h || !r->n || !r->o || !r->q || !r->att || !r->k || !r->v || !r->g || !r->u || !r->cos_t ||
             !r->sin_t || !r->xin || !r->out || !r->vec[0] || !r->vec[1] || !r->host_in || !r->host_out ||
             !r->adaln || !pos || !cs;
    if (!rc) {
        for (size_t i = 0; i < S; i++)
            pos[i] = (int)i;
        rc = pn_dit_rope_table_1d(pos, (int)S, m->head_dim, m->rope_theta, cs, cs + S * hd / 2) ||
             m->ops->upload(BE, r->cos_t, 0, cs, S * hd / 2) ||
             m->ops->upload(BE, r->sin_t, 0, cs + S * hd / 2, S * hd / 2);
    }
    free(pos);
    free(cs);
    if (rc)
        pn_ace_dit_run_free(m, r);
    return rc ? -1 : 0;
}

void pn_ace_dit_run_free(const pn_ace_dit *m, pn_ace_dit_run *r)
{
    pn_dit_buf **all[] = { &r->h, &r->n, &r->q, &r->k, &r->v, &r->att, &r->o, &r->g, &r->u, &r->cos_t,
                           &r->sin_t, &r->xin, &r->out, &r->vec[0], &r->vec[1], &r->vec[2], &r->vec[3] };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++)
        release(m, all[i]);
    free(r->host_in);
    free(r->host_out);
    free(r->adaln);
    memset(r, 0, sizeof(*r));
}

/* Self-attention of layer l on r->n (normed + modulated), result in r->o. */
static int self_attn(const pn_ace_dit *m, int l, pn_ace_dit_run *r, pn_ace_dit_dump_fn dump, void *user)
{
    const pn_dit_ops *o = m->ops;
    const pn_ace_attn_w *a = &m->layer[l].sa;
    const int S = r->S, hd = m->head_dim;
    if (o->gemm(BE, r->q, r->n, &a->q, S) || o->gemm(BE, r->k, r->n, &a->k, S) || o->gemm(BE, r->v, r->n, &a->v, S) ||
        o->head_rms_norm(BE, r->q, a->q_norm, S, m->heads, hd, m->eps) ||
        o->head_rms_norm(BE, r->k, a->k_norm, S, m->kv_heads, hd, m->eps) ||
        o->rope(BE, r->q, r->cos_t, r->sin_t, S, m->heads, hd, PN_DIT_ROPE_NEOX) ||
        o->rope(BE, r->k, r->cos_t, r->sin_t, S, m->kv_heads, hd, PN_DIT_ROPE_NEOX))
        return -1;
    if (l == 0) {  /* the reference dumps position 0 of these: [heads][head_dim] */
        dump_buf(m, r->q, 0, m->heads, hd, "layer0_q_after_rope", dump, user);
        dump_buf(m, r->k, 0, m->kv_heads, hd, "layer0_k_after_rope", dump, user);
    }
    pn_dit_attn_shape sh = { S, S, m->heads, m->kv_heads, hd, m->layer[l].sliding ? m->window : -1, NULL, 0.0f };
    if (o->attn(BE, r->att, r->q, r->k, r->v, &sh))
        return -1;
    if (l == 0)
        dump_buf(m, r->att, 0, S, m->heads * hd, "layer0_attn_out", dump, user);
    return o->gemm(BE, r->o, r->att, &a->o, S);
}

/* Cross-attention of layer l: r->h += o_proj(attn(q_norm(q(norm(h))), K, V)). */
static int cross_attn(const pn_ace_dit *m, int l, const pn_ace_dit_cond *c, pn_ace_dit_run *r)
{
    const pn_dit_ops *o = m->ops;
    const pn_ace_dit_layer *L = &m->layer[l];
    const int S = r->S, H = m->hidden;
    pn_dit_attn_shape sh = { S, c->rows, m->heads, m->kv_heads, m->head_dim, -1, NULL, 0.0f };
    return o->rms_norm(BE, r->n, r->h, L->ca_norm, S, H, m->eps) || o->gemm(BE, r->q, r->n, &L->ca.q, S) ||
                   o->head_rms_norm(BE, r->q, L->ca.q_norm, S, m->heads, m->head_dim, m->eps) ||
                   o->attn(BE, r->att, r->q, c->k[l], c->v[l], &sh) || o->gemm(BE, r->o, r->att, &L->ca.o, S) ||
                   o->add(BE, r->h, r->o, (size_t)S * H)
               ? -1
               : 0;
}

static int layer(const pn_ace_dit *m, int l, const pn_ace_dit_cond *c, pn_ace_dit_run *r, pn_ace_dit_dump_fn dump,
                 void *user)
{
    const pn_dit_ops *o = m->ops;
    const pn_ace_dit_layer *L = &m->layer[l];
    const int S = r->S, H = m->hidden;
    const size_t base = (size_t)l * 6 * H;  /* shift, scale, gate, c_shift, c_scale, c_gate */
    if (o->rms_norm(BE, r->n, r->h, L->sa_norm, S, H, m->eps) ||
        o->modulate(BE, r->n, r->vec[0], base + H, r->vec[0], base, 1, S, H))
        return -1;
    if (l == 0)
        dump_buf(m, r->n, 0, S, H, "layer0_sa_input", dump, user);
    if (self_attn(m, l, r, dump, user))
        return -1;
    if (l == 0)
        dump_buf(m, r->o, 0, S, H, "layer0_sa_output", dump, user);
    if (o->gated_add(BE, r->h, r->o, r->vec[0], base + 2 * (size_t)H, 0, S, H))
        return -1;
    if (l == 0)
        dump_buf(m, r->h, 0, S, H, "layer0_after_self_attn", dump, user);
    if (cross_attn(m, l, c, r))
        return -1;
    if (l == 0)
        dump_buf(m, r->h, 0, S, H, "layer0_after_cross_attn", dump, user);
    const size_t n_ff = (size_t)S * m->inter;
    return o->rms_norm(BE, r->n, r->h, L->mlp_norm, S, H, m->eps) ||
                   o->modulate(BE, r->n, r->vec[0], base + 4 * (size_t)H, r->vec[0], base + 3 * (size_t)H, 1, S, H) ||
                   o->gemm(BE, r->g, r->n, &L->gate, S) || o->gemm(BE, r->u, r->n, &L->up, S) ||
                   o->swiglu(BE, r->g, r->g, r->u, n_ff) || o->gemm(BE, r->o, r->g, &L->down, S) ||
                   o->gated_add(BE, r->h, r->o, r->vec[0], base + 5 * (size_t)H, 0, S, H)
               ? -1
               : 0;
}

static void dump_host(const char *name, const float *d, int rows, int cols, pn_ace_dit_dump_fn dump, void *user)
{
    if (dump)
        dump(name, d, rows, cols, user);
}

/* temb / tproj for t (time_embed(t) + time_embed_r(0)), the per-layer adaLN rows and the output shift / scale. */
static int modulation(const pn_ace_dit *m, pn_ace_dit_run *r, float t, pn_ace_dit_dump_fn dump, void *user)
{
    const int H = m->hidden;
    float *temb = malloc(sizeof(float) * 9 * (size_t)H), *tproj = temb + H, *out = tproj + 6 * (size_t)H;
    int rc = !temb || pn_ace_dit_time(m, &m->te_t, t, temb, tproj);
    if (!rc) {
        dump_host("temb_t", temb, 1, H, dump, user);
        for (int j = 0; j < H; j++)
            temb[j] += m->temb_r[j];
        for (int j = 0; j < 6 * H; j++)
            tproj[j] += m->tproj_r[j];
        dump_host("temb", temb, 1, H, dump, user);
        dump_host("tproj", tproj, 6, H, dump, user);
        for (int l = 0; l < m->layers; l++)
            for (int j = 0; j < 6 * H; j++)
                r->adaln[(size_t)l * 6 * H + j] = m->layer[l].sst[j] + tproj[j];
        for (int j = 0; j < H; j++) {
            out[j] = m->out_sst[j] + temb[j];
            out[H + j] = m->out_sst[H + j] + temb[j];
        }
        rc = m->ops->upload(BE, r->vec[0], 0, r->adaln, (size_t)m->layers * 6 * H) ||
             m->ops->upload(BE, r->vec[1], 0, out, 2 * (size_t)H);
    }
    free(temb);
    return rc ? -1 : 0;
}

int pn_ace_dit_forward(const pn_ace_dit *m, const pn_ace_dit_cond *c, pn_ace_dit_run *r, const float *x_in, float t,
                       float *v, pn_ace_dit_dump_fn dump, void *user)
{
    const pn_dit_ops *o = m->ops;
    const int S = r->S, H = m->hidden, P = m->patch;
    if (!c || c->rows <= 0 || modulation(m, r, t, dump, user))
        return -1;
    const size_t n_in = (size_t)S * P * m->in_ch;
    memcpy(r->host_in, x_in, (size_t)r->T * m->in_ch * sizeof(float));
    memset(r->host_in + (size_t)r->T * m->in_ch, 0, (n_in - (size_t)r->T * m->in_ch) * sizeof(float));
    dump_host("proj_in_input", r->host_in, r->T, m->in_ch, dump, user);
    if (o->upload(BE, r->xin, 0, r->host_in, n_in) || o->gemm(BE, r->h, r->xin, &m->proj_in, S))
        return -1;
    dump_buf(m, r->h, 0, S, H, "hidden_after_proj_in", dump, user);
    dump_buf(m, c->enc, 0, c->rows, H, "enc_after_cond_emb", dump, user);
    for (int l = 0; l < m->layers; l++) {
        if (layer(m, l, c, r, dump, user))
            return -1;
        if (dump && (l % 6 == 0 || l == m->layers - 1)) {
            char name[40];
            snprintf(name, sizeof(name), "hidden_after_layer%d", l);
            dump_buf(m, r->h, 0, S, H, name, dump, user);
        }
    }
    if (o->rms_norm(BE, r->n, r->h, m->norm_out, S, H, m->eps) || o->modulate(BE, r->n, r->vec[1], H, r->vec[1], 0, 1, S, H) ||
        o->gemm(BE, r->out, r->n, &m->proj_out, S) ||
        o->download(BE, r->host_out, r->out, 0, (size_t)S * P * m->out_ch))
        return -1;
    memcpy(v, r->host_out, (size_t)r->T * m->out_ch * sizeof(float));
    return 0;
}
