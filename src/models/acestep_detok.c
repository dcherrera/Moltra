/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_detok.c
 * @brief  ACE-Step LM codes -> 25 Hz hints (the FSQ detokenizer) and the DiT's context latents (see acestep_cond.h).
 *         Every code's `pool` patches run as one batch; attention stays inside each code's group.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <stdlib.h>
#include <string.h>

#include "acestep_cond.h"
#include "acestep_fsq.h"

#define BE (c->ops->backend)

int pn_ace_cond_detok(const pn_ace_cond *c, const int *codes, int n, float *hints, pn_ace_dump_fn dump, void *user)
{
    const pn_dit_ops *o = c->ops;
    const size_t H = c->hidden, rows = (size_t)n * c->pool;
    if (n <= 0)
        return -1;
    float *fsq = malloc(sizeof(float) * (size_t)n * PN_ACE_FSQ_DIMS), *emb = malloc(sizeof(float) * n * H);
    float *x = malloc(sizeof(float) * rows * H);
    pn_dit_buf *in = o->alloc(BE, (size_t)n * PN_ACE_FSQ_DIMS), *qz = o->alloc(BE, n * H), *e = o->alloc(BE, n * H);
    pn_dit_buf *h = o->alloc(BE, rows * H), *out = o->alloc(BE, rows * c->latent_ch);
    int rc = !fsq || !emb || !x || !in || !qz || !e || !h || !out;
    for (int i = 0; !rc && i < n; i++)
        rc = pn_ace_fsq_decode(codes[i], fsq + (size_t)i * PN_ACE_FSQ_DIMS);
    if (!rc)
        rc = o->upload(BE, in, 0, fsq, (size_t)n * PN_ACE_FSQ_DIMS) || o->gemm(BE, qz, in, &c->fsq_out, n) ||
             o->gemm(BE, e, qz, &c->detok.embed, n) || o->download(BE, emb, e, 0, n * H);
    if (!rc) {
        /* each code's embedding repeated over its patches, + the per-patch special token */
        for (size_t r = 0; r < rows; r++)
            for (size_t j = 0; j < H; j++)
                x[r * H + j] = emb[(r / c->pool) * H + j] + c->special[(r % c->pool) * H + j];
        rc = o->upload(BE, h, 0, x, rows * H) || pn_ace_cond_layers(c, &c->detok, h, (int)rows, c->pool, x) ||
             o->upload(BE, h, 0, x, rows * H) || o->gemm(BE, out, h, &c->detok_out, (int)rows) ||
             o->download(BE, hints, out, 0, rows * c->latent_ch);
    }
    if (!rc && dump)
        dump("detok_output", hints, (int)rows, c->latent_ch, user);
    free(fsq);
    free(emb);
    free(x);
    pn_dit_buf *all[] = { in, qz, e, h, out };
    for (int i = 0; i < 5; i++)
        if (all[i])
            o->free_buf(BE, all[i]);
    return rc ? -1 : 0;
}

int pn_ace_cond_context(const pn_ace_cond *c, const float *hints, int n_hints, int T, float *ctx)
{
    const int L = c->latent_ch;
    if (T <= 0 || T > c->silence_frames)
        return -1;
    const int nh = hints ? n_hints : 0;
    for (int t = 0; t < T; t++) {  /* past the hints, the silence latent from its start (acestep.cpp) */
        const float *src = t < nh ? hints + (size_t)t * L : c->silence + (size_t)(t - nh) * L;
        memcpy(ctx + (size_t)t * 2 * L, src, (size_t)L * sizeof(float));
        for (int j = 0; j < L; j++)
            ctx[(size_t)t * 2 * L + L + j] = 1.0f;
    }
    return 0;
}
