/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_sample.c
 * @brief  Z-Image's use of the shared sampler: the shifted flow table, the DiT's raw output
 *         negated into the velocity, the Euler loop from seeded noise, the decode to RGB.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "zimage.h"

#include <stdlib.h>
#include <string.h>

#include "../diffusion/pn_diff_rng.h"
#include "../diffusion/pn_diff_sampler.h"
#include "../image/rgb.h"

int zim_sigmas(const zim_model *m, pn_diff_sigmas *out) {
    return m && out ? pn_diff_sched_flow(m->steps, (double)m->sched_shift, out) : -1;
}

typedef struct {
    zim_model *m;
    const zim_sample_req *req;
    int lh, lw;
    const float *x;   /* the latent being sampled (for the observer) */
    size_t n;
} sample_ctx;

/* v = -DiT(x, sigma): the model predicts the negated flow velocity. */
static int velocity(const float *x, float sigma, int step, float *v_out, void *user) {
    (void)step;
    sample_ctx *c = user;
    if (zim_dit_forward(c->m, x, c->lh, c->lw, sigma, c->req->cap, c->req->n_cap, v_out) != 0)
        return -1;
    for (size_t i = 0; i < c->n; i++)
        v_out[i] = -v_out[i];
    return 0;
}

static int observe(int done, int total, void *user) {
    sample_ctx *c = user;
    return c->req->on_step ? c->req->on_step(done, total, c->x, c->n, c->req->user) : 0;
}

int zim_sample(zim_model *m, const zim_sample_req *req, float *latent_out, uint8_t *rgb_out) {
    const int f = m ? 8 * m->patch : 0;
    if (!m || !req ||!req->cap || req->n_cap < 1 || req->width < f || req->height < f || req->width % f ||
        req->height % f)
        return -1;
    sample_ctx c = { m, req, req->height / 8, req->width / 8, NULL, 0 };
    c.n = (size_t)m->in_ch * c.lh * c.lw;
    pn_diff_sigmas sig;
    float *x = malloc(c.n * sizeof(float)), *v = malloc(c.n * sizeof(float));
    float *img = malloc((size_t)3 * req->width * req->height * sizeof(float));
    int rc = x && v && img && zim_sigmas(m, &sig) == 0 ? 0 : -1;
    if (rc == 0 && req->noise) {
        memcpy(x, req->noise, c.n * sizeof(float));
    } else if (rc == 0) {
        pn_diff_rng rng;
        pn_diff_rng_seed(&rng, req->seed);
        pn_diff_rng_randn(&rng, x, c.n, 0);
    }
    c.x = x;
    if (rc == 0) {
        const int s = pn_diff_sample_euler(x, c.n, &sig, 0, velocity, &c, v, observe, &c);
        rc = s == PN_DIFF_OK ? 0 : s == PN_DIFF_CANCELLED ? -2 : -1;
    }
    if (rc == 0 && latent_out)
        memcpy(latent_out, x, c.n * sizeof(float));
    if (rc == 0 && rgb_out) {
        rc = zim_vae_decode(m, x, c.lh, c.lw, img);
        if (rc == 0)
            pn_rgb_from_planar(img, req->width, req->height, rgb_out);
    }
    free(x), free(v), free(img);
    return rc;
}
