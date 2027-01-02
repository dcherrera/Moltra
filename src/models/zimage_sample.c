/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_sample.c
 * @brief  Z-Image's use of the shared sampler: the shifted flow table, the DiT's raw output
 *         negated into the velocity, the Euler loop from seeded noise, the decode to RGB; one step
 *         from a given latent (G1a's per-step gate).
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

int zim_img2img_start(const zim_model *m, double strength) {
    if (!m || !(strength > 0.0))
        return -1;
    const double t = (double)(m->steps + 1), v = t - t * (strength < 1.0 ? strength : 1.0);
    const int start = v > 0 ? (int)v : 0;
    return start < m->steps ? start : m->steps;
}

void zim_mask_to_latent(const uint8_t *mask, int w, int h, float *out) {
    for (int i = 0; i < h / 8; i++)
        for (int j = 0; j < w / 8; j++)
            out[(size_t)i * (w / 8) + j] = mask[(size_t)(8 * i) * w + 8 * j] ? 1.0f : 0.0f;
}

void zim_inpaint_paste(uint8_t *rgb, const uint8_t *init, const uint8_t *mask, int w, int h, int feather) {
    if (!rgb || !init || !mask || w < 1 || h < 1)
        return;
    /* chessboard distance from each repainted pixel to the nearest kept one (two passes) */
    int *d = malloc((size_t)w * h * sizeof(int));
    if (!d)
        return;
    const int far = w + h;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            int v = mask[(size_t)y * w + x] ? far : 0;
            for (int dy = -1; v && dy <= 0; dy++)
                for (int dx = -1; dx <= 1 && !(dy == 0 && dx >= 0); dx++)
                    if (y + dy >= 0 && x + dx >= 0 && x + dx < w && d[(size_t)(y + dy) * w + x + dx] + 1 < v)
                        v = d[(size_t)(y + dy) * w + x + dx] + 1;
            d[(size_t)y * w + x] = v;
        }
    for (int y = h - 1; y >= 0; y--)
        for (int x = w - 1; x >= 0; x--) {
            int v = d[(size_t)y * w + x];
            for (int dy = 0; v && dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++)
                    if (!(dy == 0 && dx <= 0) && y + dy < h && x + dx >= 0 && x + dx < w &&
                        d[(size_t)(y + dy) * w + x + dx] + 1 < v)
                        v = d[(size_t)(y + dy) * w + x + dx] + 1;
            d[(size_t)y * w + x] = v;
        }
    for (size_t i = 0; i < (size_t)w * h; i++) {
        if (d[i] == 0) {
            memcpy(rgb + 3 * i, init + 3 * i, 3);
        } else if (d[i] <= feather) {
            const int a = d[i], b = feather + 1;   /* weight of the generated pixel: a / b */
            for (int c = 0; c < 3; c++)
                rgb[3 * i + c] = (uint8_t)((rgb[3 * i + c] * a + init[3 * i + c] * (b - a) + b / 2) / b);
        }
    }
    free(d);
}

typedef struct {
    zim_model *m;
    const zim_sample_req *req;
    int lh, lw;
    float *x;          /* the latent being sampled */
    const float *noise;
    const pn_diff_sigmas *sig;
    int start;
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
    const zim_sample_req *r = c->req;
    if (r->init && r->mask) {
        /* inpaint: kept latents = the init noised to the next sigma (the init itself at the end) */
        const int next = c->start + done;
        const float sn = next < c->sig->n ? c->sig->sigma[next] : 0.0f;
        const size_t hw = (size_t)c->lh * c->lw;
        for (size_t i = 0; i < c->n; i++) {
            const float mk = r->mask[i % hw];
            const float ip = next < c->sig->n ? sn * c->noise[i] + (1.0f - sn) * r->init[i] : r->init[i];
            c->x[i] = (1.0f - mk) * ip + mk * c->x[i];
        }
    }
    return c->req->on_step ? c->req->on_step(done, total, c->x, c->n, c->req->user) : 0;
}

/* The caption and size a request needs: sizes multiples of 8 * patch. */
static int req_ok(const zim_model *m, const zim_sample_req *req) {
    const int f = m ? 8 * m->patch : 0;
    return m && req && req->cap && req->n_cap >= 1 && req->width >= f && req->height >= f && req->width % f == 0 &&
           req->height % f == 0;
}

static int stop_after_one(int done, int total, void *user) {
    (void)done, (void)total, (void)user;
    return 1;
}

int zim_sample_step(zim_model *m, const zim_sample_req *req, int k, const float *x, float *out) {
    if (!req_ok(m, req) || !x || !out)
        return -1;
    sample_ctx c = { .m = m, .req = req, .lh = req->height / 8, .lw = req->width / 8 };
    c.n = (size_t)m->in_ch * c.lh * c.lw;
    pn_diff_sigmas sig;
    float *v = malloc(c.n * sizeof(float));
    int rc = v && zim_sigmas(m, &sig) == 0 && k >= 0 && k < sig.n ? 0 : -1;
    if (rc == 0) {   /* the loop from step k, stopped after its first step */
        memcpy(out, x, c.n * sizeof(float));
        rc = pn_diff_sample_euler(out, c.n, &sig, k, velocity, &c, v, stop_after_one, NULL) == PN_DIFF_CANCELLED ? 0 : -1;
    }
    free(v);
    return rc;
}

int zim_sample(zim_model *m, const zim_sample_req *req, float *latent_out, uint8_t *rgb_out) {
    if (!req_ok(m, req) || (req->mask && !req->init))
        return -1;
    sample_ctx c = { .m = m, .req = req, .lh = req->height / 8, .lw = req->width / 8 };
    c.n = (size_t)m->in_ch * c.lh * c.lw;
    pn_diff_sigmas sig;
    float *x = malloc(c.n * sizeof(float)), *v = malloc(c.n * sizeof(float)), *noise = malloc(c.n * sizeof(float));
    float *img = malloc((size_t)3 * req->width * req->height * sizeof(float));
    int rc = x && v && noise && img && zim_sigmas(m, &sig) == 0 ? 0 : -1;
    if (rc == 0 && req->noise) {
        memcpy(noise, req->noise, c.n * sizeof(float));
    } else if (rc == 0) {
        pn_diff_rng rng;
        pn_diff_rng_seed(&rng, req->seed);
        pn_diff_rng_randn(&rng, noise, c.n, 0);
    }
    /* text-to-image starts at sigma 1 from the noise; image-to-image at the strength's step, the init
     * latent noised to that sigma (sigma * noise + (1 - sigma) * init) */
    c.start = req->init ? zim_img2img_start(m, req->strength) : 0;
    rc = rc ? rc : c.start < 0 ? -1 : 0;
    if (rc == 0 && req->init)
        for (size_t i = 0; i < c.n; i++)
            x[i] = sig.sigma[c.start] * noise[i] + (1.0f - sig.sigma[c.start]) * req->init[i];
    else if (rc == 0)
        memcpy(x, noise, c.n * sizeof(float));
    c.x = x, c.noise = noise, c.sig = &sig;
    if (rc == 0) {
        const int s = pn_diff_sample_euler(x, c.n, &sig, c.start, velocity, &c, v, observe, &c);
        rc = s == PN_DIFF_OK ? 0 : s == PN_DIFF_CANCELLED ? -2 : -1;
    }
    if (rc == 0 && latent_out)
        memcpy(latent_out, x, c.n * sizeof(float));
    if (rc == 0 && rgb_out) {
        rc = zim_vae_decode(m, x, c.lh, c.lw, img);
        if (rc == 0)
            pn_rgb_from_planar(img, req->width, req->height, rgb_out);
    }
    free(x), free(v), free(noise), free(img);
    return rc;
}
