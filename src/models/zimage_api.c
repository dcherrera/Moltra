/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_api.c
 * @brief  pn_image_generate (include/moltra.h) on a Z-Image model pn_load opened: the prompt's caption
 *         features, the init image encoded (image-to-image / inpaint), the steps, the decode, the paste-back
 *         outside an inpaint mask.
 *
 * @status None
 * @issues None
 * @todo   None
 *
 * One image at a time in the process (a K80 die or a Mac runs one model): the requests wait on one lock. A DiT-role
 * model (the k80-stage layout) sends its prompt, init image and final latent to its stage (zim_set_stage).
 * The text encoder stays loaded on a die and is unloaded after each prompt on the CPU (zim_te_resident); a die's
 * size limit follows from it (zim_max_pixels).
 */
#include "zimage.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../../include/moltra.h"
#include "../core/engine.h"
#include "../image/rgb.h"

#define ZIM_API_SIDE_MAX 2048
#ifndef PN_ZIMAGE_API_RED
#define PN_ZIMAGE_API_RED 0   /* red mutations for tests/test_zimage_cuda.c (ZA_RED=N) */
#endif

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int fail(char *err, size_t cap, const char *msg) {
    snprintf(err, cap, "%s", msg);
    return -1;
}

int zim_te_resident(const zim_model *m) {
    const char *keep = getenv("PN_ZIMAGE_TE_RESIDENT");
#if PN_ZIMAGE_API_RED == 1
    return keep && keep[0] ? keep[0] == '1' : 0;   /* red: the die unloads it too */
#else
    return keep && keep[0] ? keep[0] == '1' : zim_on_die(m);
#endif
}

long zim_max_pixels(const zim_model *m) {
    if (!m || !zim_on_die(m) || m->role != ZIM_ROLE_FULL)
        return 0;
    return zim_te_resident(m) ? 512L * 512 : 1024L * 1024;
}

static int bad_opts(const zim_model *m, const pn_image_opts *o, char *err, size_t cap) {
    if (!o || !o->prompt || !o->prompt[0])
        return fail(err, cap, "the prompt is required");
    if (o->width < 16 || o->height < 16 || o->width % 16 || o->height % 16 || o->width > ZIM_API_SIDE_MAX ||
        o->height > ZIM_API_SIDE_MAX)
        return fail(err, cap, "the size must be multiples of 16, 16 to 2048 per side");
    const long max = zim_max_pixels(m);
    if (max && (long)o->width * o->height > max) {
        snprintf(err, cap, "this model makes at most %ld pixels an image here", max);
        return -1;
    }
    if (o->steps != 0 && o->steps != m->steps) {
        snprintf(err, cap, "this model takes %d steps", m->steps);
        return -1;
    }
    if (o->mask && !o->init_rgb)
        return fail(err, cap, "a mask needs an init image");
    if (o->init_rgb && (o->init_w < 1 || o->init_h < 1 || o->init_w > 8192 || o->init_h > 8192))
        return fail(err, cap, "the init image size is out of range");
    if (o->init_rgb && o->strength != 0.0 && !(o->strength > 0.0 && o->strength <= 1.0))
        return fail(err, cap, "strength must be in (0, 1]");
    return 0;
}

typedef struct {
    pn_image_step_fn fn;
    void *user;
    int start, cancelled;
} step_ctx;

static int on_step(int done, int total, const float *latent, size_t n, void *user) {
    (void)latent, (void)n, (void)total;
    step_ctx *s = user;
    if (s->fn && s->fn(s->start + done, s->start + total, s->user) != 0)
        return s->cancelled = 1;
    return 0;
}

/* The init at w x h (RGB, resized when it is not) and, with a mask, the full-size 0/1 repaint mask. */
static int prepare_init(const pn_image_opts *o, int w, int h, uint8_t **rgb, uint8_t **mask) {
    const size_t np = (size_t)w * h, sp = (size_t)o->init_w * o->init_h;
    *rgb = malloc(np * 3);
    *mask = o->mask ? malloc(np) : NULL;
    uint8_t *src = o->mask ? malloc(sp) : NULL;
    int rc = *rgb && (!o->mask || (*mask && src)) ? 0 : -1;
    if (rc == 0)
        rc = pn_u8_resize_lanczos(o->init_rgb, o->init_w, o->init_h, 3, *rgb, w, h);
    for (size_t i = 0; rc == 0 && src && i < sp; i++)
        src[i] = o->mask[i] ? 255 : 0;
    if (rc == 0 && src)
        rc = pn_u8_resize_lanczos(src, o->init_w, o->init_h, 1, *mask, w, h);
    for (size_t i = 0; rc == 0 && *mask && i < np; i++)
        (*mask)[i] = (*mask)[i] >= 128;   /* binarised at 0.5, as diffusers' mask processor */
    free(src);
    return rc;
}

static int run(zim_model *m, const pn_image_opts *o, step_ctx *sc, pn_image_result *out, char *err, size_t cap) {
    const int w = o->width, h = o->height, lh = h / 8, lw = w / 8;
    const size_t ln = (size_t)m->in_ch * lh * lw, np = (size_t)w * h;
    float *cap_rows = NULL, *init_lat = NULL, *mask_lat = NULL, *lat = malloc(ln * sizeof(float));
    float *img = malloc(np * 3 * sizeof(float));
    uint8_t *init_rgb = NULL, *mask_full = NULL, *rgb = malloc(np * 3);
    int n_cap = 0, rc = lat && img && rgb ? 0 : fail(err, cap, "out of memory");
    double t0 = now_s();
    const zim_stage *st = zim_stage_of(m);
    if (rc == 0 && (st ? st->encode(st->ctx, o->prompt, &cap_rows, &n_cap) : zim_te_encode(m, o->prompt, &cap_rows, &n_cap)) != 0)
        rc = fail(err, cap, st ? "the stage did not encode the prompt" :
                                 "the prompt could not be encoded (too long, or the text encoder failed)");
    if (!st && !zim_te_resident(m))
        zim_te_unload(m);
    out->te_s = now_s() - t0;
    t0 = now_s();
    if (rc == 0 && o->init_rgb) {
        float *planar = malloc(np * 3 * sizeof(float));
        init_lat = malloc(ln * sizeof(float));
        rc = planar && init_lat && prepare_init(o, w, h, &init_rgb, &mask_full) == 0 ? 0 : fail(err, cap, "out of memory");
        if (rc == 0) {
            pn_rgb_to_planar(init_rgb, w, h, planar);
            if ((st ? st->vae_encode(st->ctx, planar, h, w, m->in_ch, init_lat) : zim_vae_encode(m, planar, h, w, init_lat)) != 0)
                rc = fail(err, cap, "the init image could not be encoded (the model needs its VAE encoder)");
        }
        free(planar);
        if (rc == 0 && mask_full && !(mask_lat = malloc((size_t)lh * lw * sizeof(float))))
            rc = fail(err, cap, "out of memory");
        if (rc == 0 && mask_lat)
            zim_mask_to_latent(mask_full, w, h, mask_lat);
    }
    out->enc_s = now_s() - t0;
    zim_sample_req req = { .cap = cap_rows, .n_cap = n_cap, .width = w, .height = h, .seed = o->seed, .init = init_lat,
                           .mask = mask_lat, .on_step = on_step, .user = sc };
    req.strength = o->strength > 0.0 ? o->strength : mask_lat ? 1.0 : 0.6;
    sc->start = init_lat ? zim_img2img_start(m, req.strength) : 0;
    t0 = now_s();
    if (rc == 0) {
        const int s = zim_sample(m, &req, lat, NULL);
        rc = s == 0 ? 0 : s == -2 && sc->cancelled ? 1 : fail(err, cap, "the steps failed");
    }
    out->dit_s = now_s() - t0;
    t0 = now_s();
    if (rc == 0 && (st ? st->vae_decode(st->ctx, lat, m->in_ch, lh, lw, img) : zim_vae_decode(m, lat, lh, lw, img)) != 0)
        rc = fail(err, cap, st ? "the stage did not decode the image" : "the decode failed");
    if (rc == 0) {
        pn_rgb_from_planar(img, w, h, rgb);
        if (mask_full)
            zim_inpaint_paste(rgb, init_rgb, mask_full, w, h, 8);
        *out = (pn_image_result){ rgb, w, h, o->seed, out->te_s, out->enc_s, out->dit_s, now_s() - t0 };
        rgb = NULL;
    }
    free(cap_rows), free(init_lat), free(mask_lat), free(lat), free(img), free(init_rgb), free(mask_full), free(rgb);
    return rc;
}

int pn_image_generate(pn_model *model, const pn_image_opts *opts, pn_image_step_fn on_step_fn, void *user,
                      pn_image_result *out, char *err, size_t err_cap) {
    char dummy[8];
    if (!err || !err_cap)
        err = dummy, err_cap = sizeof(dummy);
    err[0] = 0;
    if (!out)
        return fail(err, err_cap, "no result to fill");
    memset(out, 0, sizeof(*out));
    if (!model || model->config.arch != PN_ARCH_ZIMAGE || !model->weights)
        return fail(err, err_cap, "not an image model");
    zim_model *m = model->weights;
    if (m->role == ZIM_ROLE_STAGE)
        return fail(err, err_cap, "this is a stage: it encodes and decodes for a DiT process, it makes no images");
    if (m->role == ZIM_ROLE_DIT && !zim_stage_of(m))
        return fail(err, err_cap, "this DiT has no stage to encode and decode for it");
    if (bad_opts(m, opts, err, err_cap))
        return -1;
    step_ctx sc = { on_step_fn, user, 0, 0 };
    pthread_mutex_lock(&g_lock);
    const int rc = run(m, opts, &sc, out, err, err_cap);
    pthread_mutex_unlock(&g_lock);
    if (rc != 0)
        memset(out, 0, sizeof(*out));
    return rc;
}

void pn_image_result_free(pn_image_result *r) {
    if (!r)
        return;
    free(r->rgb);
    memset(r, 0, sizeof(*r));
}

long pn_image_max_pixels(const pn_model *model) {
    if (!model || model->config.arch != PN_ARCH_ZIMAGE || !model->weights)
        return 0;
    return zim_max_pixels(model->weights);
}
