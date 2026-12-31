/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   images_request.h
 * @brief  The wire half of POST /v1/images/generations (json) and /v1/images/edits (multipart): read the
 *         fields, load the PNG image and mask, write the response body. No model, no registry: the handler
 *         (openai_images.h) runs the image backend in between.
 *
 * @status None
 * @issues None
 * @todo   None
 *
 * Generations (json): `prompt` (required), `model`, `n` (1..4), `size` ("WxH", default 512x512),
 * `response_format` ("b64_json", the default and the only one; "url" is refused), `output_format` ("png" only),
 * extensions `seed` (0 .. 2^53-1; absent = random, echoed back) and `steps` (the model's own only).
 * Edits (multipart/form-data): `image` (a PNG, required), `mask` (a PNG of the image's size: alpha 0 or white =
 * repaint), `prompt` (required), `model`, `n`, `size` (default: the image's own, scaled down to fit the model, floored to 16), `strength`
 * (extension, (0, 1]; default 0.6, 1.0 with a mask), `seed`, `response_format`, `output_format`. No mask =
 * image-to-image; a mask = inpaint. Sizes: multiples of 16, 256..1536 per side, at most the model's pixels.
 * Unknown fields are ignored. Refusals are 400 with the field named.
 */
#ifndef PN_SERVE_IMAGES_REQUEST_H
#define PN_SERVE_IMAGES_REQUEST_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "multipart.h"

#define PN_IM_N_MAX 4
#define PN_IM_SIDE_MIN 256
#define PN_IM_SIDE_MAX 1536
#define PN_IM_PIXELS_MAX ((long)PN_IM_SIDE_MAX * PN_IM_SIDE_MAX)   /* without a backend limit */
#define PN_IM_PROMPT_MAX 4000                                     /* bytes */
#define PN_IM_MODEL_MAX 256
#define PN_IM_SEED_MAX 9007199254740991.0                         /* 2^53 - 1: a json number holds each */
#define PN_IM_DEFAULT_SIDE 512
#define PN_IM_BODY_MAX ((size_t)40 * 1024 * 1024)                 /* an edit's body: 40 MB */

typedef struct {
    char        model[PN_IM_MODEL_MAX];  /* "" when absent */
    char        prompt[PN_IM_PROMPT_MAX + 1];
    int         n;
    int         width, height;           /* 0 0: the default (generations) or the image's (edits) */
    bool        has_seed;
    uint64_t    seed;
    int         steps;                   /* 0 = the model's */
    double      strength;                /* 0 = the default */
    bool        edit;                    /* /v1/images/edits */
    pn_mp_span  png, mask;               /* edits: the files, pointing into the request body (mask.ptr NULL) */
} pn_im_request;

/* Why a request was refused: the HTTP status and the OpenAI error triple. */
typedef struct {
    int         status;
    const char *code;
    const char *param;                   /* the offending field, or NULL */
    const char *message;
} pn_im_refusal;

/**
 * Read a generations json body. 0 with *req filled, or -1 with *why.
 *
 * Thread-safe: yes  Reentrant: yes  Signal-safe: no
 */
int pn_im_generation_parse(const char *body, size_t len, pn_im_request *req, pn_im_refusal *why);

/**
 * Read the fields of an edits form. 0 with *req filled (its files point into the form's body), or -1 with *why.
 *
 * Thread-safe: yes  Reentrant: yes  Signal-safe: no
 */
int pn_im_edit_parse(const pn_mp_form *form, pn_im_request *req, pn_im_refusal *why);

/* An edit's decoded image and mask (pn_im_inputs_free). */
typedef struct {
    uint8_t *rgb;                        /* width * height * 3 */
    uint8_t *mask;                       /* width * height, 1 = repaint; NULL without a mask */
    int      width, height;
} pn_im_inputs;

/**
 * Decode an edit's image (and mask: alpha 0 or white = repaint, the image's size). Sides 1..8192, read from
 * the PNG header first. 0 with *out filled, or -1 with *why (nothing to free).
 *
 * Thread-safe: yes  Reentrant: yes  Signal-safe: no
 */
int pn_im_inputs_load(const pn_im_request *req, pn_im_inputs *out, pn_im_refusal *why);

/** Free what pn_im_inputs_load allocated. NULL-safe. */
void pn_im_inputs_free(pn_im_inputs *in);

/**
 * The size a request runs at: its own, else (edits) the image's, scaled down to fit max_pixels and the side limit
 * (aspect kept) and floored to 16, else the default; then checked: multiples of 16, PN_IM_SIDE_MIN..PN_IM_SIDE_MAX
 * per side, at most max_pixels (<= 0: PN_IM_PIXELS_MAX).
 * 0 with *w, *h, or -1 with *why.
 */
int pn_im_size_resolve(const pn_im_request *req, const pn_im_inputs *in, long max_pixels, int *w, int *h,
                       pn_im_refusal *why);

/* Seconds per part of a request (summed over its n images). */
typedef struct {
    double te_s, enc_s, dit_s, vae_s, png_s;
} pn_im_timings;

/**
 * The json response: {"created":T,"data":[{"b64_json":..,"revised_prompt":null}...],"seed":S,
 * "timings":{..},"usage":{"images":n}} (image i used seed S + i). malloc'd, or NULL.
 */
char *pn_im_response_body(char *const *b64, int n, uint64_t seed, const pn_im_timings *t, long long created);

#endif /* PN_SERVE_IMAGES_REQUEST_H */
