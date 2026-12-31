/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   images_backend.h
 * @brief  The image backend behind POST /v1/images/generations and /v1/images/edits (openai_images.h): the
 *         interface an engine installs at serve start (tests install a fake), and the probe the model listings
 *         use for the "image" capability. No serve dependencies, so the registry links it alone.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_SERVE_IMAGES_BACKEND_H
#define PN_SERVE_IMAGES_BACKEND_H

#include <stddef.h>
#include <stdint.h>

#include "../../include/moltra.h"

/* Backend return codes */
#define PN_IMAGES_OK 0
#define PN_IMAGES_ESERVER (-1)    /* 500 */
#define PN_IMAGES_ESTOPPED (-2)   /* on_step asked to stop (client gone) */
#define PN_IMAGES_EINVALID (-4)   /* 400: the model refuses the request (err says why) */

typedef struct {
    /* 1 when this model makes images. */
    int (*is_image_model)(const pn_model *model);
    /* The most pixels (width * height) one image may have on this model. Optional (NULL or <= 0:
     * PN_IM_PIXELS_MAX). */
    long (*max_pixels)(const pn_model *model);
    /* One image (pn_image_generate's contract): a PN_IMAGES_* code; on an error err holds a plain-words
     * reason. */
    int (*generate)(pn_model *model, const pn_image_opts *opts, pn_image_step_fn on_step, void *user,
                    pn_image_result *out, char *err, size_t err_cap);
} pn_images_backend;

/** Install (or clear, NULL) the process-wide backend. Call before serving. */
void oai_images_set_backend(const pn_images_backend *backend);

/** The installed backend, or NULL. */
const pn_images_backend *oai_images_backend(void);

/** 1 when the installed backend makes images with this model (for capabilities lists). */
int oai_images_model_makes_images(const pn_model *model);

/** The engine's backend (images_engine.c): pn_image_generate on any model reporting PN_CAP_IMAGE. */
const pn_images_backend *oai_images_engine_backend(void);

#endif /* PN_SERVE_IMAGES_BACKEND_H */
