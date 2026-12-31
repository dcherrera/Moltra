/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   images_engine.c
 * @brief  The engine's image backend: pn_image_generate (include/moltra.h) on a model pn_load opened. A model
 *         makes images when it reports PN_CAP_IMAGE.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "images_backend.h"

static int engine_is_image_model(const pn_model *model)
{
    return (pn_model_caps(model) & PN_CAP_IMAGE) != 0;
}

/* The route checked every field first, so a refusal here is the model failing: 500. */
static int engine_generate(pn_model *model, const pn_image_opts *opts, pn_image_step_fn on_step, void *user,
                           pn_image_result *out, char *err, size_t err_cap)
{
    int rc = pn_image_generate(model, opts, on_step, user, out, err, err_cap);
    return rc == 0 ? PN_IMAGES_OK : rc == 1 ? PN_IMAGES_ESTOPPED : PN_IMAGES_ESERVER;
}

static long engine_max_pixels(const pn_model *model)
{
    return pn_image_max_pixels(model);
}

static const pn_images_backend k_engine = { engine_is_image_model, engine_max_pixels, engine_generate };

const pn_images_backend *oai_images_engine_backend(void)
{
    return &k_engine;
}
