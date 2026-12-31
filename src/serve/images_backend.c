/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   images_backend.c
 * @brief  The process-wide image backend (see images_backend.h).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "images_backend.h"

static const pn_images_backend *g_backend;

void oai_images_set_backend(const pn_images_backend *backend)
{
    g_backend = backend;
}

const pn_images_backend *oai_images_backend(void)
{
    return g_backend;
}

int oai_images_model_makes_images(const pn_model *model)
{
    return g_backend && g_backend->is_image_model && model && g_backend->is_image_model(model);
}
