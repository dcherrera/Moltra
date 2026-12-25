/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   music_backend.c
 * @brief  The process-wide music backend (see music_backend.h).
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "music_backend.h"

static const pn_music_backend *g_backend;

void oai_music_set_backend(const pn_music_backend *backend)
{
    g_backend = backend;
}

const pn_music_backend *oai_music_backend(void)
{
    return g_backend;
}

int oai_music_model_makes_music(const pn_model *model)
{
    return g_backend && g_backend->is_music && model && g_backend->is_music(model);
}
