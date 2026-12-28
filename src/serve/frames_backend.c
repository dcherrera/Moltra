/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   frames_backend.c
 * @brief  The process-wide frame-interpolation backend (see frames_backend.h).
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "frames_backend.h"

static const pn_frames_backend *g_backend;

void oai_frames_set_backend(const pn_frames_backend *backend)
{
    g_backend = backend;
}

const pn_frames_backend *oai_frames_backend(void)
{
    return g_backend;
}

int oai_frames_model_interpolates(const pn_model *model)
{
    return g_backend && g_backend->is_interpolator && model && g_backend->is_interpolator(model);
}
