/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   speech_backend.c
 * @brief  The process-wide speech backend (see speech_backend.h).
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "speech_backend.h"

static const pn_speech_backend *g_backend;

void oai_speech_set_backend(const pn_speech_backend *backend)
{
    g_backend = backend;
}

const pn_speech_backend *oai_speech_backend(void)
{
    return g_backend;
}

int oai_speech_model_speaks(const pn_model *model)
{
    return g_backend && g_backend->is_speech && model && g_backend->is_speech(model);
}

int oai_speech_model_clones(const pn_model *model)
{
    return oai_speech_model_speaks(model) && g_backend->encode && g_backend->clones && g_backend->clones(model);
}
