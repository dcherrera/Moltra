/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   speech_engine.c
 * @brief  The engine's speech backend: the public narration calls (include/moltra.h) on a model
 *         pn_load opened. A model speaks when pn_tts_voices accepts it.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include <stdlib.h>

#include "speech_backend.h"
#include "../models/tts.h"

static int engine_is_speech(const pn_model *model)
{
    char **ids = NULL;
    size_t n = 0;

    if (pn_tts_voices(model, &ids, &n) != 0)
        return 0;
    for (size_t i = 0; i < n; i++)
        free(ids[i]);
    free(ids);
    return 1;
}

static const pn_speech_backend k_engine = { engine_is_speech, NULL, pn_tts_voices, pn_tts_synthesize,
                                            pn_tts_result_free, NULL /* encode: comes with pn_voice_encode */,
                                            pn_tts_model_sessions };

const pn_speech_backend *oai_speech_engine_backend(void)
{
    return &k_engine;
}
