/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   tts_model.c
 * @brief  The public narration calls (include/moltra.h) on a model pn_load opened: a speech
 *         model's weights are its pn_tts (tts_open.c); any other model is refused with a reason.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../core/engine.h"
#include "tts.h"

static double now_s(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static pn_tts *speech_of(const pn_model *m)
{
    return m && m->config.arch == PN_ARCH_KOKORO ? (pn_tts *)m->weights : NULL;
}

int pn_tts_synthesize(pn_model *m, const char *text, const pn_tts_opts *o, pn_tts_chunk_fn on_chunk, void *user,
                      pn_tts_result *out, char *err, size_t err_cap)
{
    static const pn_tts_opts defaults;
    pn_tts *t = speech_of(m);

    memset(out, 0, sizeof(*out));
    if (!t) {
        snprintf(err, err_cap, "not a speech model");
        return -1;
    }
    if (!text) {
        snprintf(err, err_cap, "no text");
        return -1;
    }
    double t0 = now_s();
    int rc = pn_tts_run(t, text, o ? o : &defaults, on_chunk, user, out, err, err_cap);

    /* the loaded row's speed (model_stats.h): wall seconds per second of audio, noted for a whole request only */
    if (rc == 0 && out->rate > 0)
        pn_model_note_audio(m, now_s() - t0, (double)out->n / out->rate);
    return rc;
}

int pn_tts_voices(const pn_model *m, char ***ids, size_t *n)
{
    const pn_tts *t = speech_of(m);
    const char **presets;
    size_t count;

    *ids = NULL;
    *n = 0;
    if (!t)
        return -1;
    if (pn_tts_presets(t, &presets, &count) != 0 || count == 0)
        return 0;
    if (!(*ids = calloc(count, sizeof(char *))))
        return -1;
    for (size_t i = 0; i < count; i++) {
        if (!((*ids)[i] = strdup(presets[i]))) {
            while (i--)
                free((*ids)[i]);
            free(*ids);
            *ids = NULL;
            return -1;
        }
    }
    *n = count;
    return 0;
}
