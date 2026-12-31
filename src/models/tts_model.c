/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   tts_model.c
 * @brief  The public narration calls (include/moltra.h) on a model pn_load opened: Kokoro's weights are its
 *         pn_tts (tts_open.c); a Qwen3-TTS model (model->tts) gets a backend over it per call
 *         (tts_qwen3tts.c); any other model is refused with a reason.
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
#include "tts_turns.h"

static double now_s(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* The model's backend: Kokoro's is borrowed (*owned = 0), Qwen3-TTS's is made here (*owned = 1, release it). */
static pn_tts_backend *backend_of(const pn_model *m, int *owned, char *err, size_t cap)
{
    *owned = 0;
    if (m && m->config.arch == PN_ARCH_KOKORO)
        return (pn_tts_backend *)pn_tts_backend_of((pn_tts *)m->weights);
    if (m && m->tts) {
        *owned = 1;
        return pn_tts_qwen3tts_backend((pn_model *)m, err, cap);
    }
    snprintf(err, cap, "not a speech model");
    return NULL;
}

static void release(pn_tts_backend *b, int owned)
{
    if (!owned || !b)
        return;
    if (b->close)
        b->close(b->self);
    free(b);
}

int pn_tts_model_sessions(pn_model *m, int want)
{
    if (!m || m->config.arch != PN_ARCH_KOKORO || !m->weights)
        return 1;
    const pn_tts_backend *b = pn_tts_backend_of((pn_tts *)m->weights);
    return b && b->turns && b->session_new ? pn_tts_turns_cap(b->turns, want) : 1;
}

int pn_tts_synthesize(pn_model *m, const char *text, const pn_tts_opts *o, pn_tts_chunk_fn on_chunk, void *user,
                      pn_tts_result *out, char *err, size_t err_cap)
{
    static const pn_tts_opts defaults;
    int owned;

    memset(out, 0, sizeof(*out));
    pn_tts_backend *b = backend_of(m, &owned, err, err_cap);
    if (!b)
        return -1;
    if (!text) {
        release(b, owned);
        snprintf(err, err_cap, "no text");
        return -1;
    }
    double t0 = now_s();
    int rc = pn_tts_drive(b, text, o ? o : &defaults, on_chunk, user, out, err, err_cap);

    release(b, owned);
    /* the loaded row's speed (model_stats.h): wall seconds per second of audio, noted for a whole request only */
    if (rc == 0 && out->rate > 0)
        pn_model_note_audio(m, now_s() - t0, (double)out->n / out->rate);
    return rc;
}

int pn_tts_voices(const pn_model *m, char ***ids, size_t *n)
{
    char why[256];
    const char **presets = NULL;
    size_t count = 0;
    int owned;

    *ids = NULL;
    *n = 0;
    pn_tts_backend *b = backend_of(m, &owned, why, sizeof(why));
    if (!b)
        return -1;
    if (!b->voices || b->voices(b->self, &presets, &count) != 0 || count == 0) {
        release(b, owned);
        return 0;
    }
    if (!(*ids = calloc(count, sizeof(char *)))) {
        release(b, owned);
        return -1;
    }
    for (size_t i = 0; i < count; i++) {
        if (!((*ids)[i] = strdup(presets[i]))) {
            while (i--)
                free((*ids)[i]);
            free(*ids);
            *ids = NULL;
            release(b, owned);
            return -1;
        }
    }
    *n = count;
    release(b, owned);
    return 0;
}
