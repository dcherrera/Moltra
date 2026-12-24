/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   tts_open.c
 * @brief  A loaded speech model (pn_tts): picks the backend for a model file and narrates
 *         through the shared driver (tts.c). Kokoro is the only speech model so far.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>

#include "tts.h"

/* ---- a loaded speech model ------------------------------------------------------------------ */

struct pn_tts {
    pn_tts_backend *b;
};

pn_tts *pn_tts_open(const char *path, char *err, size_t cap)
{
    return pn_tts_open_ops(path, NULL, err, cap);
}

pn_tts *pn_tts_open_ops(const char *path, const struct pn_voc_ops *ops, char *err, size_t cap)
{
    pn_tts *t = calloc(1, sizeof(*t));

    if (!t)
        return snprintf(err, cap, "out of memory"), NULL;
    if (!(t->b = pn_tts_kokoro_backend(path, ops, err, cap))) {
        free(t);
        return NULL;
    }
    return t;
}

void pn_tts_close(pn_tts *t)
{
    if (!t)
        return;
    if (t->b && t->b->close)
        t->b->close(t->b->self);
    free(t->b);
    free(t);
}

const pn_tts_backend *pn_tts_backend_of(pn_tts *t)
{
    return t ? t->b : NULL;
}

int pn_tts_run(pn_tts *t, const char *text, const pn_tts_opts *o, pn_tts_chunk_fn on_chunk, void *user,
               pn_tts_result *out, char *err, size_t cap)
{
    return pn_tts_drive(t->b, text, o, on_chunk, user, out, err, cap);
}

int pn_tts_presets(const pn_tts *t, const char ***ids, size_t *n)
{
    *ids = NULL;
    *n = 0;
    return t->b->voices ? t->b->voices(t->b->self, ids, n) : 0;
}
