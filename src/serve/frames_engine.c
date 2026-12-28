/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   frames_engine.c
 * @brief  The engine's frames backend: pn_interp_frames (include/moltra.h) on a model pn_load opened.
 *         A model interpolates when it reports PN_CAP_INTERPOLATE.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "frames_backend.h"

static int engine_is_interpolator(const pn_model *model)
{
    return (pn_model_caps(model) & PN_CAP_INTERPOLATE) != 0;
}

/* The route checked every field first, so a refusal here is the model failing: 500. The model does not
 * split the keyframes' features out (head_s < 0). */
static int engine_interpolate(pn_model *model, const pn_frames_gen_opts *opts, pn_frames_frame_fn on_frame,
                              void *user, double *head_s, char *err, size_t err_cap)
{
    pn_interp_opts o = { opts->rgb0, opts->rgb1, opts->width, opts->height, opts->times, opts->n_times,
                         opts->scale };
    *head_s = -1.0;
    int rc = pn_interp_frames(model, &o, on_frame, user, err, err_cap);
    return rc == 0 ? PN_FRAMES_OK : rc == 1 ? PN_FRAMES_ESTOPPED : PN_FRAMES_ESERVER;
}

static const pn_frames_backend k_engine = { engine_is_interpolator, NULL, engine_interpolate };

const pn_frames_backend *oai_frames_engine_backend(void)
{
    return &k_engine;
}
