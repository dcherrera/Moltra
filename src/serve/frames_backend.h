/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   frames_backend.h
 * @brief  The frame-interpolation backend behind POST /v1/frames/interpolations (openai_frames.h):
 *         the interface an engine installs at serve start (tests install a fake), and the probe the
 *         model listings use for the "interpolation" capability. No serve dependencies, so the
 *         registry links it alone.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#ifndef PN_SERVE_FRAMES_BACKEND_H
#define PN_SERVE_FRAMES_BACKEND_H

#include <stddef.h>
#include <stdint.h>

#include "../../include/moltra.h"

/* Backend return codes */
#define PN_FRAMES_OK 0
#define PN_FRAMES_ESERVER (-1)    /* 500 */
#define PN_FRAMES_ESTOPPED (-2)   /* on_frame asked to stop (client gone) */
#define PN_FRAMES_EINVALID (-4)   /* 400: the model refuses the request (err says why) */

/* One request as the backend gets it: two RGB8 frames of one size and the in-between times. */
typedef struct {
    const uint8_t *rgb0, *rgb1;   /* width * height * 3 bytes each */
    int            width, height;
    const float   *times;         /* each in (0, 1) */
    int            n_times;
    float          scale;         /* 1.0 or 0.5 */
} pn_frames_gen_opts;

/* In-between i at time t (RGB8, valid during the call). Nonzero asks the backend to stop. */
typedef int (*pn_frames_frame_fn)(int i, float t, const uint8_t *rgb, void *user);

typedef struct {
    /* 1 when this model interpolates frames. */
    int (*is_interpolator)(const pn_model *model);
    /* The largest side (pixels) the model takes. Optional (NULL or <= 0: PN_FR_SIDE_MAX). */
    int (*max_side)(const pn_model *model);
    /* Every in-between, in order, to on_frame. Returns a PN_FRAMES_* code; on an error err holds a
     * plain-words reason. *head_s: seconds spent on the keyframes' features, or < 0 when the
     * backend does not split them out. */
    int (*interpolate)(pn_model *model, const pn_frames_gen_opts *opts, pn_frames_frame_fn on_frame,
                       void *user, double *head_s, char *err, size_t err_cap);
} pn_frames_backend;

/** Install (or clear, NULL) the process-wide backend. Call before serving. */
void oai_frames_set_backend(const pn_frames_backend *backend);

/** The installed backend, or NULL. */
const pn_frames_backend *oai_frames_backend(void);

/** 1 when the installed backend interpolates with this model (for capabilities lists). */
int oai_frames_model_interpolates(const pn_model *model);

/** The engine's backend (frames_engine.c): pn_interp_frames on any model reporting PN_CAP_INTERPOLATE. */
const pn_frames_backend *oai_frames_engine_backend(void);

#endif /* PN_SERVE_FRAMES_BACKEND_H */
