/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   music_backend.h
 * @brief  The music backend behind POST /v1/audio/generations (openai_music.h): the interface
 *         an engine installs at serve start (tests install a fake), and the probe the model
 *         listings use for the "music" capability. No serve dependencies, so the registry
 *         links it alone.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#ifndef PN_SERVE_MUSIC_BACKEND_H
#define PN_SERVE_MUSIC_BACKEND_H

#include <stddef.h>
#include <stdint.h>

#include "../../include/moltra.h"

/* Backend return codes */
#define PN_MUSIC_OK 0
#define PN_MUSIC_ESERVER (-1)     /* 500 */
#define PN_MUSIC_ESTOPPED (-2)    /* the progress callback asked to stop (client gone) */
#define PN_MUSIC_EFORMAT (-3)     /* 400: this build cannot encode the response_format */
#define PN_MUSIC_EINVALID (-4)    /* 400: the model refuses the request (err says why) */

/* One song request as the backend gets it (0 / NULL = the model decides). */
typedef struct {
    const char *prompt;
    const char *lyrics;           /* "" = instrumental */
    const char *language;
    const char *key;
    double      duration_s;
    int         bpm;
    int         time_sig;
    uint64_t    seed;
    int         plan;             /* 0: no planner pass */
    int         steps;
    double      shift;
} pn_music_gen_opts;

typedef struct {
    float  *pcm;                  /* interleaved, n_frames x channels (owned by the backend) */
    size_t  n_frames;
    int     channels;
    int     rate;
    int     bpm;                  /* the plan the song was made with; 0 / "" when unknown */
    int     time_sig;
    char    key[32];
    char    language[16];
    int     lm_tokens;            /* planner tokens generated */
} pn_music_gen_result;

/* Progress: stage "plan" | "encode" | "diffuse" | "decode", step done of total. Nonzero asks
 * the backend to stop (return PN_MUSIC_ESTOPPED). */
typedef int (*pn_music_progress_fn)(const char *stage, int done, int total, void *user);

typedef struct {
    /* 1 when this model makes music. */
    int (*is_music)(const pn_model *model);
    /* Lyric tokens as the model counts them (the 413 check), or -1 to skip the check.
     * Optional (NULL: no check). */
    int (*lyric_tokens)(pn_model *model, const char *lyrics);
    /* Make one song. Returns a PN_MUSIC_* code; on an error err holds a plain-words reason. */
    int (*generate)(pn_model *model, pn_state *state, const pn_music_gen_opts *opts,
                    pn_music_progress_fn on_progress, void *user, pn_music_gen_result *out,
                    char *err, size_t err_cap);
    void (*result_free)(pn_music_gen_result *r);
    /* Encode a result as PN_MU_FMT_* into malloc'd *bytes. Returns PN_MUSIC_OK, or
     * PN_MUSIC_EFORMAT / PN_MUSIC_ESERVER with err set. */
    int (*encode)(const pn_music_gen_result *r, int format, unsigned char **bytes, size_t *len,
                  char *err, size_t err_cap);
} pn_music_backend;

/** Install (or clear, NULL) the process-wide backend. Call before serving. */
void oai_music_set_backend(const pn_music_backend *backend);

/** 1 when the installed backend makes music with this model (for capabilities lists). */
int oai_music_model_makes_music(const pn_model *model);

/** The installed backend, or NULL. */
const pn_music_backend *oai_music_backend(void);

#endif /* PN_SERVE_MUSIC_BACKEND_H */
