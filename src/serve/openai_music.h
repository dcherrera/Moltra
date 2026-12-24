/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   openai_music.h
 * @brief  POST /v1/audio/generations: a song (prompt, lyrics, length) from a music model.
 *         JSON in (music_request.h); a json body with base64 audio, the raw audio file, or an
 *         SSE stream of progress events out.
 *
 * The route knows nothing about music models: a music backend does the work (plan, condition,
 * diffuse, decode, then encode the PCM as FLAC / WAV / MP3). The engine installs its backend at
 * serve start; tests install a fake one. Without a backend, or for a model the backend does not
 * make music with, the route answers 400 model_not_supported.
 *
 * One request at a time per model (the model's gen_lock: a second request waits); n songs run
 * one after another, song i with seed + i. Without a seed the route draws one, and every song
 * reports its seed, so a song can be made again. Lyrics over PN_MU_LYRICS_MAX_TOKENS tokens
 * (the backend counts) are refused with 413 and the count.
 *
 * stream=true: "event: progress" data {"step","of","stage","index"} as the backend reports,
 * then "event: done" data = the json body, or "event: error" data {"error":{..}}. A request
 * refused before the work starts is a plain HTTP error. The client closing the connection
 * (any output) cancels at the backend's next progress report.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#ifndef PN_SERVE_OPENAI_MUSIC_H
#define PN_SERVE_OPENAI_MUSIC_H

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

#include "../../include/moltra.h"
#include "http_server.h"
#include "model_registry.h"
#include "music_request.h"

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

/** POST /v1/audio/generations. */
void oai_handle_music(int client_fd, mr_registry *reg, const hs_request *req);

/* The model one request runs on (the routed registry entry's pieces). */
typedef struct {
    const char      *name;
    pn_model        *model;
    pn_state        *state;
    pthread_mutex_t *lock;
} oai_music_target;

/**
 * Run a parsed request on target and send the reply. Returns the usage finish word
 * ("stop", "error", "cancelled") and adds the planner tokens to *lm_tokens. Split out so
 * tests drive it without a registry.
 */
const char *oai_music_answer(int client_fd, const oai_music_target *target,
                             const pn_mu_request *mreq, int *lm_tokens);

#endif /* PN_SERVE_OPENAI_MUSIC_H */
