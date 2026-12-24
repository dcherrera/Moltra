/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   openai_music.h
 * @brief  POST /v1/audio/generations: a song (prompt, lyrics, length) from a music model.
 *         JSON in (music_request.h); a json body with base64 audio, the raw audio file, or an
 *         SSE stream of progress events out.
 *
 * @status complete
 * @issues None
 * @todo   None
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
 */
#ifndef PN_SERVE_OPENAI_MUSIC_H
#define PN_SERVE_OPENAI_MUSIC_H

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

#include "../../include/moltra.h"
#include "http_server.h"
#include "model_registry.h"
#include "music_backend.h"
#include "music_request.h"

/* pn_music_backend, oai_music_set_backend, oai_music_model_makes_music: music_backend.h. */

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
