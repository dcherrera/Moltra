/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   openai_speech.h
 * @brief  POST /v1/audio/speech (text to narrated audio) and GET /v1/audio/voices?model= (the
 *         preset voices). JSON in (speech_request.h); the encoded file, a chunked stream of it,
 *         or an SSE stream out.
 * @status complete
 * @issues None
 * @todo   None
 * The route knows nothing about speech models: a speech backend does the work (speech_backend.h;
 * the serve installs the engine's at start, tests a fake). A model the backend does not speak
 * with is 400 model_not_supported; a voice the model does not have is 400 with the voices route
 * named; a voice file for a model with preset voices only is 400.
 * One request at a time per model (the model's gen_lock: a second waits). Without a seed the
 * route draws one and reports it (X-Seed, the done event), so the audio can be made again.
 * Output:
 *  - plain: the whole file, Content-Type per format, X-Audio-Duration and X-Synth-Seconds;
 *  - stream_format "audio": Transfer-Encoding chunked, the encoded stream as each chunk of text
 *    finishes;
 *  - "sse" (or stream true): per chunk "event: progress" {"step","of","stage":"synth"} then
 *    "event: speech.audio.delta" {"type","audio":<base64 of that piece of the encoded stream>};
 *    then "event: done" {"type":"speech.audio.done","format","sample_rate","duration_s",
 *    "chunks","seed","usage"} or "event: error".
 * A request refused before the first chunk is a plain HTTP error. The client closing the
 * connection stops the work at the next chunk.
 */
#ifndef PN_SERVE_OPENAI_SPEECH_H
#define PN_SERVE_OPENAI_SPEECH_H

#include <pthread.h>

#include "../../include/moltra.h"
#include "http_server.h"
#include "model_registry.h"
#include "speech_backend.h"
#include "speech_request.h"

/** POST /v1/audio/speech. */
void oai_handle_speech(int client_fd, mr_registry *reg, const hs_request *req);

/** GET /v1/audio/voices?model=NAME (the one loaded speech model when NAME is absent). */
void oai_handle_voices(int client_fd, mr_registry *reg, const hs_request *req);

/* The model one request runs on (the routed registry entry's pieces). */
typedef struct {
    const char      *name;
    pn_model        *model;
    pthread_mutex_t *lock;
} oai_speech_target;

/**
 * Run a parsed request on target and send the reply. Returns the finish word ("stop", "error",
 * "cancelled") and fills *sum (zeroed when nothing ran). Split out so tests drive it without a
 * registry.
 */
const char *oai_speech_answer(int client_fd, const oai_speech_target *target, const pn_sp_request *sreq,
                              pn_sp_summary *sum);

#endif /* PN_SERVE_OPENAI_SPEECH_H */
