/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   openai_speech.h
 * @brief  POST /v1/audio/speech (text to narrated audio), GET /v1/audio/voices?model= (the
 *         preset voices) and POST /v1/audio/voices/encode (a cloned voice file,
 *         openai_voice_encode.c). JSON in (speech_request.h); the encoded file, a chunked stream of
 *         it, or an SSE stream out.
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

/** The most a voice upload (both clips and the fields) may be. */
#define PN_SP_VOICE_UPLOAD_MAX ((size_t)25 * 1024 * 1024)

/**
 * POST /v1/audio/voices/encode (multipart: model, reference and consent_audio WAV files,
 * reference_text, speaker_name, consent_text): the voice file as application/octet-stream with
 * X-Voice-Similarity, or 400 with the reason a check gave. The route keeps nothing.
 */
void oai_handle_voice_encode(int client_fd, mr_registry *reg, const hs_request *req);

/** The named model, or the one loaded one for any name outside gateway mode (the chat and
 *  embeddings rule). Sends the error and returns NULL. */
mr_entry *oai_speech_route(int client_fd, mr_registry *reg, const char *name);

/* The model one request runs on (the routed registry entry's pieces). */
typedef struct {
    const char      *name;
    pn_model        *model;
    pthread_mutex_t *lock;      /* held for a whole request when the model runs one at a time */
    int              sessions;  /* requests the entry may run at once (its max_sessions; 0 = 1) */
} oai_speech_target;

/**
 * Run a parsed request on target and send the reply. Returns the finish word ("stop", "error",
 * "cancelled") and fills *sum (zeroed when nothing ran). Split out so tests drive it without a
 * registry.
 */
const char *oai_speech_answer(int client_fd, const oai_speech_target *target, const pn_sp_request *sreq,
                              pn_sp_summary *sum);

/* The text fields of a voice upload, as NUL-terminated copies (model NULL when not given). */
typedef struct {
    char *model, *reference_text, *speaker_name, *consent_text;
} oai_voice_fields;

/** Read the encode form of req into vreq (pointing into req's body and f's copies; free f with
 *  oai_voice_fields_free). 0, or -1 with the error sent (413 over PN_SP_VOICE_UPLOAD_MAX, 400 for
 *  a bad form or a missing field). */
int oai_voice_encode_parse(int client_fd, const hs_request *req, pn_speech_voice_req *vreq, oai_voice_fields *f);
void oai_voice_fields_free(oai_voice_fields *f);

/** Encode a voice on target (split out like oai_speech_answer): "stop", "refused" (a check said
 *  no: 400) or "error". */
const char *oai_voice_encode_answer(int client_fd, const oai_speech_target *target,
                                    const pn_speech_voice_req *vreq);

#endif /* PN_SERVE_OPENAI_SPEECH_H */
