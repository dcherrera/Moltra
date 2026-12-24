/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   openai_audio.h
 * @brief  POST /v1/audio/transcriptions (OpenAI shape): multipart in, json / text /
 *         verbose_json or an SSE stream out.
 *
 * The route knows nothing about speech models: a transcription backend does the work
 * (decode the audio file, run the model, report pieces as they decode). The engine installs
 * its backend at serve start; tests install a fake one. Without a backend, or for a model
 * the backend does not transcribe with, the route answers 400 model_not_supported.
 *
 * One request at a time per model (the model's gen_lock: a second request waits). The file
 * part may be at most PN_AUDIO_MAX_BYTES (env), default 25 MB. With stream=true the reply
 * is SSE: one {"type":"transcript.text.delta"} per decoded piece, then one
 * {"type":"transcript.text.done"}; an error before the first piece is a plain HTTP error.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#ifndef PN_SERVE_OPENAI_AUDIO_H
#define PN_SERVE_OPENAI_AUDIO_H

#include <pthread.h>
#include <stddef.h>

#include "../../include/moltra.h"
#include "http_server.h"
#include "model_registry.h"
#include "transcription_request.h"

#define PN_AUDIO_DEFAULT_MAX_BYTES ((size_t)25 * 1024 * 1024)

/* Backend return codes */
#define PN_AUDIO_OK 0
#define PN_AUDIO_ESERVER (-1)     /* 500 */
#define PN_AUDIO_EBADAUDIO (-2)   /* 400: the file is not audio the backend reads */
#define PN_AUDIO_ESTOPPED (-3)    /* the delta callback asked to stop (client gone) */

typedef struct {
    const char *language;   /* the model's language name ("English") to force, or NULL */
    const char *context;    /* biasing text (the request's prompt), or NULL */
} pn_audio_asr_opts;

typedef struct {
    char  *text;            /* the transcript (owned by the backend; result_free) */
    char   language[32];    /* detected or forced language name; "" for none */
    int    no_speech;       /* the model found no speech */
    int    n_tokens;        /* text tokens decoded */
    double audio_s;         /* audio length in seconds */
} pn_audio_asr_result;

/* A decoded piece of text; nonzero asks the backend to stop. */
typedef int (*pn_audio_delta_fn)(const char *piece, void *user);

typedef struct {
    /* 1 when this model transcribes audio. */
    int (*is_transcriber)(const pn_model *model);
    /* Decode the audio file bytes and transcribe them. Returns a PN_AUDIO_* code; on an
     * error err holds a plain-words reason. */
    int (*transcribe)(pn_model *model, pn_state *state, const void *audio, size_t n_bytes,
                      const pn_audio_asr_opts *opts, pn_audio_delta_fn on_delta, void *user,
                      pn_audio_asr_result *out, char *err, size_t err_cap);
    void (*result_free)(pn_audio_asr_result *r);
} pn_audio_backend;

/** Install (or clear, NULL) the process-wide backend. Call before serving. */
void oai_audio_set_backend(const pn_audio_backend *backend);

/** 1 when the installed backend transcribes with this model (for capabilities lists). */
int oai_audio_model_transcribes(const pn_model *model);

/** The file size limit: PN_AUDIO_MAX_BYTES, else PN_AUDIO_DEFAULT_MAX_BYTES. */
size_t oai_audio_max_bytes(void);

/** POST /v1/audio/transcriptions. */
void oai_handle_transcriptions(int client_fd, mr_registry *reg, const hs_request *req);

/* The model one request runs on (the routed registry entry's pieces). */
typedef struct {
    const char      *name;
    pn_model        *model;
    pn_state        *state;
    pthread_mutex_t *lock;
} oai_audio_target;

/**
 * Parse req's multipart body into *out (pointing into req->body). Returns 0, or -1 after
 * answering the client. Split out so tests drive it without a registry.
 */
int oai_audio_parse(int client_fd, const hs_request *req, pn_tx_request *out);

/**
 * Run a parsed request on target and send the reply. Returns the usage finish word
 * ("stop", "error", "cancelled") and adds the decoded tokens to *n_tokens.
 */
const char *oai_audio_answer(int client_fd, const oai_audio_target *target,
                             const pn_tx_request *txreq, int *n_tokens);

#endif /* PN_SERVE_OPENAI_AUDIO_H */
