/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   openai_frames.h
 * @brief  POST /v1/frames/interpolations: the in-betweens of two keyframes from an interpolation
 *         model. No OpenAI equivalent; shaped like /v1/images/edits: multipart in
 *         (frames_request.h), a json body of base64 PNGs, or an SSE stream of progress events.
 *
 * @status complete
 * @issues None
 * @todo   None
 *
 * The route knows nothing about interpolation models: a frames backend does the work
 * (frames_backend.h). The engine installs its backend at serve start; tests install a fake one.
 * Without a backend, or for a model the backend does not interpolate with, the route answers 400
 * model_not_supported.
 *
 * One request at a time per model (the model's gen_lock); the others wait in a queue of at most
 * PN_FRAMES_QUEUE_MAX (env, default PN_FR_QUEUE_DEFAULT) requests per model, and one more is
 * refused with 429 queue_full and Retry-After. The keyframes are decoded before the queue, so a
 * bad image never waits.
 *
 * stream=true: "event: progress" data {"step","of","stage":"interpolate"} per frame, then
 * "event: done" data = the json body, or "event: error" data {"error":{..}}. A request refused
 * before the work starts is a plain HTTP error. The client closing the connection (any output)
 * cancels at the next frame.
 */
#ifndef PN_SERVE_OPENAI_FRAMES_H
#define PN_SERVE_OPENAI_FRAMES_H

#include <pthread.h>

#include "../../include/moltra.h"
#include "frames_backend.h"
#include "frames_request.h"
#include "http_server.h"
#include "model_registry.h"

#define PN_FR_QUEUE_DEFAULT 8   /* requests waiting per model beyond the one running */
#define PN_FR_QUEUE_LIMIT 256   /* the largest PN_FRAMES_QUEUE_MAX taken */

/** POST /v1/frames/interpolations. */
void oai_handle_frames(int client_fd, mr_registry *reg, const hs_request *req);

/* The model one request runs on (the routed registry entry's pieces). */
typedef struct {
    const char      *name;
    pn_model        *model;
    pthread_mutex_t *lock;
} oai_frames_target;

/**
 * Run a parsed request on target and send the reply. Returns the usage finish word ("stop",
 * "error", "cancelled") and sets *n_frames to the frames sent. Split out so tests drive it
 * without a registry.
 */
const char *oai_frames_answer(int client_fd, const oai_frames_target *target, const pn_fr_request *freq,
                              int *n_frames);

/** The queue cap in force (PN_FRAMES_QUEUE_MAX, read on each call). */
int oai_frames_queue_max(void);

/** Requests in flight (running + waiting) on this model. */
int oai_frames_in_flight(const pn_model *model);

#endif /* PN_SERVE_OPENAI_FRAMES_H */
