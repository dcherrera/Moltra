/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   openai_images.h
 * @brief  POST /v1/images/generations (json) and POST /v1/images/edits (multipart, OpenAI's shapes): images
 *         from an image model as base64 PNGs (images_request.h has the fields).
 *
 * @status None
 * @issues None
 * @todo   None
 *
 * The route knows nothing about image models: an image backend does the work (images_backend.h). The engine
 * installs its backend at serve start; tests install a fake one. Without a backend, or for a model the backend
 * does not make images with, the route answers 400 model_not_supported.
 *
 * One request at a time per model (the model's gen_lock); the others wait in a queue of at most
 * PN_IMAGES_QUEUE_MAX (env, default PN_IM_QUEUE_DEFAULT) requests per model, and one more is refused with 429
 * queue_full and Retry-After. An edit's image and mask are decoded before the queue, so a bad file never waits.
 * The n images of a request run one after another, image i with seed + i. The client closing the connection
 * cancels at the next step.
 */
#ifndef PN_SERVE_OPENAI_IMAGES_H
#define PN_SERVE_OPENAI_IMAGES_H

#include <pthread.h>

#include "../../include/moltra.h"
#include "http_server.h"
#include "images_backend.h"
#include "images_request.h"
#include "model_registry.h"

#define PN_IM_QUEUE_DEFAULT 8   /* requests waiting per model beyond the one running */
#define PN_IM_QUEUE_LIMIT 256   /* the largest PN_IMAGES_QUEUE_MAX taken */

/** POST /v1/images/generations. */
void oai_handle_image_generations(int client_fd, mr_registry *reg, const hs_request *req);

/** POST /v1/images/edits. */
void oai_handle_image_edits(int client_fd, mr_registry *reg, const hs_request *req);

/* The model one request runs on (the routed registry entry's pieces). */
typedef struct {
    const char      *name;
    pn_model        *model;
    pthread_mutex_t *lock;
} oai_images_target;

/**
 * Run a parsed request on target and send the reply. Returns the usage finish word ("stop", "error",
 * "cancelled") and sets *n_images to the images sent. Split out so tests drive it without a registry.
 */
const char *oai_images_answer(int client_fd, const oai_images_target *target, const pn_im_request *ireq,
                              int *n_images);

/** The queue cap in force (PN_IMAGES_QUEUE_MAX, read on each call). */
int oai_images_queue_max(void);

/** Requests in flight (running + waiting) on this model. */
int oai_images_in_flight(const pn_model *model);

#endif /* PN_SERVE_OPENAI_IMAGES_H */
