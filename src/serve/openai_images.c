/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   openai_images.c
 * @brief  POST /v1/images/generations and /v1/images/edits handlers (see openai_images.h).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "openai_images.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../image/png.h"
#include "base64.h"
#include "gateway_mode.h"
#include "request_id.h"
#include "usage_record.h"

#define IM_ID_MAX 64
#define IM_ERR_MAX 256

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int oai_images_queue_max(void)
{
    const char *v = getenv("PN_IMAGES_QUEUE_MAX");
    char *end = NULL;
    long n = v ? strtol(v, &end, 10) : -1;
    if (!v || end == v || *end != '\0' || n < 0)
        return PN_IM_QUEUE_DEFAULT;
    return n > PN_IM_QUEUE_LIMIT ? PN_IM_QUEUE_LIMIT : (int)n;
}

/* Requests in flight (running + waiting) per model. A slot frees when its count reaches 0. */
static pthread_mutex_t g_queue_lock = PTHREAD_MUTEX_INITIALIZER;
static struct {
    const pn_model *model;
    int             in_flight;
} g_queue[MR_MAX_MODELS];

/* Take a place in the model's queue: 0, or -1 when it is full. */
static int queue_enter(const pn_model *model)
{
    int cap = 1 + oai_images_queue_max(), rc = -1, found = -1, free_slot = -1;
    pthread_mutex_lock(&g_queue_lock);
    for (int i = 0; i < MR_MAX_MODELS; i++) {
        if (g_queue[i].in_flight > 0 && g_queue[i].model == model)
            found = i;
        else if (g_queue[i].in_flight == 0 && free_slot < 0)
            free_slot = i;
    }
    if (found >= 0 && g_queue[found].in_flight < cap) {
        g_queue[found].in_flight++;
        rc = 0;
    } else if (found < 0 && free_slot >= 0) {
        g_queue[free_slot].model = model;
        g_queue[free_slot].in_flight = 1;
        rc = 0;
    }
    pthread_mutex_unlock(&g_queue_lock);
    return rc;
}

int oai_images_in_flight(const pn_model *model)
{
    int n = 0;
    pthread_mutex_lock(&g_queue_lock);
    for (int i = 0; i < MR_MAX_MODELS; i++)
        if (g_queue[i].in_flight > 0 && g_queue[i].model == model)
            n = g_queue[i].in_flight;
    pthread_mutex_unlock(&g_queue_lock);
    return n;
}

static void queue_leave(const pn_model *model)
{
    pthread_mutex_lock(&g_queue_lock);
    for (int i = 0; i < MR_MAX_MODELS; i++)
        if (g_queue[i].in_flight > 0 && g_queue[i].model == model) {
            g_queue[i].in_flight--;
            break;
        }
    pthread_mutex_unlock(&g_queue_lock);
}

static void send_queue_full(int client_fd)
{
    char extra[HS_THREAD_HEADERS_MAX];
    const char *had = hs_thread_response_headers();
    char *saved = strdup(had ? had : "");
    if (snprintf(extra, sizeof extra, "%sRetry-After: 1\r\n", saved ? saved : "") < (int)sizeof extra)
        hs_set_thread_response_headers(extra);
    hs_send_openai_error(client_fd, 429, "server_error", "queue_full", NULL,
                         "this model's queue is full; retry shortly");
    hs_set_thread_response_headers(saved);
    free(saved);
}

typedef struct {
    int fd;
    int gone;
} im_watch;

/* Stop at the next step when the client is gone. */
static int on_step(int step, int n_steps, void *user)
{
    (void)step, (void)n_steps;
    im_watch *w = user;
    if (!w->gone && !hs_client_alive(w->fd))
        w->gone = 1;
    return w->gone;
}

/* The n images under the model's lock (the queue already admitted us): each PNG in base64 into b64[]. A
 * PN_IMAGES_* code. */
static int run_images(const oai_images_target *t, pn_image_opts *opts, int n, int client_fd, char **b64,
                      pn_im_timings *tm, char *err, size_t err_cap)
{
    const pn_images_backend *be = oai_images_backend();
    im_watch watch = { client_fd, 0 };
    int rc = PN_IMAGES_OK;
    const uint64_t seed0 = opts->seed;
    pthread_mutex_lock(t->lock);
    for (int i = 0; i < n && rc == PN_IMAGES_OK; i++) {
        pn_image_result r = {0};   /* a backend that fails may leave it untouched */
        opts->seed = seed0 + (uint64_t)i;
        rc = be->generate(t->model, opts, on_step, &watch, &r, err, err_cap);
        if (rc == PN_IMAGES_OK && watch.gone)
            rc = PN_IMAGES_ESTOPPED;
        if (rc == PN_IMAGES_OK) {
            tm->te_s += r.te_s, tm->enc_s += r.enc_s, tm->dit_s += r.dit_s, tm->vae_s += r.vae_s;
            double t0 = now_s();
            unsigned char *png = NULL;
            size_t len = 0;
            b64[i] = r.rgb && pn_png_encode(r.rgb, r.width, r.height, &png, &len) == 0 ? pn_base64_encode(png, len)
                                                                                       : NULL;
            free(png);
            tm->png_s += now_s() - t0;
            if (!b64[i]) {
                snprintf(err, err_cap, "an image could not be encoded");
                rc = PN_IMAGES_ESERVER;
            }
        }
        pn_image_result_free(&r);
    }
    pthread_mutex_unlock(t->lock);
    opts->seed = seed0;
    return rc;
}

const char *oai_images_answer(int client_fd, const oai_images_target *target, const pn_im_request *ireq,
                              int *n_images)
{
    const pn_images_backend *be = oai_images_backend();
    *n_images = 0;
    if (!oai_images_model_makes_images(target->model) || !be->generate) {
        hs_send_openai_error(client_fd, 400, "invalid_request_error", "model_not_supported", "model",
                             "this model does not make images");
        return "error";
    }
    pn_im_inputs in = {0};
    pn_im_refusal why;
    int w = 0, h = 0;
    if ((ireq->edit && pn_im_inputs_load(ireq, &in, &why) != 0) ||
        pn_im_size_resolve(ireq, ireq->edit ? &in : NULL, be->max_pixels ? be->max_pixels(target->model) : 0, &w,
                           &h, &why) != 0) {
        hs_send_openai_error(client_fd, why.status, why.status == 400 ? "invalid_request_error" : "server_error",
                             why.code, why.param, why.message);
        pn_im_inputs_free(&in);
        return "error";
    }
    if (queue_enter(target->model) != 0) {
        pn_im_inputs_free(&in);
        send_queue_full(client_fd);
        return "error";
    }
    char *b64[PN_IM_N_MAX] = {0};
    char err[IM_ERR_MAX] = "";
    pn_im_timings tm = {0};
    pn_image_opts opts = { ireq->prompt, w, h, ireq->has_seed ? ireq->seed : pn_os_random_seed() & ((1ull << 53) - 1),
                           ireq->steps, in.rgb, in.width, in.height, ireq->strength, in.mask };
    int rc = run_images(target, &opts, ireq->n, client_fd, b64, &tm, err, sizeof err);
    const char *finish = "error";
    if (rc == PN_IMAGES_OK) {
        char *body = pn_im_response_body(b64, ireq->n, opts.seed, &tm, (long long)time(NULL));
        if (body) {
            hs_send_body(client_fd, 200, "application/json", body, strlen(body));
            *n_images = ireq->n;
            finish = "stop";
        } else {
            hs_send_openai_error(client_fd, 500, "server_error", "server_error", NULL, "out of memory");
        }
        free(body);
    } else if (rc == PN_IMAGES_ESTOPPED) {
        finish = "cancelled";
    } else if (rc == PN_IMAGES_EINVALID) {
        hs_send_openai_error(client_fd, 400, "invalid_request_error", "invalid_value", NULL,
                             err[0] ? err : "the model refuses this request");
    } else {
        hs_send_openai_error(client_fd, 500, "server_error", "server_error", NULL, err[0] ? err : "the image failed");
    }
    for (int i = 0; i < PN_IM_N_MAX; i++)
        free(b64[i]);
    queue_leave(target->model);
    pn_im_inputs_free(&in);
    return finish;
}

/* The named model; one loaded model also answers for any name outside gateway mode (the chat and embeddings
 * rule). Sends the error and returns NULL. */
static mr_entry *im_route(int client_fd, mr_registry *reg, const char *name)
{
    mr_entry *entry = name[0] ? mr_acquire(reg, name) : mr_acquire(reg, NULL);
    if (!entry && name[0] && !pn_gateway_enabled() && mr_count(reg) == 1)
        entry = mr_acquire(reg, NULL);
    if (entry)
        return entry;
    if (mr_count(reg) == 0)
        hs_send_openai_error(client_fd, 503, "server_error", "no_models_loaded", NULL, "no model is currently loaded");
    else
        hs_send_openai_error(client_fd, 404, "invalid_request_error", "model_not_found", "model",
                             "the requested model is not loaded (see GET /v1/models)");
    return NULL;
}

/* The multipart form, then its fields. Sends the error and returns -1. */
static int edit_parse(int client_fd, const hs_request *req, pn_im_request *ireq)
{
    if (req->body && req->body_len > PN_IM_BODY_MAX) {
        hs_send_openai_error(client_fd, 400, "invalid_request_error", "body_too_large", NULL,
                             "an edit's body is at most 40 MB");
        return -1;
    }
    char boundary[PN_MP_MAX_BOUNDARY + 1];
    pn_mp_form *form = malloc(sizeof *form);
    int rc = form ? pn_mp_boundary(req->content_type, boundary) : PN_MP_NO_BOUNDARY;
    if (form && rc == PN_MP_OK)
        rc = pn_mp_parse(req->body, req->body ? req->body_len : 0, boundary, form);
    if (!form || rc != PN_MP_OK) {
        hs_send_openai_error(client_fd, form ? 400 : 500, "invalid_request_error",
                             form ? "invalid_multipart" : "server_error", NULL, form ? pn_mp_strerror(rc) : "out of memory");
        free(form);
        return -1;
    }
    pn_im_refusal why;
    rc = pn_im_edit_parse(form, ireq, &why);
    free(form);
    if (rc != 0)
        hs_send_openai_error(client_fd, why.status, "invalid_request_error", why.code, why.param, why.message);
    return rc;
}

static int generation_parse(int client_fd, const hs_request *req, pn_im_request *ireq)
{
    pn_im_refusal why;
    int rc = pn_im_generation_parse(req->body, req->body ? req->body_len : 0, ireq, &why);
    if (rc != 0)
        hs_send_openai_error(client_fd, why.status, "invalid_request_error", why.code, why.param, why.message);
    return rc;
}

static void handle(int client_fd, mr_registry *reg, const hs_request *req, int edit)
{
    char id[IM_ID_MAX];
    pn_request_id_new("img-", id, sizeof(id));
    const char *tenant = pn_gateway_enabled() ? pn_gateway_thread_tenant() : NULL;
    pn_usage_counts usage = {0};
    pn_im_request *ireq = malloc(sizeof *ireq);
    if (!ireq || (edit ? edit_parse(client_fd, req, ireq) : generation_parse(client_fd, req, ireq)) != 0) {
        if (!ireq)
            hs_send_openai_error(client_fd, 500, "server_error", "server_error", NULL, "out of memory");
        pn_usage_line_log(id, tenant, NULL, &usage, "error");
        free(ireq);
        return;
    }
    mr_entry *entry = im_route(client_fd, reg, ireq->model);
    if (!entry) {
        pn_usage_line_log(id, tenant, ireq->model[0] ? ireq->model : NULL, &usage, "error");
        free(ireq);
        return;
    }
    oai_images_target target = { entry->name, entry->model, &entry->gen_lock };
    const char *finish = oai_images_answer(client_fd, &target, ireq, &usage.choices);
    pn_usage_line_log(id, tenant, entry->name, &usage, finish);
    mr_release(reg, entry);
    free(ireq);
}

void oai_handle_image_generations(int client_fd, mr_registry *reg, const hs_request *req)
{
    handle(client_fd, reg, req, 0);
}

void oai_handle_image_edits(int client_fd, mr_registry *reg, const hs_request *req)
{
    handle(client_fd, reg, req, 1);
}
