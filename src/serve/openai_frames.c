/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   openai_frames.c
 * @brief  POST /v1/frames/interpolations handler (see openai_frames.h).
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "openai_frames.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../image/png.h"
#include "base64.h"
#include "gateway_mode.h"
#include "request_id.h"
#include "usage_record.h"

#define FR_ID_MAX 64
#define FR_ERR_MAX 256

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int oai_frames_queue_max(void)
{
    const char *v = getenv("PN_FRAMES_QUEUE_MAX");
    char *end = NULL;
    long n = v ? strtol(v, &end, 10) : -1;
    if (!v || end == v || *end != '\0' || n < 0)
        return PN_FR_QUEUE_DEFAULT;
    return n > PN_FR_QUEUE_LIMIT ? PN_FR_QUEUE_LIMIT : (int)n;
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
    int cap = 1 + oai_frames_queue_max(), rc = -1, found = -1, free_slot = -1;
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

int oai_frames_in_flight(const pn_model *model)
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

/* One request's client side and its finished frames. The SSE stream opens at the first frame, so
 * an early error stays plain HTTP. */
typedef struct {
    int              fd;
    int              stream;
    int              opened;
    int              gone;
    int              width, height;
    int              n_want;
    int              n_done;
    int              failed;          /* a frame could not be encoded */
    double           cb_s;            /* seconds inside on_frame */
    double           png_s;
    pn_fr_frame_out  frames[PN_FR_TIMES_MAX];
} fr_job;

static int fr_stream_open(fr_job *j)
{
    if (!j->opened && !j->gone) {
        j->opened = 1;
        if (hs_begin_sse(j->fd) != 0)
            j->gone = 1;
    }
    return j->gone ? -1 : 0;
}

static void fr_progress(fr_job *j)
{
    if (fr_stream_open(j) != 0)
        return;
    char *ev = pn_fr_progress_event(j->n_done, j->n_want);
    if (!ev || hs_send_sse_event(j->fd, "progress", ev) != 0)
        j->gone = 1;
    free(ev);
}

static int on_frame(int i, float t, const uint8_t *rgb, void *user)
{
    fr_job *j = user;
    double t0 = now_s();
    if (!j->gone && !hs_client_alive(j->fd))
        j->gone = 1;
    if (!j->gone && i == j->n_done && j->n_done < j->n_want) {
        unsigned char *png = NULL;
        size_t n = 0;
        char *b64 = pn_png_encode(rgb, j->width, j->height, &png, &n) == 0 ? pn_base64_encode(png, n) : NULL;
        free(png);
        j->png_s += now_s() - t0;
        if (b64) {
            j->frames[j->n_done++] = (pn_fr_frame_out){ t, b64 };
            if (j->stream)
                fr_progress(j);
        } else {
            j->failed = 1;
        }
    } else if (!j->gone) {
        j->failed = 1;   /* a frame out of order: the backend broke its contract */
    }
    j->cb_s += now_s() - t0;
    return j->gone || j->failed;
}

/* An error: a plain HTTP error before the stream opened, else an "event: error". */
static void send_error(fr_job *j, int status, const char *type, const char *code, const char *param,
                       const char *msg)
{
    if (!j->opened) {
        hs_send_openai_error(j->fd, status, type, code, param, msg);
        return;
    }
    char *ev = pn_fr_error_event(type, code, msg);
    if (ev)
        hs_send_sse_event(j->fd, "error", ev);
    free(ev);
}

static void send_frames(fr_job *j, const pn_fr_timings *timings)
{
    char *body = pn_fr_response_body(j->frames, j->n_done, timings, (long long)time(NULL));
    if (!body)
        send_error(j, 500, "server_error", "server_error", NULL, "out of memory");
    else if (j->stream && fr_stream_open(j) == 0)
        hs_send_sse_event(j->fd, "done", body);
    else if (!j->stream)
        hs_send_body(j->fd, 200, "application/json", body, strlen(body));
    free(body);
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

/* Run the backend under the model's lock (the queue already admitted us). */
static int run_frames(const oai_frames_target *t, const pn_frames_gen_opts *opts, fr_job *j,
                      pn_fr_timings *timings, char *err, size_t err_cap)
{
    const pn_frames_backend *be = oai_frames_backend();
    pthread_mutex_lock(t->lock);
    double head_s = -1.0, t0 = now_s();
    int rc = be->interpolate(t->model, opts, on_frame, j, &head_s, err, err_cap);
    double wall = now_s() - t0;
    pthread_mutex_unlock(t->lock);
    if (rc == PN_FRAMES_OK && (j->gone || j->failed || j->n_done != j->n_want))
        rc = j->gone ? PN_FRAMES_ESTOPPED : PN_FRAMES_ESERVER;
    if (rc == PN_FRAMES_ESTOPPED && !j->gone && j->failed)
        rc = PN_FRAMES_ESERVER;   /* we stopped it: a frame we could not encode */
    if (j->failed && !err[0])
        snprintf(err, err_cap, "a frame could not be encoded");
    double flow = wall - j->cb_s - (head_s > 0.0 ? head_s : 0.0);
    *timings = (pn_fr_timings){ head_s, flow > 0.0 ? flow : 0.0, j->png_s };
    return rc;
}

const char *oai_frames_answer(int client_fd, const oai_frames_target *target, const pn_fr_request *freq,
                              int *n_frames)
{
    const pn_frames_backend *be = oai_frames_backend();
    *n_frames = 0;
    if (!oai_frames_model_interpolates(target->model) || !be->interpolate) {
        hs_send_openai_error(client_fd, 400, "invalid_request_error", "model_not_supported", "model",
                             "this model does not interpolate frames");
        return "error";
    }
    pn_fr_frames kf;
    pn_fr_refusal why;
    if (pn_fr_frames_load(freq, be->max_side ? be->max_side(target->model) : 0, &kf, &why) != 0) {
        hs_send_openai_error(client_fd, why.status, "invalid_request_error", why.code, why.param, why.message);
        return "error";
    }
    if (queue_enter(target->model) != 0) {
        pn_fr_frames_free(&kf);
        send_queue_full(client_fd);
        return "error";
    }
    fr_job *j = calloc(1, sizeof *j);
    char err[FR_ERR_MAX] = "";
    const char *finish = "error";
    if (!j) {
        hs_send_openai_error(client_fd, 500, "server_error", "server_error", NULL, "out of memory");
    } else {
        *j = (fr_job){ .fd = client_fd, .stream = freq->stream, .width = kf.width, .height = kf.height,
                       .n_want = freq->n_times };
        pn_frames_gen_opts opts = { kf.rgb0, kf.rgb1, kf.width, kf.height, freq->times, freq->n_times,
                                    freq->scale };
        pn_fr_timings timings;
        int rc = run_frames(target, &opts, j, &timings, err, sizeof err);
        if (rc == PN_FRAMES_OK) {
            send_frames(j, &timings);
            *n_frames = j->n_done;
            finish = "stop";
        } else if (rc == PN_FRAMES_ESTOPPED) {
            finish = "cancelled";
        } else if (rc == PN_FRAMES_EINVALID) {
            send_error(j, 400, "invalid_request_error", "invalid_value", NULL,
                       err[0] ? err : "the model refuses this request");
        } else {
            send_error(j, 500, "server_error", "server_error", NULL, err[0] ? err : "interpolation failed");
        }
        for (int i = 0; i < j->n_done; i++)
            free(j->frames[i].b64);
        free(j);
    }
    queue_leave(target->model);
    pn_fr_frames_free(&kf);
    return finish;
}

/* The named model; one loaded model also answers for any name outside gateway mode (the chat and
 * embeddings rule). Sends the error and returns NULL. */
static mr_entry *fr_route(int client_fd, mr_registry *reg, const char *name)
{
    mr_entry *entry = name[0] ? mr_acquire(reg, name) : mr_acquire(reg, NULL);
    if (!entry && name[0] && !pn_gateway_enabled() && mr_count(reg) == 1)
        entry = mr_acquire(reg, NULL);
    if (entry)
        return entry;
    if (mr_count(reg) == 0)
        hs_send_openai_error(client_fd, 503, "server_error", "no_models_loaded", NULL,
                             "no model is currently loaded");
    else
        hs_send_openai_error(client_fd, 404, "invalid_request_error", "model_not_found", "model",
                             "the requested model is not loaded (see GET /v1/models)");
    return NULL;
}

/* The multipart form, then its fields. Sends the error and returns -1. */
static int fr_parse(int client_fd, const hs_request *req, pn_fr_request *freq)
{
    char boundary[PN_MP_MAX_BOUNDARY + 1];
    pn_mp_form *form = malloc(sizeof *form);
    int rc = form ? pn_mp_boundary(req->content_type, boundary) : PN_MP_NO_BOUNDARY;
    if (form && rc == PN_MP_OK)
        rc = pn_mp_parse(req->body, req->body ? req->body_len : 0, boundary, form);
    if (!form || rc != PN_MP_OK) {
        hs_send_openai_error(client_fd, form ? 400 : 500, "invalid_request_error",
                             form ? "invalid_multipart" : "server_error", NULL,
                             form ? pn_mp_strerror(rc) : "out of memory");
        free(form);
        return -1;
    }
    pn_fr_refusal why;
    rc = pn_fr_request_parse(form, freq, &why);
    free(form);
    if (rc != 0)
        hs_send_openai_error(client_fd, why.status, "invalid_request_error", why.code, why.param, why.message);
    return rc;
}

void oai_handle_frames(int client_fd, mr_registry *reg, const hs_request *req)
{
    char id[FR_ID_MAX];
    pn_request_id_new("fr-", id, sizeof(id));
    const char *tenant = pn_gateway_enabled() ? pn_gateway_thread_tenant() : NULL;
    pn_usage_counts usage = {0};
    pn_fr_request *freq = malloc(sizeof *freq);
    if (!freq || fr_parse(client_fd, req, freq) != 0) {
        if (!freq)
            hs_send_openai_error(client_fd, 500, "server_error", "server_error", NULL, "out of memory");
        pn_usage_line_log(id, tenant, NULL, &usage, "error");
        free(freq);
        return;
    }
    mr_entry *entry = fr_route(client_fd, reg, freq->model);
    if (!entry) {
        pn_usage_line_log(id, tenant, freq->model[0] ? freq->model : NULL, &usage, "error");
        free(freq);
        return;
    }
    oai_frames_target target = { entry->name, entry->model, &entry->gen_lock };
    const char *finish = oai_frames_answer(client_fd, &target, freq, &usage.choices);
    pn_usage_line_log(id, tenant, entry->name, &usage, finish);
    mr_release(reg, entry);
    free(freq);
}
