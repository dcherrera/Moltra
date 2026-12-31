/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   openai_audio.c
 * @brief  POST /v1/audio/transcriptions handler (see openai_audio.h).
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "openai_audio.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gateway_mode.h"
#include "multipart.h"
#include "request_id.h"
#include "usage_record.h"

#define TX_ID_MAX 64
#define TX_ERR_MAX 256
#define TX_BODY_SLACK ((size_t)64 * 1024)   /* form fields and part headers past the file */

static const pn_audio_backend *g_backend;

void oai_audio_set_backend(const pn_audio_backend *backend)
{
    g_backend = backend;
    mr_set_transcriber_fn(backend ? oai_audio_model_transcribes : NULL);
}

const pn_audio_backend *oai_audio_backend(void)
{
    return g_backend;
}

int oai_audio_model_transcribes(const pn_model *model)
{
    return g_backend && g_backend->is_transcriber && model && g_backend->is_transcriber(model);
}

size_t oai_audio_max_bytes(void)
{
    const char *v = getenv("PN_AUDIO_MAX_BYTES");
    char *end = NULL;
    unsigned long long n = v ? strtoull(v, &end, 10) : 0;
    return (v && end != v && *end == '\0' && n > 0) ? (size_t)n : PN_AUDIO_DEFAULT_MAX_BYTES;
}

int oai_audio_parse(int client_fd, const hs_request *req, pn_tx_request *out)
{
    size_t max_bytes = oai_audio_max_bytes();
    if (req->body_len > max_bytes + TX_BODY_SLACK) {
        hs_send_openai_error(client_fd, 413, "invalid_request_error", "file_too_large", "file",
                             "the audio file exceeds the size limit");
        return -1;
    }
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
    pn_tx_refusal why;
    rc = pn_tx_request_parse(form, max_bytes, out, &why);
    free(form);
    if (rc != 0) {
        hs_send_openai_error(client_fd, why.status, "invalid_request_error", why.code, why.param,
                             why.message);
        return -1;
    }
    return 0;
}

/* The SSE side of one request: opened at the first piece, so an early error stays plain HTTP. */
typedef struct {
    int  fd;
    int  stream;
    int  opened;
    int  gone;
} tx_stream;

static int tx_stream_open(tx_stream *s)
{
    if (!s->opened && !s->gone) {
        s->opened = 1;
        if (hs_begin_sse(s->fd) != 0)
            s->gone = 1;
    }
    return s->gone ? -1 : 0;
}

static int on_delta(const char *piece, void *user)
{
    tx_stream *s = user;
    if (!s->stream)
        return 0;
    if (tx_stream_open(s) != 0)
        return 1;
    char *ev = pn_tx_delta_event(piece);
    if (!ev || hs_send_sse(s->fd, ev) != 0)
        s->gone = 1;
    free(ev);
    return s->gone;
}

static void send_result(tx_stream *s, const pn_tx_request *txreq, const pn_audio_asr_result *r)
{
    pn_tx_output out = { r->text ? r->text : "", r->language, r->audio_s, r->n_tokens };
    if (r->no_speech)
        out.text = "";
    if (s->stream) {
        char *ev = tx_stream_open(s) == 0 ? pn_tx_done_event(&out) : NULL;
        if (ev && hs_send_sse(s->fd, ev) != 0)
            s->gone = 1;
        free(ev);
        return;
    }
    const char *ctype = NULL;
    char *body = pn_tx_response_body(txreq, &out, &ctype);
    if (body)
        hs_send_body(s->fd, 200, ctype, body, strlen(body));
    else
        hs_send_openai_error(s->fd, 500, "server_error", "server_error", NULL, "out of memory");
    free(body);
}

/* An error after the transcription started: a plain error, or an SSE error event. */
static void send_failure(tx_stream *s, int rc, const char *err)
{
    int status = rc == PN_AUDIO_EBADAUDIO ? 400 : 500;
    const char *code = status == 400 ? "invalid_audio" : "server_error";
    const char *msg = err[0] ? err : (status == 400 ? "the file is not audio this model reads"
                                                    : "transcription failed");
    if (!s->opened) {
        hs_send_openai_error(s->fd, status, status == 400 ? "invalid_request_error" : "server_error",
                             code, status == 400 ? "file" : NULL, msg);
        return;
    }
    char ev[TX_ERR_MAX + 96];
    snprintf(ev, sizeof ev, "{\"type\":\"error\",\"error\":{\"code\":\"%s\"}}", code);
    hs_send_sse(s->fd, ev);
}

const char *oai_audio_answer(int client_fd, const oai_audio_target *target,
                             const pn_tx_request *txreq, int *n_tokens)
{
    if (!oai_audio_model_transcribes(target->model)) {
        hs_send_openai_error(client_fd, 400, "invalid_request_error", "model_not_supported",
                             "model", "this model does not transcribe audio");
        return "error";
    }
    pn_audio_asr_opts opts = { txreq->language, txreq->prompt[0] ? txreq->prompt : NULL };
    pn_audio_asr_result r;
    memset(&r, 0, sizeof r);
    char err[TX_ERR_MAX] = "";
    tx_stream s = { client_fd, txreq->stream, 0, 0 };
    pthread_mutex_lock(target->lock);
    int rc = g_backend->transcribe(target->model, target->state, txreq->file.ptr, txreq->file.len,
                                   &opts, on_delta, &s, &r, err, sizeof err);
    pthread_mutex_unlock(target->lock);
    const char *finish = "stop";
    if (rc == PN_AUDIO_OK && !s.gone) {
        send_result(&s, txreq, &r);
        *n_tokens += r.n_tokens;
    } else if (rc == PN_AUDIO_ESTOPPED || s.gone) {
        finish = "cancelled";
    } else {
        send_failure(&s, rc, err);
        finish = "error";
    }
    if (g_backend->result_free)
        g_backend->result_free(&r);
    return finish;
}

/* The named model; one loaded model also answers for any name outside gateway mode (the
 * chat and embeddings rule). Sends the error and returns NULL. */
mr_entry *oai_audio_route(int client_fd, mr_registry *reg, const char *name)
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

void oai_handle_transcriptions(int client_fd, mr_registry *reg, const hs_request *req)
{
    char id[TX_ID_MAX];
    pn_request_id_new("tx-", id, sizeof(id));
    const char *tenant = pn_gateway_enabled() ? pn_gateway_thread_tenant() : NULL;
    pn_usage_counts usage = {0};
    pn_tx_request *txreq = malloc(sizeof *txreq);
    if (!txreq) {
        hs_send_openai_error(client_fd, 500, "server_error", "server_error", NULL, "out of memory");
        return;
    }
    if (oai_audio_parse(client_fd, req, txreq) != 0) {
        pn_usage_line_log(id, tenant, NULL, &usage, "error");
        free(txreq);
        return;
    }
    mr_entry *entry = oai_audio_route(client_fd, reg, txreq->model);
    if (!entry) {
        pn_usage_line_log(id, tenant, txreq->model, &usage, "error");
        free(txreq);
        return;
    }
    oai_audio_target target = { entry->name, entry->model, entry->state, &entry->gen_lock, NULL, 0 };
    const char *finish = oai_audio_answer(client_fd, &target, txreq, &usage.completion);
    usage.choices = strcmp(finish, "stop") == 0;
    pn_usage_line_log(id, tenant, entry->name, &usage, finish);
    mr_release(reg, entry);
    free(txreq);
}
