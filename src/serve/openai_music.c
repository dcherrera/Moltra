/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   openai_music.c
 * @brief  POST /v1/audio/generations handler (see openai_music.h).
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "openai_music.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "gateway_mode.h"
#include "request_id.h"
#include "usage_record.h"

#define MU_ID_MAX 64
#define MU_ERR_MAX 256
#define MU_SEED_MASK ((1ull << 53) - 1)   /* a drawn seed stays exact as a JSON number */

static const pn_music_backend *g_backend;

void oai_music_set_backend(const pn_music_backend *backend)
{
    g_backend = backend;
}

int oai_music_model_makes_music(const pn_model *model)
{
    return g_backend && g_backend->is_music && model && g_backend->is_music(model);
}

/* A fresh seed: splitmix64 over the clock, the pid and a counter. */
static uint64_t draw_seed(void)
{
    static uint64_t counter;
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    uint64_t z = ((uint64_t)ts.tv_sec * 1000000007ull) ^ (uint64_t)ts.tv_nsec ^
                 ((uint64_t)getpid() << 32) ^ (__atomic_add_fetch(&counter, 1, __ATOMIC_RELAXED) *
                                               0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return (z ^ (z >> 31)) & MU_SEED_MASK;
}

/* The client side of one request: the SSE stream is opened at the first progress report, so
 * an early error stays plain HTTP. */
typedef struct {
    int fd;
    int stream;
    int opened;
    int gone;
    int index;      /* the song being made */
} mu_stream;

static int mu_stream_open(mu_stream *s)
{
    if (!s->opened && !s->gone) {
        s->opened = 1;
        if (hs_begin_sse(s->fd) != 0)
            s->gone = 1;
    }
    return s->gone ? -1 : 0;
}

static int on_progress(const char *stage, int done, int total, void *user)
{
    mu_stream *s = user;
    if (!s->gone && !hs_client_alive(s->fd))
        s->gone = 1;
    if (s->gone || !s->stream)
        return s->gone;
    if (mu_stream_open(s) != 0)
        return 1;
    char *ev = pn_mu_progress_event(stage, done, total, s->index);
    if (!ev || hs_send_sse_event(s->fd, "progress", ev) != 0)
        s->gone = 1;
    free(ev);
    return s->gone;
}

/* An error: a plain HTTP error before the stream opened, else an "event: error". */
static void send_error(mu_stream *s, int status, const char *type, const char *code,
                       const char *param, const char *msg)
{
    if (!s->opened) {
        hs_send_openai_error(s->fd, status, type, code, param, msg);
        return;
    }
    char *ev = pn_mu_error_event(type, code, msg);
    if (ev)
        hs_send_sse_event(s->fd, "error", ev);
    free(ev);
}

static void send_failure(mu_stream *s, int rc, const char *err)
{
    if (rc == PN_MUSIC_EFORMAT)
        send_error(s, 400, "invalid_request_error", "unsupported_format", "response_format",
                   err[0] ? err : "this build cannot encode that response_format");
    else if (rc == PN_MUSIC_EINVALID)
        send_error(s, 400, "invalid_request_error", "invalid_value", NULL,
                   err[0] ? err : "the model refuses this request");
    else
        send_error(s, 500, "server_error", "server_error", NULL,
                   err[0] ? err : "song generation failed");
}

typedef struct {
    unsigned char *bytes;
    size_t         n_bytes;
    pn_mu_song     song;
    char           key[32];
    char           language[16];
} mu_done;

/* One song under the model's lock: generate, then encode. */
static int make_song(const oai_music_target *t, const pn_mu_request *mreq, uint64_t seed,
                     mu_stream *s, mu_done *d, int *lm_tokens, char *err, size_t err_cap)
{
    pn_music_gen_opts opts = { mreq->prompt, mreq->lyrics, mreq->language, mreq->key,
                               mreq->duration_s, mreq->bpm, mreq->time_sig, seed,
                               mreq->plan ? 1 : 0, mreq->steps, mreq->shift };
    pn_music_gen_result r;
    memset(&r, 0, sizeof r);
    int rc = g_backend->generate(t->model, t->state, &opts, on_progress, s, &r, err, err_cap);
    if (rc == PN_MUSIC_OK && s->gone)
        rc = PN_MUSIC_ESTOPPED;
    if (rc == PN_MUSIC_OK)
        rc = g_backend->encode(&r, mreq->format, &d->bytes, &d->n_bytes, err, err_cap);
    if (rc == PN_MUSIC_OK) {
        *lm_tokens += r.lm_tokens;
        snprintf(d->key, sizeof d->key, "%s", r.key);
        snprintf(d->language, sizeof d->language, "%s", r.language);
        d->song = (pn_mu_song){ d->bytes, d->n_bytes, seed,
                                r.rate > 0 ? (double)r.n_frames / r.rate : 0.0,
                                r.bpm, r.time_sig, d->key, d->language };
    }
    if (g_backend->result_free)
        g_backend->result_free(&r);
    return rc;
}

static void send_songs(mu_stream *s, const pn_mu_request *mreq, mu_done *done, int n,
                       int lm_tokens)
{
    if (mreq->binary) {
        hs_send_body(s->fd, 200, pn_mu_format_mime(mreq->format), (const char *)done[0].bytes,
                     done[0].n_bytes);
        return;
    }
    pn_mu_song songs[PN_MU_N_MAX];
    for (int i = 0; i < n; i++)
        songs[i] = done[i].song;
    char *body = pn_mu_response_body(songs, n, mreq->format, lm_tokens, (long long)time(NULL));
    if (!body)
        send_error(s, 500, "server_error", "server_error", NULL, "out of memory");
    else if (s->stream && mu_stream_open(s) == 0)
        hs_send_sse_event(s->fd, "done", body);
    else if (!s->stream)
        hs_send_body(s->fd, 200, "application/json", body, strlen(body));
    free(body);
}

const char *oai_music_answer(int client_fd, const oai_music_target *target,
                             const pn_mu_request *mreq, int *lm_tokens)
{
    if (!oai_music_model_makes_music(target->model) || !g_backend->generate ||
        !g_backend->encode) {
        hs_send_openai_error(client_fd, 400, "invalid_request_error", "model_not_supported",
                             "model", "this model does not make music");
        return "error";
    }
    if (mreq->lyrics[0] && g_backend->lyric_tokens) {
        int nt = g_backend->lyric_tokens(target->model, mreq->lyrics);
        if (nt > PN_MU_LYRICS_MAX_TOKENS) {
            char msg[160];
            snprintf(msg, sizeof msg, "the lyrics are %d tokens; the model reads at most %d",
                     nt, PN_MU_LYRICS_MAX_TOKENS);
            hs_send_openai_error(client_fd, 413, "invalid_request_error", "lyrics_too_long",
                                 "lyrics", msg);
            return "error";
        }
    }
    uint64_t seed = mreq->has_seed ? mreq->seed : draw_seed();
    mu_stream s = { client_fd, mreq->stream, 0, 0, 0 };
    mu_done done[PN_MU_N_MAX];
    memset(done, 0, sizeof done);
    char err[MU_ERR_MAX] = "";
    int rc = PN_MUSIC_OK, made = 0;
    pthread_mutex_lock(target->lock);
    for (int i = 0; i < mreq->n && rc == PN_MUSIC_OK; i++) {
        s.index = i;
        rc = make_song(target, mreq, (seed + (uint64_t)i) & MU_SEED_MASK, &s, &done[i],
                       lm_tokens, err, sizeof err);
        made += rc == PN_MUSIC_OK;
    }
    pthread_mutex_unlock(target->lock);
    const char *finish = "stop";
    if (rc == PN_MUSIC_OK && !s.gone)
        send_songs(&s, mreq, done, made, *lm_tokens);
    else if (rc == PN_MUSIC_ESTOPPED || s.gone)
        finish = "cancelled";
    else {
        send_failure(&s, rc, err);
        finish = "error";
    }
    for (int i = 0; i < PN_MU_N_MAX; i++)
        free(done[i].bytes);
    return finish;
}

/* The named model; one loaded model also answers for any name outside gateway mode (the chat
 * and embeddings rule). Sends the error and returns NULL. */
static mr_entry *mu_route(int client_fd, mr_registry *reg, const char *name)
{
    mr_entry *entry = name && name[0] ? mr_acquire(reg, name) : mr_acquire(reg, NULL);
    if (!entry && name && name[0] && !pn_gateway_enabled() && mr_count(reg) == 1)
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

void oai_handle_music(int client_fd, mr_registry *reg, const hs_request *req)
{
    char id[MU_ID_MAX];
    pn_request_id_new("mu-", id, sizeof(id));
    const char *tenant = pn_gateway_enabled() ? pn_gateway_thread_tenant() : NULL;
    pn_usage_counts usage = {0};
    pn_mu_request mreq;
    pn_mu_refusal why;
    if (pn_mu_request_parse(req->body, &mreq, &why) != 0) {
        hs_send_openai_error(client_fd, why.status, "invalid_request_error", why.code, why.param,
                             why.message);
        pn_usage_line_log(id, tenant, NULL, &usage, "error");
        return;
    }
    mr_entry *entry = mu_route(client_fd, reg, mreq.model);
    if (!entry) {
        pn_usage_line_log(id, tenant, mreq.model, &usage, "error");
        pn_mu_request_free(&mreq);
        return;
    }
    oai_music_target target = { entry->name, entry->model, entry->state, &entry->gen_lock };
    const char *finish = oai_music_answer(client_fd, &target, &mreq, &usage.completion);
    usage.choices = strcmp(finish, "stop") == 0 ? mreq.n : 0;
    pn_usage_line_log(id, tenant, entry->name, &usage, finish);
    mr_release(reg, entry);
    pn_mu_request_free(&mreq);
}
