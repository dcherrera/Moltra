/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   openai_audio_stream.c
 * @brief  Live transcription sessions (see openai_audio_stream.h) over the backend's stream calls.
 * @status complete
 * @issues None
 * @todo   None
 *
 * The session table is process-wide (a mutex). A session is busy while one request runs on it (a second is 409),
 * and is checked against the routed model on every request: the stream borrowed that model's state, so a session
 * whose model is no longer the entry's (unloaded, reloaded) is dropped, never called. Closing a stream frees only
 * its own buffers, so the idle sweep and a drop need no model lock.
 *
 * A background session (open {background: true}) never decodes inside a push: the push queues its audio and answers
 * at once with the last decode's text, then, when no decode runs, that request's thread runs the decode loop after
 * the answer (still holding the routed entry): append what is queued, one catch-up re-decode, again while audio
 * comes. dictate and finish wait for the pass that runs, then hand the queued audio to the stream first. A session
 * dropped while its decode or a request runs is closed by whichever ends last.
 *
 * A dictate open takes the model's seat from a wake session (one still waiting for its word): the wake session is
 * dropped (its next request is 404) and its client opens again later. A wake open, or a dictate open while a
 * dictation holds the seat, is 429.
 */
#include "openai_audio_stream.h"

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>

#include "json_reader.h"
#include "json_writer.h"
#include "request_id.h"
#include "transcription_request.h"

#define SID_MAX 48
#define ERR_MAX 256

typedef struct {
    char id[SID_MAX];
    char model_name[128];
    pn_model *model;
    pn_state *state;
    void *stream;
    int rate, f32, mode, busy;
    double interval_s, last;
    /* background decode (g_lock) */
    int bg, decoding, want, doomed, fresh, bg_err;
    float *pend;                  /* audio not handed to the stream yet */
    size_t pend_n, pend_cap, recv_n;
    pn_asr_stream_info snap;      /* the last decode's info; its text is snap_text (owned) */
    char *snap_text;
} tx_session;

static tx_session g_sessions[PN_AUDIO_MAX_SESSIONS];
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_decoded = PTHREAD_COND_INITIALIZER;   /* a background decode ended */

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static double idle_limit(void)
{
    const char *v = getenv("PN_AUDIO_SESSION_IDLE_S");
    double s = v ? atof(v) : 0;
    return s > 0 ? s : 60.0;
}

static void drop_locked(tx_session *s)
{
    if (s->decoding || s->busy) {   /* its decode or request uses the stream: the one that ends last closes it */
        s->doomed = 1;
        return;
    }
    const pn_audio_backend *b = oai_audio_backend();
    if (s->stream && b && b->stream_close)
        b->stream_close(s->stream);
    free(s->pend);
    free(s->snap_text);
    memset(s, 0, sizeof(*s));
}

static void sweep_locked(void)
{
    double t = now_s(), lim = idle_limit();
    for (int i = 0; i < PN_AUDIO_MAX_SESSIONS; i++)
        if (g_sessions[i].id[0] && !g_sessions[i].busy && !g_sessions[i].decoding && t - g_sessions[i].last > lim)
            drop_locked(&g_sessions[i]);
}

void oai_audio_sessions_reset(void)
{
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < PN_AUDIO_MAX_SESSIONS; i++)
        if (g_sessions[i].id[0])
            drop_locked(&g_sessions[i]);
    pthread_mutex_unlock(&g_lock);
}

int oai_audio_session_model(const char *id, char *out, size_t cap)
{
    int rc = -1;
    pthread_mutex_lock(&g_lock);
    sweep_locked();
    for (int i = 0; i < PN_AUDIO_MAX_SESSIONS; i++)
        if (g_sessions[i].id[0] && strcmp(g_sessions[i].id, id) == 0) {
            snprintf(out, cap, "%s", g_sessions[i].model_name);
            rc = 0;
        }
    pthread_mutex_unlock(&g_lock);
    return rc;
}

static void bad(int fd, int status, const char *code, const char *param, const char *msg)
{
    const char *type = status == 429 ? "rate_limit_error" : status >= 500 ? "server_error" : "invalid_request_error";
    hs_send_openai_error(fd, status, type, code, param, msg);
}

/* Path after the sessions prefix: "" (open), "/{id}" or "/{id}/{action}". 0, or -1 for another path. */
static int split_path(const char *path, char *id, char *action)
{
    size_t p = strlen(PN_AUDIO_SESSION_PATH);
    if (strncmp(path, PN_AUDIO_SESSION_PATH, p) != 0)
        return -1;
    const char *rest = path + p;
    id[0] = action[0] = 0;
    if (rest[0] == 0 || rest[0] == '?')
        return 0;
    if (rest[0] != '/')
        return -1;
    rest++;
    const char *slash = strchr(rest, '/');
    size_t n = slash ? (size_t)(slash - rest) : strcspn(rest, "?");
    if (n == 0 || n >= SID_MAX)
        return -1;
    memcpy(id, rest, n);
    id[n] = 0;
    if (slash) {
        size_t a = strcspn(slash + 1, "?");
        if (a == 0 || a >= 16)
            return -1;
        memcpy(action, slash + 1, a);
        action[a] = 0;
    }
    return 0;
}

int oai_audio_session_route(const hs_request *req)
{
    char id[SID_MAX], action[16];
    if (!req->path || split_path(req->path, id, action) != 0)
        return 0;
    if (strcmp(req->method, "POST") == 0)
        return id[0] == 0 || strcmp(action, "audio") == 0 || strcmp(action, "dictate") == 0 ||
               strcmp(action, "finish") == 0;
    return strcmp(req->method, "DELETE") == 0 && id[0] && !action[0];
}

static const char *mode_name(int mode)
{
    return mode == PN_ASR_STREAM_WAKE ? "wake" : "dictate";
}

/* The open body's fields. 0, or -1 with the error sent. */
static int parse_open(int fd, const hs_request *req, int *rate, int *f32, int *bg, pn_asr_stream_opts *so,
                      const char **language, char *prompt, size_t prompt_cap)
{
    *rate = 16000;
    *f32 = 0;
    *bg = 0;
    memset(so, 0, sizeof(*so));
    *language = NULL;
    prompt[0] = 0;
    if (!req->body || req->body_len == 0)
        return 0;
    jr_value *v = jr_parse(req->body);
    if (!v || jr_kind(v) != JR_OBJECT) {
        jr_free(v);
        bad(fd, 400, "invalid_json", NULL, "the body is not a JSON object");
        return -1;
    }
    const jr_value *f;
    const char *why = NULL, *param = NULL;
    if ((f = jr_object_get(v, "sample_rate")))
        *rate = (int)jr_as_number(f, -1);
    if ((f = jr_object_get(v, "format"))) {
        const char *s = jr_as_string(f);
        *f32 = s && strcmp(s, "f32le") == 0;
        if (!s || (!*f32 && strcmp(s, "pcm16le") != 0))
            why = "format must be pcm16le or f32le", param = "format";
    }
    if ((f = jr_object_get(v, "mode"))) {
        const char *s = jr_as_string(f);
        so->mode = s && strcmp(s, "wake") == 0 ? PN_ASR_STREAM_WAKE : PN_ASR_STREAM_DICTATE;
        if (!s || (so->mode == PN_ASR_STREAM_DICTATE && strcmp(s, "dictate") != 0))
            why = "mode must be dictate or wake", param = "mode";
    }
    if ((f = jr_object_get(v, "window_s")))
        so->window_s = jr_as_number(f, -1);
    if ((f = jr_object_get(v, "interval_s")))
        so->interval_s = jr_as_number(f, -1);
    if ((f = jr_object_get(v, "language")) && jr_as_string(f) && jr_as_string(f)[0]) {
        *language = pn_tx_language_name(jr_as_string(f));
        if (!*language)
            why = "unknown language", param = "language";
    }
    if ((f = jr_object_get(v, "prompt")) && jr_as_string(f))
        snprintf(prompt, prompt_cap, "%s", jr_as_string(f));
    if ((f = jr_object_get(v, "background")))
        *bg = jr_as_bool(f, false);
    if (!why && (so->window_s < 0 || so->interval_s < 0))
        why = "window_s and interval_s must be numbers", param = so->window_s < 0 ? "window_s" : "interval_s";
    jr_free(v);
    if (why) {
        bad(fd, 400, "invalid_value", param, why);
        return -1;
    }
    return 0;
}

static void do_open(int fd, const oai_audio_target *t, const hs_request *req)
{
    const pn_audio_backend *b = oai_audio_backend();
    if (!b || !b->stream_open || !oai_audio_model_transcribes(t->model)) {
        bad(fd, 400, "model_not_supported", "model", "this model does not transcribe live audio");
        return;
    }
    int rate, f32, bg;
    pn_asr_stream_opts so;
    const char *language;
    char prompt[2048], err[ERR_MAX] = "";
    if (parse_open(fd, req, &rate, &f32, &bg, &so, &language, prompt, sizeof prompt) != 0)
        return;
    bg = bg && b->stream_append && b->stream_update;   /* a backend without them decodes in the push */
    pthread_mutex_lock(&g_lock);
    sweep_locked();
    if (so.mode == PN_ASR_STREAM_DICTATE)
        for (int i = 0; i < PN_AUDIO_MAX_SESSIONS; i++)   /* a dictation takes the seat from a wake listener */
            if (g_sessions[i].id[0] && !g_sessions[i].doomed && g_sessions[i].model == t->model &&
                g_sessions[i].mode == PN_ASR_STREAM_WAKE) {
                fprintf(stderr, "asr: session %s (wake) dropped: a dictation took the seat\n", g_sessions[i].id);
                drop_locked(&g_sessions[i]);
            }
    tx_session *slot = NULL;
    int taken = 0;
    for (int i = 0; i < PN_AUDIO_MAX_SESSIONS; i++) {
        if (g_sessions[i].id[0] && !g_sessions[i].doomed && g_sessions[i].model == t->model)
            taken = 1;   /* a dropped one whose last decode still runs does not count */
        if (!g_sessions[i].id[0] && !slot)
            slot = &g_sessions[i];
    }
    if (taken || !slot) {
        pthread_mutex_unlock(&g_lock);
        bad(fd, 429, "session_limit", NULL, taken ? "this model already has a live session (finish or delete it)"
                                                  : "too many live sessions");
        return;
    }
    slot->busy = 1;
    slot->model = t->model;   /* the seat is held while it opens: a second open is 429, a dictation may take it */
    slot->mode = so.mode;
    pn_request_id_new("asr-", slot->id, sizeof(slot->id));
    pthread_mutex_unlock(&g_lock);

    pn_audio_asr_opts opts = { language, prompt[0] ? prompt : NULL };
    pthread_mutex_lock(t->lock);
    void *stream = b->stream_open(t->model, t->state, rate, &opts, &so, err, sizeof err);
    pn_asr_stream_info info;
    if (stream)
        b->stream_get(stream, &info);
    pthread_mutex_unlock(t->lock);

    pthread_mutex_lock(&g_lock);
    if (!stream) {
        memset(slot, 0, sizeof(*slot));
        pthread_mutex_unlock(&g_lock);
        bad(fd, 400, "invalid_value", NULL, err[0] ? err : "the session could not be opened");
        return;
    }
    if (slot->doomed) {   /* a dictation took the seat while this wake session opened */
        slot->stream = stream;
        slot->busy = 0;
        drop_locked(slot);
        pthread_mutex_unlock(&g_lock);
        bad(fd, 429, "session_limit", NULL, "this model already has a live session (finish or delete it)");
        return;
    }
    snprintf(slot->model_name, sizeof(slot->model_name), "%s", t->name ? t->name : "");
    slot->model = t->model;
    slot->state = t->state;
    slot->stream = stream;
    slot->rate = rate;
    slot->f32 = f32;
    slot->mode = info.mode;
    slot->interval_s = so.interval_s > 0 ? so.interval_s : 2.0;
    slot->bg = bg;
    slot->snap = info;
    slot->snap_text = NULL;
    slot->last = now_s();
    slot->busy = 0;
    json_writer jw;
    char id[SID_MAX];
    snprintf(id, sizeof id, "%s", slot->id);
    pthread_mutex_unlock(&g_lock);
    if (!jw_init(&jw)) {
        bad(fd, 500, "server_error", NULL, "out of memory");
        return;
    }
    jw_raw(&jw, "{\"id\":");
    jw_string(&jw, id);
    jw_printf(&jw, ",\"object\":\"transcription.session\",\"sample_rate\":%d,\"format\":\"%s\",\"mode\":\"%s\","
                   "\"interval_s\":%.3f,\"background\":%s}", rate, f32 ? "f32le" : "pcm16le", mode_name(info.mode),
              so.interval_s > 0 ? so.interval_s : 2.0, bg ? "true" : "false");
    if (jw.oom)
        bad(fd, 500, "server_error", NULL, "out of memory");
    else
        hs_send_json(fd, 201, jw.data);
    jw_free(&jw);
}

/* The session `id` on target's model, marked busy; NULL with the error sent. */
static tx_session *take(int fd, const oai_audio_target *t, const char *id)
{
    pthread_mutex_lock(&g_lock);
    sweep_locked();
    tx_session *s = NULL;
    for (int i = 0; i < PN_AUDIO_MAX_SESSIONS && !s; i++)
        if (g_sessions[i].id[0] && strcmp(g_sessions[i].id, id) == 0)
            s = &g_sessions[i];
    if (s && s->doomed)
        s = NULL;   /* dropped while its decode runs: gone */
    if (s && !s->busy && (s->model != t->model || s->state != t->state)) {
        drop_locked(s);   /* its model is gone: never call the stream again */
        s = NULL;
    }
    if (s && s->busy) {
        pthread_mutex_unlock(&g_lock);
        bad(fd, 409, "session_busy", NULL, "another request is running on this session");
        return NULL;
    }
    if (s)
        s->busy = 1;
    pthread_mutex_unlock(&g_lock);
    if (!s)
        bad(fd, 404, "session_not_found", NULL, "no live session with this id");
    return s;
}

static void give_back(tx_session *s, int drop)
{
    pthread_mutex_lock(&g_lock);
    s->busy = 0;
    if (drop || s->doomed)   /* doomed: dropped while this request ran (a dictation took the seat) */
        drop_locked(s);
    else
        s->last = now_s();
    pthread_mutex_unlock(&g_lock);
}

static void send_info(int fd, const pn_asr_stream_info *info)
{
    json_writer jw;
    if (!jw_init(&jw)) {
        bad(fd, 500, "server_error", NULL, "out of memory");
        return;
    }
    jw_raw(&jw, "{\"text\":");
    jw_string(&jw, info->text ? info->text : "");
    jw_printf(&jw, ",\"stable_bytes\":%zu,\"updated\":%s,\"audio_s\":%.3f,\"decoded_s\":%.3f,\"decode_ms\":%.1f,"
                   "\"silence_s\":%.1f,\"mode\":\"%s\"}", info->stable_bytes, info->updates > 0 ? "true" : "false",
              info->audio_s, info->decoded_s, info->decode_ms, info->silence_s, mode_name(info->mode));
    if (jw.oom)
        bad(fd, 500, "server_error", NULL, "out of memory");
    else
        hs_send_json(fd, 200, jw.data);
    jw_free(&jw);
}

/* ---- background sessions ---- */

/* Queue pcm on the session (g_lock held). 0, or -1 out of memory. */
static int pend_append_locked(tx_session *s, const float *pcm, size_t n)
{
    if (n == 0)
        return 0;
    if (s->pend_n + n > s->pend_cap) {
        size_t cap = s->pend_cap ? s->pend_cap : 16384;
        while (cap < s->pend_n + n)
            cap *= 2;
        float *g = realloc(s->pend, cap * sizeof(float));
        if (!g)
            return -1;
        s->pend = g;
        s->pend_cap = cap;
    }
    memcpy(s->pend + s->pend_n, pcm, n * sizeof(float));
    s->pend_n += n;
    return 0;
}

/* The stream's info as the last decode left it (g_lock held); `text` takes over the snapshot's. */
static void snap_store_locked(tx_session *s, const pn_asr_stream_info *info, char *text)
{
    free(s->snap_text);
    s->snap_text = text;
    s->snap = *info;
    s->mode = info->mode;
    s->snap.text = NULL;
}

/* The queued audio, moved out (g_lock held): the caller frees *pcm. */
static size_t pend_take_locked(tx_session *s, float **pcm)
{
    size_t n = s->pend_n;
    *pcm = s->pend;
    s->pend = NULL;
    s->pend_n = s->pend_cap = 0;
    return n;
}

/* Run on a push's thread after its answer: hand the queued audio to the stream and catch the decode up, while audio
 * comes and nobody waits for the stream. */
static void decode_loop(const oai_audio_target *t, tx_session *s)
{
    const pn_audio_backend *b = oai_audio_backend();
    pthread_mutex_lock(&g_lock);
    while (!s->doomed && !s->want && s->pend_n > 0) {
        float *pcm;
        size_t n = pend_take_locked(s, &pcm);
        pthread_mutex_unlock(&g_lock);
        pn_asr_stream_info info;
        pthread_mutex_lock(t->lock);
        int rc = b->stream_append(s->stream, pcm, n);
        if (rc == 0)
            rc = b->stream_update(s->stream);
        b->stream_get(s->stream, &info);
        char *text = strdup(info.text ? info.text : "");
        pthread_mutex_unlock(t->lock);
        free(pcm);
        pthread_mutex_lock(&g_lock);
        if (text)
            snap_store_locked(s, &info, text);
        s->fresh |= rc > 0;
        s->last = now_s();
        if (rc < 0) {
            s->bg_err = rc;   /* the next push answers it */
            break;
        }
    }
    s->decoding = 0;
    if (s->doomed)
        drop_locked(s);
    pthread_cond_broadcast(&g_decoded);
    pthread_mutex_unlock(&g_lock);
}

/* dictate / finish on a background session (busy is ours): wait for the decode that runs, then hand the queued audio
 * to the stream (under the model's lock, which the caller holds next). */
static void bg_settle(const oai_audio_target *t, tx_session *s)
{
    const pn_audio_backend *b = oai_audio_backend();
    float *pcm;
    pthread_mutex_lock(&g_lock);
    s->want = 1;
    while (s->decoding)
        pthread_cond_wait(&g_decoded, &g_lock);
    s->want = 0;
    size_t n = pend_take_locked(s, &pcm);
    pthread_mutex_unlock(&g_lock);
    if (n) {
        pthread_mutex_lock(t->lock);
        b->stream_append(s->stream, pcm, n);   /* past the longest pass: the rest is not kept (finish what is) */
        pthread_mutex_unlock(t->lock);
    }
    free(pcm);
}

/* A background push: queue, answer with the last decode's text at once, then decode when nobody else is. */
static void do_audio_bg(int fd, const oai_audio_target *t, tx_session *s, const float *pcm, size_t n)
{
    pthread_mutex_lock(&g_lock);
    int err = s->bg_err;
    s->bg_err = 0;
    int oom = !err && pend_append_locked(s, pcm, n) != 0;
    if (!err && !oom)
        s->recv_n += n;
    pn_asr_stream_info info = s->snap;
    char *text = strdup(s->snap_text ? s->snap_text : "");
    info.audio_s = (double)s->recv_n / s->rate;   /* every sample the session got: the clock dictate reads */
    info.updates = s->fresh;
    info.decode_ms = s->fresh ? s->snap.decode_ms : 0;
    s->fresh = 0;
    int run = !err && !oom && !s->decoding && !s->want && !s->doomed;
    s->decoding |= run;
    s->busy = 0;   /* the next push may queue while this one decodes */
    s->last = now_s();
    if (s->doomed)
        drop_locked(s);   /* a dictation took the seat while this push ran: its next request is 404 */
    pthread_mutex_unlock(&g_lock);
    if (err == PN_AUDIO_ETOOLONG)
        bad(fd, 413, "audio_too_long", NULL, "the session holds the model's longest pass: finish it and open another");
    else if (err)
        bad(fd, 500, "server_error", NULL, "transcription failed (see the server log)");
    else if (oom || !text)
        bad(fd, 500, "server_error", NULL, "out of memory");
    else {
        info.text = text;
        send_info(fd, &info);
    }
    free(text);
    if (!run)
        return;
    shutdown(fd, SHUT_WR);   /* the client has its answer; what follows is the session's decode */
    decode_loop(t, s);
}

static void do_audio(int fd, const oai_audio_target *t, tx_session *s, const hs_request *req)
{
    const pn_audio_backend *b = oai_audio_backend();
    size_t len = req->body ? req->body_len : 0, width = s->f32 ? 4 : 2, n = len / width;
    if (len % width) {
        give_back(s, 0);
        bad(fd, 400, "invalid_audio", NULL, s->f32 ? "f32le audio must be whole 4-byte samples"
                                                   : "pcm16le audio must be whole 2-byte samples");
        return;
    }
    float *pcm = n ? malloc(n * sizeof(float)) : NULL;
    if (n && !pcm) {
        give_back(s, 0);
        bad(fd, 500, "server_error", NULL, "out of memory");
        return;
    }
    const unsigned char *u = (const unsigned char *)req->body;
    for (size_t i = 0; i < n; i++) {
        if (s->f32) {
            uint32_t w = (uint32_t)u[4 * i] | (uint32_t)u[4 * i + 1] << 8 | (uint32_t)u[4 * i + 2] << 16 |
                         (uint32_t)u[4 * i + 3] << 24;
            memcpy(&pcm[i], &w, 4);
        } else {
            pcm[i] = (float)(int16_t)(u[2 * i] | u[2 * i + 1] << 8) / 32768.0f;
        }
    }
    if (s->bg) {
        do_audio_bg(fd, t, s, pcm, n);
        free(pcm);
        return;
    }
    pn_asr_stream_info info;
    pthread_mutex_lock(t->lock);
    int rc = b->stream_push(s->stream, pcm, n);
    b->stream_get(s->stream, &info);
    if (rc >= 0)
        send_info(fd, &info);   /* text is the stream's: send before anything else touches it */
    pthread_mutex_unlock(t->lock);
    free(pcm);
    give_back(s, 0);
    if (rc == PN_AUDIO_ETOOLONG)
        bad(fd, 413, "audio_too_long", NULL, "the session holds the model's longest pass: finish it and open another");
    else if (rc < 0)
        bad(fd, 500, "server_error", NULL, "transcription failed (see the server log)");
}

static void do_dictate(int fd, const oai_audio_target *t, tx_session *s, const hs_request *req)
{
    const pn_audio_backend *b = oai_audio_backend();
    jr_value *v = req->body && req->body_len ? jr_parse(req->body) : NULL;
    const jr_value *f = v ? jr_object_get(v, "start_s") : NULL;
    double start = f ? jr_as_number(f, -1) : -1;
    jr_free(v);
    if (start < 0) {
        give_back(s, 0);
        bad(fd, 400, "invalid_value", "start_s", "start_s (seconds of session audio) is required");
        return;
    }
    if (s->bg)
        bg_settle(t, s);
    pn_asr_stream_info info;
    pthread_mutex_lock(t->lock);
    int rc = b->stream_dictate(s->stream, start);
    b->stream_get(s->stream, &info);
    char *text = s->bg ? strdup(info.text ? info.text : "") : NULL;
    pthread_mutex_unlock(t->lock);
    pthread_mutex_lock(&g_lock);
    if (text)
        snap_store_locked(s, &info, text);   /* a dictation starts with no text */
    s->mode = info.mode;   /* dictating now: a dictate open no longer takes its seat */
    pthread_mutex_unlock(&g_lock);
    give_back(s, 0);
    if (rc != 0) {
        bad(fd, 400, "invalid_value", "start_s", "start_s is outside the kept wake window, or the session dictates");
        return;
    }
    char body[128];
    snprintf(body, sizeof body, "{\"mode\":\"%s\",\"audio_s\":%.3f}", mode_name(info.mode), info.audio_s);
    hs_send_json(fd, 200, body);
}

static void do_finish(int fd, const oai_audio_target *t, tx_session *s)
{
    const pn_audio_backend *b = oai_audio_backend();
    pn_audio_asr_result r;
    memset(&r, 0, sizeof r);
    char err[ERR_MAX] = "";
    if (s->bg)
        bg_settle(t, s);
    pthread_mutex_lock(t->lock);
    int rc = b->stream_finish(s->stream, &r, err, sizeof err);
    pthread_mutex_unlock(t->lock);
    give_back(s, 1);
    json_writer jw;
    if (rc != PN_AUDIO_OK || !jw_init(&jw)) {
        if (b->result_free)
            b->result_free(&r);
        bad(fd, 500, "server_error", NULL, err[0] ? err : "transcription failed");
        return;
    }
    jw_raw(&jw, "{\"text\":");
    jw_string(&jw, r.text ? r.text : "");
    if (r.language[0]) {
        char lower[32];
        pn_tx_language_lower(r.language, lower, sizeof lower);
        jw_raw(&jw, ",\"language\":");
        jw_string(&jw, lower);
    }
    jw_printf(&jw, ",\"usage\":{\"type\":\"duration\",\"seconds\":%.3f,\"output_tokens\":%d}}", r.audio_s,
              r.n_tokens);
    if (b->result_free)
        b->result_free(&r);
    if (jw.oom)
        bad(fd, 500, "server_error", NULL, "out of memory");
    else
        hs_send_json(fd, 200, jw.data);
    jw_free(&jw);
}

void oai_audio_session_request(int client_fd, const oai_audio_target *target, const hs_request *req)
{
    char id[SID_MAX], action[16];
    if (!oai_audio_session_route(req) || split_path(req->path, id, action) != 0) {
        bad(client_fd, 404, "not_found", NULL, "no such session route");
        return;
    }
    if (!id[0]) {
        do_open(client_fd, target, req);
        return;
    }
    tx_session *s = take(client_fd, target, id);
    if (!s)
        return;
    if (strcmp(req->method, "DELETE") == 0) {
        give_back(s, 1);
        hs_send_body(client_fd, 204, "application/json", "", 0);
    } else if (strcmp(action, "audio") == 0) {
        do_audio(client_fd, target, s, req);
    } else if (strcmp(action, "dictate") == 0) {
        do_dictate(client_fd, target, s, req);
    } else {
        do_finish(client_fd, target, s);
    }
}

void oai_handle_transcription_sessions(int client_fd, mr_registry *reg, const hs_request *req)
{
    char id[SID_MAX], action[16], name[128] = "";
    if (!oai_audio_session_route(req) || split_path(req->path, id, action) != 0) {
        bad(client_fd, 404, "not_found", NULL, "no such session route");
        return;
    }
    if (id[0] && oai_audio_session_model(id, name, sizeof name) != 0) {
        bad(client_fd, 404, "session_not_found", NULL, "no live session with this id");
        return;
    }
    if (!id[0] && req->body && req->body_len) {
        jr_value *v = jr_parse(req->body);
        const jr_value *m = v ? jr_object_get(v, "model") : NULL;
        if (m && jr_as_string(m))
            snprintf(name, sizeof name, "%s", jr_as_string(m));
        jr_free(v);
    }
    mr_entry *entry = oai_audio_route(client_fd, reg, name);
    if (!entry)
        return;
    oai_audio_target target = { entry->name, entry->model, entry->state, &entry->gen_lock };
    oai_audio_session_request(client_fd, &target, req);
    mr_release(reg, entry);
}
