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
 * dropped while its decode runs is closed by that decode when it ends.
 *
 * Several live sessions on one model (the target's pool, mr_asr_pool_size): each session takes a pool state no other
 * session holds (a dropped one whose decode still runs keeps its own), so each one's live cache and KV stay its own.
 * Their passes take turns in arrival order (turn_lock: a FIFO ticket per model lock, then the lock), so a session
 * whose decode loop relocks right away queues behind the one that waits. Where the model stacks several sequences
 * in one forward (on the die), the passes waiting at once run as one round instead (asr_gang.h): each session's
 * pass on its own thread, their decoder rows in one stacked call, each result the one it gets alone. With several
 * copies of the model (replicas on other dies) an open goes to the copy with the fewest live sessions and every
 * later request of the session to the copy its stream runs on. Without a pool, one live session borrows the
 * entry's state (429 for a second).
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

#include "asr_backend.h"
#include "asr_gang.h"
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
    pn_state *state;              /* the entry's state: who the session belongs to (a reload changes it) */
    pn_state *own;                /* the state its stream decodes on (state, or a pool state) */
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

/* Pass turns, one queue per model lock (g_lock): tickets in arrival order. */
typedef struct {
    pthread_mutex_t *lock;
    unsigned long next, serving;
} pass_turn;

static pass_turn g_turns[PN_AUDIO_MAX_SESSIONS];
static pthread_cond_t g_turn = PTHREAD_COND_INITIALIZER;

/* Wait for this request's turn on the model behind lock, then take it. */
static void turn_lock_on(pthread_mutex_t *lock)
{
    pthread_mutex_lock(&g_lock);
    pass_turn *q = NULL, *idle = NULL;
    for (int i = 0; i < PN_AUDIO_MAX_SESSIONS && !q; i++) {
        if (g_turns[i].lock == lock)
            q = &g_turns[i];
        else if (!idle && g_turns[i].next == g_turns[i].serving)
            idle = &g_turns[i];   /* nobody holds or waits for a ticket on it */
    }
    if (!q && idle) {
        q = idle;
        q->lock = lock;
    }
#if defined(PN_AUDIO_STREAM_RED) && PN_AUDIO_STREAM_RED == 2   /* red: no turns, the plain model lock */
    q = NULL;
#endif
    if (q) {
        unsigned long me = q->next++;
        while (q->serving != me)
            pthread_cond_wait(&g_turn, &g_lock);
    }
    pthread_mutex_unlock(&g_lock);
    pthread_mutex_lock(lock);
}

static void turn_unlock_on(pthread_mutex_t *lock)
{
    pthread_mutex_unlock(lock);
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < PN_AUDIO_MAX_SESSIONS; i++)
        if (g_turns[i].lock == lock && g_turns[i].serving != g_turns[i].next) {
            g_turns[i].serving++;
            break;
        }
    pthread_cond_broadcast(&g_turn);
    pthread_mutex_unlock(&g_lock);
}

/* A stream call's hold on t's model: a pass round of the model's gang when its passes stack (several sessions, on
 * the die: asr_gang.h), else the model's turn. */
static asr_gang *gang_of(const oai_audio_target *t)
{
    return t->pool && t->n_pool > 1 && oai_audio_backend() == pn_asr_audio_backend()   /* the engine's own streams */
               ? asr_gang_for(t->model, t->lock, turn_lock_on, turn_unlock_on)
               : NULL;
}

static void turn_lock(const oai_audio_target *t)
{
    asr_gang *g = gang_of(t);
    if (g)
        asr_gang_enter(g);
    else
        turn_lock_on(t->lock);
}

static void turn_unlock(const oai_audio_target *t)
{
    asr_gang *g = gang_of(t);
    if (g)
        asr_gang_leave(g);
    else
        turn_unlock_on(t->lock);
}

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
    if (s->decoding) {   /* its decode uses the stream: it closes it when it ends */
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
    tx_session *slot = NULL;
    int live = 0, limit = t->pool && t->n_pool > 0 ? t->n_pool : 1;
    for (int i = 0; i < PN_AUDIO_MAX_SESSIONS; i++) {
        if (g_sessions[i].id[0] && !g_sessions[i].doomed && g_sessions[i].model == t->model)
            live++;   /* a dropped one whose last decode still runs does not count */
        if (!g_sessions[i].id[0] && !slot)
            slot = &g_sessions[i];
    }
    pn_state *own = NULL;   /* a state no session of this model holds (a doomed one's decode still uses its own) */
    for (int p = 0; p < limit && !own; p++) {
        pn_state *c = t->pool && t->n_pool > 0 ? t->pool[p] : t->state;
        int held = 0;
        for (int i = 0; i < PN_AUDIO_MAX_SESSIONS && !held; i++)
            held = g_sessions[i].id[0] && g_sessions[i].model == t->model && g_sessions[i].own == c;
#if defined(PN_AUDIO_STREAM_RED) && PN_AUDIO_STREAM_RED == 1   /* red: every session on the pool's first state */
        held = p > 0;
#endif
        own = held ? NULL : c;
    }
    if (live >= limit || !own || !slot) {
        pthread_mutex_unlock(&g_lock);
        bad(fd, 429, "session_limit", NULL, live >= limit || !own
                                                ? (limit > 1 ? "this model's live sessions are all taken (finish or "
                                                               "delete one)"
                                                             : "this model already has a live session (finish or "
                                                               "delete it)")
                                                : "too many live sessions");
        return;
    }
    slot->busy = 1;
    slot->model = t->model;   /* held from here: another open picks another state */
    slot->own = own;
    pn_request_id_new("asr-", slot->id, sizeof(slot->id));
    pthread_mutex_unlock(&g_lock);

    pn_audio_asr_opts opts = { language, prompt[0] ? prompt : NULL };
    turn_lock(t);
    void *stream = b->stream_open(t->model, own, rate, &opts, &so, err, sizeof err);
    pn_asr_stream_info info;
    if (stream)
        b->stream_get(stream, &info);
    turn_unlock(t);

    pthread_mutex_lock(&g_lock);
    if (!stream) {
        memset(slot, 0, sizeof(*slot));
        pthread_mutex_unlock(&g_lock);
        bad(fd, 400, "invalid_value", NULL, err[0] ? err : "the session could not be opened");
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
    if (drop)
        drop_locked(s);
    else {
        s->busy = 0;
        s->last = now_s();
    }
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
        turn_lock(t);
        int rc = b->stream_append(s->stream, pcm, n);
        if (rc == 0)
            rc = b->stream_update(s->stream);
        b->stream_get(s->stream, &info);
        char *text = strdup(info.text ? info.text : "");
        turn_unlock(t);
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
        turn_lock(t);
        b->stream_append(s->stream, pcm, n);   /* past the longest pass: the rest is not kept (finish what is) */
        turn_unlock(t);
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
    int run = !err && !oom && !s->decoding && !s->want;
    s->decoding |= run;
    s->busy = 0;   /* the next push may queue while this one decodes */
    s->last = now_s();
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
    turn_lock(t);
    int rc = b->stream_push(s->stream, pcm, n);
    b->stream_get(s->stream, &info);
    if (rc >= 0)
        send_info(fd, &info);   /* text is the stream's: send before anything else touches it */
    turn_unlock(t);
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
    turn_lock(t);
    int rc = b->stream_dictate(s->stream, start);
    b->stream_get(s->stream, &info);
    char *text = s->bg ? strdup(info.text ? info.text : "") : NULL;
    turn_unlock(t);
    if (text) {
        pthread_mutex_lock(&g_lock);
        snap_store_locked(s, &info, text);   /* a dictation starts with no text */
        pthread_mutex_unlock(&g_lock);
    }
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
    turn_lock(t);
    int rc = b->stream_finish(s->stream, &r, err, sizeof err);
    turn_unlock(t);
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

/* Live sessions whose stream runs on `model` (g_lock not held). */
static int live_on(const pn_model *model)
{
    int n = 0;
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < PN_AUDIO_MAX_SESSIONS; i++)
        n += g_sessions[i].id[0] && !g_sessions[i].doomed && g_sessions[i].model == model;
    pthread_mutex_unlock(&g_lock);
    return n;
}

/* The session's model (NULL: no such session). */
static pn_model *session_model(const char *id)
{
    pn_model *m = NULL;
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < PN_AUDIO_MAX_SESSIONS && !m; i++)
        if (g_sessions[i].id[0] && strcmp(g_sessions[i].id, id) == 0)
            m = g_sessions[i].model;
    pthread_mutex_unlock(&g_lock);
    return m;
}

/* Several copies of the routed model (replicas on other dies): a session's requests go to the copy its stream runs
 * on, an open to the copy with the fewest live sessions (ties to the first loaded). `entry` is held; the one returned
 * is held instead. */
static mr_entry *pick_replica(mr_registry *reg, mr_entry *entry, const char *id)
{
    mr_entry *all[MR_MAX_MODELS];
#if defined(PN_AUDIO_STREAM_RED) && PN_AUDIO_STREAM_RED == 3   /* red: every request to the routed (first) copy */
    int n = 0, best = -1, fewest = 0;
#else
    int n = mr_acquire_replicas(reg, entry->name, all, MR_MAX_MODELS), best = -1, fewest = 0;
#endif
    pn_model *want = id[0] ? session_model(id) : NULL;
    for (int i = 0; i < n; i++) {
        int live = want ? 0 : live_on(all[i]->model);
        if (want ? all[i]->model == want : best < 0 || live < fewest) {
            best = i;
            fewest = live;
            if (want)
                break;
        }
    }
    if (best < 0) {   /* one copy, or the session's is gone: the routed one */
        for (int i = 0; i < n; i++)
            mr_release(reg, all[i]);
        return entry;
    }
    for (int i = 0; i < n; i++)
        if (i != best)
            mr_release(reg, all[i]);
    mr_release(reg, entry);
    return all[best];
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
    entry = pick_replica(reg, entry, id);
    oai_audio_target target = { entry->name, entry->model, entry->state, &entry->gen_lock, entry->asr_states,
                                entry->n_asr_states };
    oai_audio_session_request(client_fd, &target, req);
    mr_release(reg, entry);
}
