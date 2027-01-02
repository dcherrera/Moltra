/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * test_openai_audio_stream.c — /v1/audio/transcriptions/sessions through the real handler, over a socketpair, with
 * a fake stream backend (no model)
 *
 *   A. open: defaults and the fields the backend gets (rate, mode, window, interval, language name, prompt);
 *      bad format / mode / language / a model that does not transcribe are 400; the backend's refusal is 400 with
 *      its reason; a second session on the same model is 429, another model is fine;
 *   B. audio: pcm16le samples reach the backend as /32768 floats, f32le bit for bit; a half sample is 400; the
 *      reply carries text, stable_bytes, updated, audio_s, decode_ms, silence_s, mode; past the longest pass 413,
 *      a failed decode 500, the session kept;
 *   C. dictate: start_s required; the backend's refusal is 400; the reply has the mode;
 *   D. finish: text, language, usage; the session is gone (404) and closed; DELETE is 204 and closes;
 *   E. a session asked through another model's entry is 404 and dropped; an idle one is dropped;
 *   F. every backend call runs under the model's lock; the route matches only the session paths;
 *   G. background sessions (open {background: true}, a fake decode that takes 300 ms): a push answers at once while
 *      a decode runs, its audio queued; the next answer has the new text (updated) and decoded_s; finish waits for
 *      the decode and the stream gets every pushed sample first; a failed append is answered on the next push
 *      (413); DELETE answers at once and the stream closes when its decode ends; a backend without append/update
 *      opens a plain session.
 *   H. a pool of 3 states (a transcriber with max_sessions 3): three sessions open, each on its own pool state, the
 *      fourth is 429; a deleted session's state goes to the next open; a session dropped while its decode runs keeps
 *      its state until that decode ends; two background sessions' passes take turns in arrival order (A, B, A, B:
 *      A's decode loop relocks with audio queued while B waits).
 *
 * Red proof: -DPN_AUDIO_STREAM_RED=1 (every session on the pool's first state) fails H's own-state checks;
 * -DPN_AUDIO_STREAM_RED=2 (the plain model lock, no turns) fails H's order on Linux (glibc mutexes are not fair).
 *
 * No child processes.
 */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "../src/serve/openai_audio.h"
#include "../src/serve/openai_audio_stream.h"

static int g_failed;
#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        printf("  FAIL: %s\n", (msg)); \
        g_failed++; \
    } else { \
        printf("  ok: %s\n", (msg)); \
    } \
} while (0)

/* ---- the fake stream backend ---- */

static pn_model *const k_asr = (pn_model *)0x1, *const k_asr2 = (pn_model *)0x3, *const k_chat = (pn_model *)0x2;
static pthread_mutex_t *g_lock_of_call;   /* the model lock that must be held */
static int g_unlocked_calls, g_closed, g_push_rc, g_dictate_rc, g_open_fail;
static int g_seen_rate;
static pn_asr_stream_opts g_seen_so;
static char g_seen_language[32], g_seen_context[64];
static float g_seen_pcm[8];
static size_t g_seen_n;

typedef struct {
    double audio_s, decoded_s;
    pn_state *state;
    int mode;
    size_t appended;   /* background: samples append took */
    int passes;
} fake_stream;

static int g_append_rc;
static pn_state *g_seen_state;          /* the state the last open got */
static pn_state *const *g_pool;         /* the target's pool (H), or NULL */
static int g_n_pool;
static char g_order[64];                /* H: the stream ('A' + its pool index) of each background pass */
static size_t g_order_n;
static useconds_t g_update_us;   /* a background decode's time */
static size_t g_finish_appended;   /* what the stream had taken when finish ran */

static void note_lock(void)
{
    if (g_lock_of_call && pthread_mutex_trylock(g_lock_of_call) == 0) {
        g_unlocked_calls++;
        pthread_mutex_unlock(g_lock_of_call);
    }
}

static int fake_is_transcriber(const pn_model *m) { return m == k_asr || m == k_asr2; }

static void *fake_open(pn_model *model, pn_state *state, int rate, const pn_audio_asr_opts *opts,
                       const pn_asr_stream_opts *so, char *err, size_t err_cap)
{
    (void)model;
    note_lock();
    g_seen_state = state;
    g_seen_rate = rate;
    g_seen_so = *so;
    snprintf(g_seen_language, sizeof g_seen_language, "%s", opts->language ? opts->language : "");
    snprintf(g_seen_context, sizeof g_seen_context, "%s", opts->context ? opts->context : "");
    if (g_open_fail) {
        snprintf(err, err_cap, "sample_rate must be 8000-192000");
        return NULL;
    }
    fake_stream *f = calloc(1, sizeof *f);
    f->mode = so->mode;
    f->state = state;
    return f;
}

static int fake_push(void *s, const float *pcm, size_t n)
{
    note_lock();
    fake_stream *f = s;
    g_seen_n = n;
    memcpy(g_seen_pcm, pcm, (n < 8 ? n : 8) * sizeof(float));
    if (g_push_rc < 0)
        return g_push_rc;
    f->audio_s += (double)n / 16000.0;
    return n ? 1 : 0;
}

static void fake_get(void *s, pn_asr_stream_info *out)
{
    note_lock();
    fake_stream *f = s;
    memset(out, 0, sizeof *out);
    out->text = "hi \"there\"";
    out->stable_bytes = 3;
    out->mode = f->mode;
    out->updates = g_seen_n ? 1 : 0;
    out->audio_s = f->audio_s;
    out->decode_ms = 12.5;
    out->silence_s = 0.3;
    out->decoded_s = f->decoded_s;
}

static int fake_append(void *s, const float *pcm, size_t n)
{
    (void)pcm;
    note_lock();
    fake_stream *f = s;
    if (g_append_rc)
        return g_append_rc;
    f->appended += n;
    f->audio_s += (double)n / 16000.0;
    return 0;
}

static int fake_update(void *s)
{
    note_lock();
    fake_stream *f = s;
    usleep(g_update_us);
    for (int i = 0; g_pool && i < g_n_pool; i++)
        if (g_pool[i] == f->state && g_order_n + 1 < sizeof g_order)
            g_order[g_order_n++] = (char)('A' + i);
    f->passes++;
    f->decoded_s = f->audio_s;
    return 1;
}

static int fake_dictate(void *s, double start_s)
{
    note_lock();
    fake_stream *f = s;
    if (g_dictate_rc != 0 || start_s > f->audio_s)
        return -1;
    f->mode = PN_ASR_STREAM_DICTATE;
    return 0;
}

static int fake_finish(void *s, pn_audio_asr_result *out, char *err, size_t err_cap)
{
    (void)err; (void)err_cap;
    note_lock();
    g_finish_appended = ((fake_stream *)s)->appended;
    out->text = strdup("Hello there.");
    snprintf(out->language, sizeof out->language, "English");
    out->n_tokens = 4;
    out->audio_s = 2.5;
    return PN_AUDIO_OK;
}

static void fake_close(void *s) { free(s); g_closed++; }
static void fake_result_free(pn_audio_asr_result *r) { free(r->text); r->text = NULL; }

static const pn_audio_backend k_fake = { fake_is_transcriber, NULL,         fake_result_free, fake_open, fake_push,
                                         fake_get,            fake_dictate, fake_finish,      fake_close,
                                         fake_append,         fake_update };
static const pn_audio_backend k_fake_sync = { fake_is_transcriber, NULL,         fake_result_free, fake_open, fake_push,
                                              fake_get,            fake_dictate, fake_finish,      fake_close,
                                              NULL,                NULL };

/* ---- plumbing ---- */

static char *drain(int fd)
{
    size_t cap = 1 << 16, len = 0;
    char *buf = malloc(cap);
    for (;;) {
        ssize_t r = read(fd, buf + len, cap - len - 1);
        if (r <= 0 || (len += (size_t)r) + 1 >= cap)
            break;
    }
    buf[len] = '\0';
    return buf;
}

static pthread_mutex_t g_lock_a = PTHREAD_MUTEX_INITIALIZER, g_lock_b = PTHREAD_MUTEX_INITIALIZER;

static char *call(pn_model *m, const char *method, const char *path, const void *body, size_t len)
{
    hs_request req;
    memset(&req, 0, sizeof req);
    req.method = (char *)method;
    req.path = (char *)path;
    char *copy = malloc(len + 1);
    memcpy(copy, body ? body : "", len);
    copy[len] = 0;
    req.body = len ? copy : NULL;
    req.body_len = len;
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
        free(copy);
        return strdup("");
    }
    pthread_mutex_t *lock = m == k_asr2 ? &g_lock_b : &g_lock_a;
    g_lock_of_call = lock;
    oai_audio_target t = { m == k_asr2 ? "b" : "a", m, (pn_state *)0x10, lock, g_pool, g_n_pool };
    oai_audio_session_request(sv[1], &t, &req);
    close(sv[1]);
    char *out = drain(sv[0]);
    close(sv[0]);
    free(copy);
    return out;
}

static char *post_json(pn_model *m, const char *path, const char *json)
{
    return call(m, "POST", path, json, json ? strlen(json) : 0);
}

/* The id from an open reply, or "". */
static void reply_id(const char *r, char *id, size_t cap)
{
    const char *p = strstr(r, "\"id\":\"");
    id[0] = 0;
    if (p) {
        p += 6;
        size_t n = strcspn(p, "\"");
        snprintf(id, cap, "%.*s", (int)(n < cap ? n : cap - 1), p);
    }
}

static void path_of(char *out, size_t cap, const char *id, const char *action)
{
    if (snprintf(out, cap, "%s/%s%s%s", PN_AUDIO_SESSION_PATH, id, action ? "/" : "", action ? action : "") >=
        (int)cap) {   /* a cut path would address another session */
        fprintf(stderr, "path_of: session path too long: %s\n", id);
        exit(1);
    }
}

static void test_open(char *id, size_t cap)
{
    char *r = post_json(k_asr, PN_AUDIO_SESSION_PATH, NULL);
    CHECK(strstr(r, "HTTP/1.1 201") && strstr(r, "\"sample_rate\":16000") && strstr(r, "\"format\":\"pcm16le\"") &&
              strstr(r, "\"mode\":\"dictate\"") && strstr(r, "\"interval_s\":2.000"), "A: open with the defaults");
    reply_id(r, id, cap);
    free(r);
    char p[128];
    path_of(p, sizeof p, id, NULL);
    free(call(k_asr, "DELETE", p, NULL, 0));

    r = post_json(k_asr, PN_AUDIO_SESSION_PATH, "{\"sample_rate\":48000,\"format\":\"f32le\",\"mode\":\"wake\","
                                               "\"window_s\":2.5,\"interval_s\":1,\"language\":\"fr\",\"prompt\":\"Argus\"}");
    CHECK(strstr(r, " 201 ") && strstr(r, "\"format\":\"f32le\"") && strstr(r, "\"mode\":\"wake\""), "A: open wake");
    CHECK(g_seen_rate == 48000 && g_seen_so.mode == PN_ASR_STREAM_WAKE && g_seen_so.window_s == 2.5 &&
              g_seen_so.interval_s == 1.0 && strcmp(g_seen_language, "French") == 0 &&
              strcmp(g_seen_context, "Argus") == 0, "A: the backend gets rate, mode, window, interval, language, prompt");
    reply_id(r, id, cap);
    free(r);
    r = post_json(k_asr, PN_AUDIO_SESSION_PATH, NULL);
    CHECK(strstr(r, " 429 ") && strstr(r, "session_limit"), "A: a second session on the model is 429");
    free(r);
    r = post_json(k_asr2, PN_AUDIO_SESSION_PATH, NULL);
    char id2[64];
    reply_id(r, id2, sizeof id2);
    CHECK(strstr(r, " 201 "), "A: another model opens its own");
    free(r);
    path_of(p, sizeof p, id2, NULL);
    free(call(k_asr2, "DELETE", p, NULL, 0));

    const char *bads[] = { "{\"format\":\"mp3\"}", "{\"mode\":\"sing\"}", "{\"language\":\"xx-nope\"}", "[1]" };
    int all400 = 1;
    for (int i = 0; i < 4; i++) {
        r = post_json(k_asr2, PN_AUDIO_SESSION_PATH, bads[i]);
        all400 &= strstr(r, " 400 ") != NULL;
        free(r);
    }
    CHECK(all400, "A: bad format, mode, language or body are 400");
    r = post_json(k_chat, PN_AUDIO_SESSION_PATH, NULL);
    CHECK(strstr(r, " 400 ") && strstr(r, "model_not_supported"), "A: a model that does not transcribe is 400");
    free(r);
    g_open_fail = 1;
    r = post_json(k_asr2, PN_AUDIO_SESSION_PATH, "{\"sample_rate\":100}");
    CHECK(strstr(r, " 400 ") && strstr(r, "8000-192000"), "A: the backend's refusal is 400 with its reason");
    free(r);
    g_open_fail = 0;
}

static void test_audio(const char *wake_id)
{
    char p[128];
    path_of(p, sizeof p, wake_id, "audio");   /* the wake session is f32le */
    float f[3] = { 0.25f, -1.5f, 3.0e-8f };
    char *r = call(k_asr, "POST", p, f, sizeof f);
    CHECK(strstr(r, " 200 ") && g_seen_n == 3 && memcmp(g_seen_pcm, f, sizeof f) == 0, "B: f32le bit for bit");
    CHECK(strstr(r, "\"text\":\"hi \\\"there\\\"\"") && strstr(r, "\"stable_bytes\":3") &&
              strstr(r, "\"updated\":true") && strstr(r, "\"decode_ms\":12.5") && strstr(r, "\"silence_s\":0.3") &&
              strstr(r, "\"mode\":\"wake\""), "B: the reply carries the stream's info, text escaped");
    free(r);
    r = call(k_asr, "POST", p, f, 5);
    CHECK(strstr(r, " 400 "), "B: half a sample is 400");
    free(r);

    char *o = post_json(k_asr2, PN_AUDIO_SESSION_PATH, NULL), id[64];
    reply_id(o, id, sizeof id);
    free(o);
    path_of(p, sizeof p, id, "audio");
    unsigned char pcm[6] = { 0x00, 0x40, 0x00, 0x80, 0xff, 0x7f };   /* 16384, -32768, 32767 */
    r = call(k_asr2, "POST", p, pcm, sizeof pcm);
    CHECK(strstr(r, " 200 ") && g_seen_n == 3 && g_seen_pcm[0] == 0.5f && g_seen_pcm[1] == -1.0f &&
              g_seen_pcm[2] == 32767.0f / 32768.0f, "B: pcm16le reaches the backend as x / 32768");
    free(r);
    r = call(k_asr2, "POST", p, pcm, 3);
    CHECK(strstr(r, " 400 "), "B: pcm16le with an odd byte is 400");
    free(r);
    g_push_rc = PN_AUDIO_ETOOLONG;
    r = call(k_asr2, "POST", p, pcm, sizeof pcm);
    CHECK(strstr(r, " 413 ") && strstr(r, "audio_too_long"), "B: past the longest pass 413");
    free(r);
    g_push_rc = PN_AUDIO_ESERVER;
    r = call(k_asr2, "POST", p, pcm, sizeof pcm);
    CHECK(strstr(r, " 500 "), "B: a failed decode 500");
    free(r);
    g_push_rc = 0;
    r = call(k_asr2, "POST", p, pcm, sizeof pcm);
    CHECK(strstr(r, " 200 "), "B: the session is kept after 413 / 500");
    free(r);
    path_of(p, sizeof p, id, NULL);
    free(call(k_asr2, "DELETE", p, NULL, 0));
}

static void test_dictate_finish(const char *wake_id)
{
    char p[128];
    path_of(p, sizeof p, wake_id, "dictate");
    char *r = post_json(k_asr, p, "{}");
    CHECK(strstr(r, " 400 ") && strstr(r, "start_s"), "C: start_s is required");
    free(r);
    r = post_json(k_asr, p, "{\"start_s\":99}");
    CHECK(strstr(r, " 400 "), "C: the backend's refusal is 400");
    free(r);
    r = post_json(k_asr, p, "{\"start_s\":0}");
    CHECK(strstr(r, " 200 ") && strstr(r, "\"mode\":\"dictate\""), "C: dictate -> mode dictate");
    free(r);
    int closed = g_closed;
    path_of(p, sizeof p, wake_id, "finish");
    r = post_json(k_asr, p, NULL);
    CHECK(strstr(r, " 200 ") && strstr(r, "\"text\":\"Hello there.\"") && strstr(r, "\"language\":\"english\"") &&
              strstr(r, "\"seconds\":2.500") && strstr(r, "\"output_tokens\":4"), "D: finish: text, language, usage");
    CHECK(g_closed == closed + 1, "D: finish closes the stream");
    free(r);
    path_of(p, sizeof p, wake_id, "audio");
    r = call(k_asr, "POST", p, "ab", 2);
    CHECK(strstr(r, " 404 ") && strstr(r, "session_not_found"), "D: after finish the id is 404");
    free(r);

    char *o = post_json(k_asr, PN_AUDIO_SESSION_PATH, NULL), id[64];
    reply_id(o, id, sizeof id);
    free(o);
    closed = g_closed;
    path_of(p, sizeof p, id, NULL);
    r = call(k_asr, "DELETE", p, NULL, 0);
    CHECK(strstr(r, " 204 ") && g_closed == closed + 1, "D: DELETE is 204 and closes");
    free(r);
}

static void test_drop()
{
    char *o = post_json(k_asr, PN_AUDIO_SESSION_PATH, NULL), id[64], p[128];
    reply_id(o, id, sizeof id);
    free(o);
    int closed = g_closed;
    path_of(p, sizeof p, id, "audio");
    char *r = call(k_asr2, "POST", p, "ab", 2);   /* through another model's entry */
    CHECK(strstr(r, " 404 ") && g_closed == closed + 1, "E: a session on another model's entry is 404 and dropped");
    free(r);
    o = post_json(k_asr, PN_AUDIO_SESSION_PATH, NULL);
    reply_id(o, id, sizeof id);
    free(o);
    setenv("PN_AUDIO_SESSION_IDLE_S", "0.05", 1);
    struct timespec ts = { 0, 120 * 1000 * 1000 };
    nanosleep(&ts, NULL);
    closed = g_closed;
    path_of(p, sizeof p, id, "audio");
    r = call(k_asr, "POST", p, "ab", 2);
    CHECK(strstr(r, " 404 ") && g_closed == closed + 1, "E: an idle session is dropped");
    free(r);
    unsetenv("PN_AUDIO_SESSION_IDLE_S");
}

/* ---- background sessions: a request on its own thread, the answer read here ---- */

typedef struct {
    hs_request req;
    char *copy;
    int fd;
    pthread_t th;
} async_call;

static void *async_main(void *arg)
{
    async_call *c = arg;
    oai_audio_target t = { "a", k_asr, (pn_state *)0x10, &g_lock_a, g_pool, g_n_pool };
    oai_audio_session_request(c->fd, &t, &c->req);
    close(c->fd);
    return NULL;
}

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return 1e3 * (double)ts.tv_sec + 1e-6 * (double)ts.tv_nsec;
}

/* POST `len` bytes to path on k_asr from a new thread; the answer as soon as the connection says it is done (its
 * thread may still decode: join with async_join). *ms = the time to the answer. */
static char *async_post(const char *path, const void *body, size_t len, async_call *c, double *ms)
{
    memset(c, 0, sizeof *c);
    c->copy = malloc(len + 1);
    memcpy(c->copy, body, len);
    c->req.method = "POST";
    c->req.path = (char *)path;
    c->req.body = c->copy;
    c->req.body_len = len;
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0)
        return strdup("");
    c->fd = sv[1];
    g_lock_of_call = &g_lock_a;
    double t0 = now_ms();
    pthread_create(&c->th, NULL, async_main, c);
    char *out = drain(sv[0]);
    *ms = now_ms() - t0;
    close(sv[0]);
    return out;
}

static void async_join(async_call *c)
{
    pthread_join(c->th, NULL);
    free(c->copy);
}

static void test_background(void)
{
    char *r = post_json(k_asr, PN_AUDIO_SESSION_PATH, "{\"background\":true}"), id[64], p[128];
    CHECK(strstr(r, " 201 ") && strstr(r, "\"background\":true"), "G: open {background: true}");
    reply_id(r, id, sizeof id);
    free(r);
    path_of(p, sizeof p, id, "audio");
    static int16_t pcm[1600];   /* 0.1 s at 16 kHz */
    g_update_us = 300 * 1000;
    async_call c1, c2, c3;
    double ms1, ms2, ms3;
    char *r1 = async_post(p, pcm, sizeof pcm, &c1, &ms1);   /* starts a 300 ms decode after its answer */
    char *r2 = async_post(p, pcm, sizeof pcm, &c2, &ms2);
    printf("  background push answers: %.1f ms, %.1f ms (a decode takes 300 ms)\n", ms1, ms2);
    CHECK(strstr(r1, " 200 ") && strstr(r2, " 200 ") && ms1 < 150 && ms2 < 150,
          "G: pushes answer at once while a decode runs");
    CHECK(strstr(r1, "\"updated\":false") && strstr(r1, "\"audio_s\":0.100") && strstr(r2, "\"audio_s\":0.200"),
          "G: the answer has the audio so far, no new text yet");
    async_join(&c2);   /* queued only: its thread ends at once */
    async_join(&c1);   /* its decode loop took c2's audio too */
    char *r3 = async_post(p, pcm, sizeof pcm, &c3, &ms3);
    CHECK(strstr(r3, "\"updated\":true") && strstr(r3, "\"decoded_s\":0.200") && strstr(r3, "\"audio_s\":0.300"),
          "G: the next answer has the decode's text (updated) and how far it reaches (decoded_s)");
    async_call c4;
    double ms4;
    char *r4 = async_post(p, pcm, sizeof pcm, &c4, &ms4);   /* queued behind c3's decode */
    async_join(&c4);
    path_of(p, sizeof p, id, "finish");
    double t0 = now_ms();
    char *fr = post_json(k_asr, p, NULL);   /* c3's decode runs: finish waits for it */
    double fin_ms = now_ms() - t0;
    async_join(&c3);
    CHECK(strstr(fr, " 200 ") && g_finish_appended == 4 * 1600,
          "G: finish follows every pushed sample (4 x 0.1 s, the last still queued when it came)");
    free(r4);
    CHECK(fin_ms > 100, "G: finish waited for the decode that ran");
    free(r1);
    free(r2);
    free(r3);
    free(fr);

    /* a failed append is answered on the next push */
    r = post_json(k_asr, PN_AUDIO_SESSION_PATH, "{\"background\":true}");
    reply_id(r, id, sizeof id);
    free(r);
    path_of(p, sizeof p, id, "audio");
    g_update_us = 0;
    g_append_rc = PN_AUDIO_ETOOLONG;
    r1 = async_post(p, pcm, sizeof pcm, &c1, &ms1);
    async_join(&c1);
    r2 = async_post(p, pcm, sizeof pcm, &c2, &ms2);
    async_join(&c2);
    g_append_rc = 0;
    CHECK(strstr(r1, " 200 ") && strstr(r2, " 413 ") && strstr(r2, "audio_too_long"),
          "G: past the longest pass: the next push is 413");
    free(r1);
    free(r2);

    /* DELETE while a decode runs: 204 at once, the stream closed by the decode */
    g_update_us = 300 * 1000;
    r1 = async_post(p, pcm, sizeof pcm, &c1, &ms1);
    int closed = g_closed;
    path_of(p, sizeof p, id, NULL);
    t0 = now_ms();
    r = call(k_asr, "DELETE", p, NULL, 0);
    double del_ms = now_ms() - t0;
    int closed_then = g_closed;
    async_join(&c1);
    CHECK(strstr(r, " 204 ") && del_ms < 150 && closed_then == closed && g_closed == closed + 1,
          "G: DELETE answers at once; the stream closes when its decode ends");
    r2 = post_json(k_asr, PN_AUDIO_SESSION_PATH, NULL);
    CHECK(strstr(r2, " 201 "), "G: the model takes a new session after it");
    reply_id(r2, id, sizeof id);
    path_of(p, sizeof p, id, NULL);
    free(call(k_asr, "DELETE", p, NULL, 0));
    free(r);
    free(r1);
    free(r2);
    g_update_us = 0;

    /* a backend without append / update: a plain session */
    oai_audio_set_backend(&k_fake_sync);
    r = post_json(k_asr, PN_AUDIO_SESSION_PATH, "{\"background\":true}");
    CHECK(strstr(r, " 201 ") && strstr(r, "\"background\":false"), "G: no append/update in the backend: not background");
    reply_id(r, id, sizeof id);
    path_of(p, sizeof p, id, NULL);
    free(call(k_asr, "DELETE", p, NULL, 0));
    free(r);
    oai_audio_set_backend(&k_fake);
}

static void test_route(void)
{
    hs_request q;
    memset(&q, 0, sizeof q);
    struct { const char *m, *p; int want; } cases[] = {
        { "POST", "/v1/audio/transcriptions/sessions", 1 },
        { "POST", "/v1/audio/transcriptions/sessions/asr-1/audio", 1 },
        { "POST", "/v1/audio/transcriptions/sessions/asr-1/finish", 1 },
        { "DELETE", "/v1/audio/transcriptions/sessions/asr-1", 1 },
        { "GET", "/v1/audio/transcriptions/sessions/asr-1", 0 },
        { "POST", "/v1/audio/transcriptions/sessions/asr-1/sing", 0 },
        { "POST", "/v1/audio/transcriptions", 0 },
        { "POST", "/v1/audio/transcriptions/sessionsx", 0 },
    };
    int ok = 1;
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        q.method = (char *)cases[i].m;
        q.path = (char *)cases[i].p;
        ok &= oai_audio_session_route(&q) == cases[i].want;
    }
    CHECK(ok, "F: the route matches only the session paths");
}

static void test_pool(void)
{
    static pn_state *const pool[3] = { (pn_state *)0x10, (pn_state *)0x20, (pn_state *)0x30 };
    oai_audio_sessions_reset();
    g_pool = pool;
    g_n_pool = 3;
    char id[4][64], p[128];
    pn_state *got[4] = { NULL };
    int opened = 0;
    for (int i = 0; i < 3; i++) {
        g_seen_state = NULL;
        char *r = post_json(k_asr, PN_AUDIO_SESSION_PATH, NULL);
        opened += strstr(r, " 201 ") != NULL;
        reply_id(r, id[i], sizeof id[i]);
        got[i] = g_seen_state;
        free(r);
    }
    CHECK(opened == 3, "H: three sessions open on a pool of three");
    int own = 1;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            own &= i == j || got[i] != got[j];
    CHECK(own && (got[0] == pool[0] || got[0] == pool[1] || got[0] == pool[2]), "H: each session on its own pool state");
    char *r = post_json(k_asr, PN_AUDIO_SESSION_PATH, NULL);
    CHECK(strstr(r, " 429 ") && strstr(r, "session_limit"), "H: the fourth open is 429 session_limit");
    free(r);
    path_of(p, sizeof p, id[1], NULL);
    free(call(k_asr, "DELETE", p, NULL, 0));
    g_seen_state = NULL;
    r = post_json(k_asr, PN_AUDIO_SESSION_PATH, NULL);
    reply_id(r, id[1], sizeof id[1]);
    CHECK(strstr(r, " 201 ") && g_seen_state == got[1], "H: a deleted session's state goes to the next open");
    free(r);

    /* A background session dropped while its decode runs keeps its state until the decode ends. */
    path_of(p, sizeof p, id[2], NULL);
    free(call(k_asr, "DELETE", p, NULL, 0));
    r = post_json(k_asr, PN_AUDIO_SESSION_PATH, "{\"background\":true}");
    reply_id(r, id[2], sizeof id[2]);
    pn_state *bg_state = g_seen_state;
    free(r);
    static int16_t pcm[1600];
    g_update_us = 300 * 1000;
    async_call c;
    double ms;
    path_of(p, sizeof p, id[2], "audio");
    free(async_post(p, pcm, sizeof pcm, &c, &ms));   /* its decode runs 300 ms after the answer */
    usleep(50 * 1000);
    path_of(p, sizeof p, id[2], NULL);
    free(call(k_asr, "DELETE", p, NULL, 0));
    r = post_json(k_asr, PN_AUDIO_SESSION_PATH, NULL);
    CHECK(strstr(r, " 429 ") != NULL, "H: a dropped session's state stays held while its decode runs");
    free(r);
    async_join(&c);
    g_seen_state = NULL;
    r = post_json(k_asr, PN_AUDIO_SESSION_PATH, NULL);
    reply_id(r, id[2], sizeof id[2]);
    CHECK(strstr(r, " 201 ") && g_seen_state == bg_state, "H: ... and goes to the next open once it ended");
    free(r);

    /* Turns: A decodes with audio queued behind it while B waits; B's pass comes before A's next. */
    for (int i = 0; i < 3; i++) {
        path_of(p, sizeof p, id[i], NULL);
        free(call(k_asr, "DELETE", p, NULL, 0));
    }
    char ida[64], idb[64], pa[128], pb[128];
    r = post_json(k_asr, PN_AUDIO_SESSION_PATH, "{\"background\":true}");
    reply_id(r, ida, sizeof ida);
    pn_state *sa = g_seen_state;
    free(r);
    r = post_json(k_asr, PN_AUDIO_SESSION_PATH, "{\"background\":true}");
    reply_id(r, idb, sizeof idb);
    pn_state *sb = g_seen_state;
    free(r);
    path_of(pa, sizeof pa, ida, "audio");
    path_of(pb, sizeof pb, idb, "audio");
    g_update_us = 150 * 1000;
    g_order_n = 0;
    async_call ca, cb, ca2, cb2;
    free(async_post(pa, pcm, sizeof pcm, &ca, &ms));    /* A's pass 1 */
    usleep(30 * 1000);
    free(async_post(pb, pcm, sizeof pcm, &cb, &ms));    /* B waits for its turn */
    usleep(30 * 1000);
    free(async_post(pa, pcm, sizeof pcm, &ca2, &ms));   /* queued on A: A's loop goes round again */
    usleep(200 * 1000);                                 /* B's pass runs */
    free(async_post(pb, pcm, sizeof pcm, &cb2, &ms));   /* queued on B, or a new pass of B */
    async_join(&ca2);
    async_join(&cb2);
    async_join(&ca);
    async_join(&cb);
    g_order[g_order_n] = 0;
    char want[8];
    snprintf(want, sizeof want, "%c%c%c%c", 'A' + (int)(sa == pool[1]) + 2 * (int)(sa == pool[2]),
             'A' + (int)(sb == pool[1]) + 2 * (int)(sb == pool[2]), 'A' + (int)(sa == pool[1]) + 2 * (int)(sa == pool[2]),
             'A' + (int)(sb == pool[1]) + 2 * (int)(sb == pool[2]));
    printf("  pass order %s (want %s)\n", g_order, want);
    CHECK(strcmp(g_order, want) == 0, "H: the two sessions' passes take turns in arrival order");
    g_update_us = 0;
    oai_audio_sessions_reset();
    g_pool = NULL;
    g_n_pool = 0;
}

int main(void)
{
    printf("test_openai_audio_stream\n");
    oai_audio_set_backend(&k_fake);
    char wake_id[64];
    test_open(wake_id, sizeof wake_id);
    test_audio(wake_id);
    test_dictate_finish(wake_id);
    test_drop();
    test_background();
    test_route();
    test_pool();
    CHECK(g_unlocked_calls == 0, "F: every backend call ran under the model's lock");
    oai_audio_sessions_reset();
    printf(g_failed ? "test_openai_audio_stream: FAILED\n" : "test_openai_audio_stream: all passed\n");
    return g_failed ? 1 : 0;
}
