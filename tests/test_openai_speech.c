/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_openai_speech.c
 * @brief  POST /v1/audio/speech and GET /v1/audio/voices on a fake speech backend (no model):
 *   A. plain: the encoded file (wav / pcm / mp3 / flac) with its length, duration, synth time and
 *      seed headers; a drawn seed when none is given;
 *   B. the backend gets every field (voice mean, speed, seed, pauses, normalize, lang);
 *   C. sse: per chunk a progress event then a delta, in order, then done with the summary; the
 *      deltas decode to exactly the encoded stream;
 *   D. stream_format audio: chunked transfer whose chunks join to exactly the encoded stream;
 *   E. clean errors: unknown voice (no synthesis), voice file on a preset-voice model, a model
 *      that does not speak, no backend, a failure before the first chunk (plain 500) and after it
 *      (event: error, no done), bad fields, an empty registry (503);
 *   F. one request at a time per model: the backend runs under the model's lock; a model that runs
 *      sessions (more than one at once) runs without it, and with the entry at 1 session under it again;
 *   G. the client leaving stops the work at the next chunk (plain and sse);
 *   H. the capability probe and the voices body;
 *   I. 1,000 requests: peak RSS flat.
 * Red proof (by hand): drop the hs_client_alive check in on_chunk and G fails; skip
 * check_voice and E's unknown voice fails; drop the pthread_mutex_lock and F fails; always take the lock and F's sessions case fails.
 */
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

#include "../src/serve/base64.h"
#include "../src/serve/http_server.h"
#include "../src/serve/json_reader.h"
#include "../src/serve/model_registry.h"
#include "../src/serve/openai_speech.h"

static int g_failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_failed++; \
    } else if (!g_quiet) { \
        printf("  ok: %s\n", (msg)); \
    } \
} while (0)

static int g_quiet;

/* ---- the fake backend ---- */

#define FAKE_CHUNKS 3
#define FAKE_RATE 24000
#define FAKE_CHUNK_FRAMES (FAKE_RATE / 2)   /* 0.5 s a chunk */

static pn_model *const k_speech = (pn_model *)0x1;   /* never dereferenced */
static pn_model *const k_chat = (pn_model *)0x2;
static pn_model *const k_clone = (pn_model *)0x3;
static pn_tts_opts g_seen;
static char g_seen_voice[64], g_seen_lang[8];
static int g_calls, g_chunks_run, g_fail_at, g_close_at, g_close_fd = -1;
static pthread_mutex_t *g_expect_locked;
static int g_lock_was_held;

static int fake_is_speech(const pn_model *m) { return m == k_speech || m == k_clone; }
static int fake_clones(const pn_model *m) { return m == k_clone; }

static int fake_voices(const pn_model *m, char ***ids, size_t *n)
{
    static const char *const presets[] = { "af_heart", "am_adam", "bf_emma" };

    (void)m;
    *n = 3;
    *ids = calloc(3, sizeof(char *));
    for (int i = 0; i < 3; i++)
        (*ids)[i] = strdup(presets[i]);
    return 0;
}

/* Chunk k's audio: a ramp that differs per chunk (so a reordered stream shows). */
static void fill_chunk(float *out, int k)
{
    for (int i = 0; i < FAKE_CHUNK_FRAMES; i++)
        out[i] = 0.25f * (float)(k + 1) * (float)((i % 200) - 100) / 100.0f;
}

static int fake_synthesize(pn_model *m, const char *text, const pn_tts_opts *o, pn_tts_chunk_fn on_chunk,
                           void *user, pn_tts_result *out, char *err, size_t err_cap)
{
    (void)m;
    (void)text;
    g_seen = *o;
    snprintf(g_seen_voice, sizeof(g_seen_voice), "%s", o->voice ? o->voice : "");
    snprintf(g_seen_lang, sizeof(g_seen_lang), "%s", o->lang ? o->lang : "");
    g_calls++;
    if (g_expect_locked) {
        g_lock_was_held = pthread_mutex_trylock(g_expect_locked) != 0;
        if (!g_lock_was_held)
            pthread_mutex_unlock(g_expect_locked);   /* it was free: give back what the probe took */
    }
    memset(out, 0, sizeof(*out));
    out->rate = FAKE_RATE;
    out->pcm = calloc((size_t)FAKE_CHUNKS * FAKE_CHUNK_FRAMES, sizeof(float));
    out->oov_words = 2;
    out->synth_s = 0.25;
    for (int k = 0; k < FAKE_CHUNKS; k++) {
        g_chunks_run = k + 1;
        if (g_fail_at == k + 1) {
            snprintf(err, err_cap, "the vocoder fell over");
            return -1;
        }
        if (g_close_at == k + 1 && g_close_fd >= 0) {
            shutdown(g_close_fd, SHUT_RDWR);   /* the client leaves */
            close(g_close_fd);
            g_close_fd = -1;
        }
        fill_chunk(out->pcm + out->n, k);
        pn_tts_progress pr = { k, FAKE_CHUNKS, "synth" };
        out->n += FAKE_CHUNK_FRAMES;
        out->chunks = k + 1;
        if (on_chunk && on_chunk(out->pcm + out->n - FAKE_CHUNK_FRAMES, FAKE_CHUNK_FRAMES, FAKE_RATE, &pr, user))
            return 1;
    }
    return 0;
}

static void fake_free(pn_tts_result *r)
{
    free(r->pcm);
    r->pcm = NULL;
}

static const pn_speech_backend k_fake = { fake_is_speech, fake_clones, fake_voices, fake_synthesize, fake_free,
                                          NULL, NULL };

/* A model that runs up to 4 requests at once (Kokoro's turns): the cap it is asked for, at most 4. */
static int g_sessions_asked;
static int fake_sessions(pn_model *m, int want)
{
    (void)m;
    g_sessions_asked = want;
    return want < 4 ? want : 4;
}
static const pn_speech_backend k_fake_sessions = { fake_is_speech, fake_clones, fake_voices, fake_synthesize,
                                                   fake_free, NULL, fake_sessions };

/* ---- request plumbing ---- */

typedef struct {
    char  *data;
    size_t len;
} reply;

static reply drain(int fd)
{
    reply r = { malloc(1 << 22), 0 };

    for (ssize_t got; (got = read(fd, r.data + r.len, (1 << 22) - r.len - 1)) > 0;)
        r.len += (size_t)got;
    r.data[r.len] = '\0';
    return r;
}

typedef struct {
    pn_model       *model;
    pthread_mutex_t lock;
    int             sessions;
} fake_target;

static const char *g_finish;
static pn_sp_summary g_sum;

/* One request through pn_sp_request_parse + oai_speech_answer. The socket buffers hold the whole
 * reply, so no reader thread is needed. With close_at > 0 the client leaves at that chunk. */
static reply speak(fake_target *t, const char *body, int close_at)
{
    int sv[2], big = 1 << 21;
    pn_sp_request sreq;
    pn_sp_refusal why;
    reply out = { strdup(""), 0 };

    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0)
        return out;
    setsockopt(sv[0], SOL_SOCKET, SO_RCVBUF, &big, sizeof(big));
    setsockopt(sv[1], SOL_SOCKET, SO_SNDBUF, &big, sizeof(big));
    g_close_at = close_at;
    g_close_fd = close_at ? sv[0] : -1;
    g_finish = NULL;
    if (pn_sp_request_parse(body, &sreq, &why) == 0) {
        oai_speech_target target = { "m", t->model, &t->lock, t->sessions };
        g_finish = oai_speech_answer(sv[1], &target, &sreq, &g_sum);
        pn_sp_request_free(&sreq);
    } else {
        hs_send_openai_error(sv[1], why.status, "invalid_request_error", why.code, why.param, why.message);
    }
    hs_set_thread_response_headers(NULL);
    close(sv[1]);
    if (!close_at || g_close_fd >= 0) {
        free(out.data);
        out = drain(sv[0]);
        close(sv[0]);
    }
    g_close_at = 0;
    g_close_fd = -1;
    return out;
}

static const char *body_of(const reply *r)
{
    const char *p = strstr(r->data, "\r\n\r\n");
    return p ? p + 4 : r->data + r->len;
}

/* The pcm encoding of the fake's three chunks: s16le. */
static void expected_pcm(pn_bytes *b)
{
    float *all = malloc(sizeof(float) * FAKE_CHUNKS * FAKE_CHUNK_FRAMES);

    for (int k = 0; k < FAKE_CHUNKS; k++)
        fill_chunk(all + (size_t)k * FAKE_CHUNK_FRAMES, k);
    pn_audio_encode(all, (size_t)FAKE_CHUNKS * FAKE_CHUNK_FRAMES, 1, FAKE_RATE, PN_AUDIO_PCM, NULL, b);
    free(all);
}

static void test_plain(fake_target *t)
{
    reply r = speak(t, "{\"input\":\"Hello there.\",\"response_format\":\"wav\",\"seed\":42}", 0);
    const char *b = body_of(&r);

    CHECK(strstr(r.data, "HTTP/1.1 200") && strstr(r.data, "Content-Type: audio/wav") &&
          strstr(r.data, "Content-Length: 72044\r\n") && strncmp(b, "RIFF", 4) == 0, "A: wav file, 1.5 s");
    CHECK(strstr(r.data, "X-Audio-Duration: 1.500\r\n") && strstr(r.data, "X-Synth-Seconds: 0.250\r\n") &&
          strstr(r.data, "X-Seed: 42\r\n"), "A: duration, synth time and seed headers");
    CHECK(strstr(r.data, "X-Sample-Rate: 24000\r\n") && strstr(r.data, "X-Audio-Channels: 1\r\n"),
          "A: sample rate and channel headers");
    CHECK(g_finish && strcmp(g_finish, "stop") == 0 && g_sum.chunks == 3 && g_sum.input_chars == 12, "A: summary");
    free(r.data);

    pn_bytes want = { 0 };
    expected_pcm(&want);
    r = speak(t, "{\"input\":\"x\",\"response_format\":\"pcm\"}", 0);
    b = body_of(&r);
    CHECK(strstr(r.data, "Content-Length: 72000\r\n") && (size_t)(r.data + r.len - b) == want.len &&
          memcmp(b, want.data, want.len) == 0, "A: pcm is the s16 samples");
    CHECK(g_seen.seed != 0 && g_seen.seed < (1ull << 53), "A: a drawn seed when none is given");
    free(r.data);
    pn_bytes_free(&want);

    r = speak(t, "{\"input\":\"x\"}", 0);
    b = body_of(&r);
    CHECK(strstr(r.data, "Content-Type: audio/mpeg") && (unsigned char)b[0] == 0xFF &&
          ((unsigned char)b[1] & 0xE0) == 0xE0, "A: mp3 by default (frame sync)");
    free(r.data);
    r = speak(t, "{\"input\":\"x\",\"response_format\":\"flac\"}", 0);
    CHECK(strstr(r.data, "Content-Type: audio/flac") && strncmp(body_of(&r), "fLaC", 4) == 0, "A: flac");
    free(r.data);
}

static void test_fields(fake_target *t)
{
    reply r = speak(t, "{\"model\":\"m\",\"input\":\"x\",\"voice\":\"af_heart,bf_emma\",\"speed\":1.25,\"seed\":7,"
                       "\"pause_sentence_ms\":200,\"pause_paragraph_ms\":-1,\"normalize\":false,\"lang\":\"en-gb\","
                       "\"low_latency\":true}",
                    0);

    CHECK(strcmp(g_seen_voice, "af_heart,bf_emma") == 0 && g_seen.speed == 1.25f && g_seen.seed == 7 &&
          g_seen.pause_sentence_ms == 200 && g_seen.pause_paragraph_ms == -1 &&
          g_seen.normalize_text == PN_TTS_NORM_OFF && strcmp(g_seen_lang, "en-gb") == 0 && g_seen.low_latency == 1,
          "B: the backend got every field");
    free(r.data);
    r = speak(t, "{\"input\":\"x\"}", 0);
    CHECK(g_seen.voice == NULL && g_seen.speed == 0.0f && g_seen.normalize_text == PN_TTS_NORM_DEFAULT &&
          g_seen.lang == NULL && g_seen.low_latency == 0, "B: absent fields stay the model's defaults");
    free(r.data);
    r = speak(t, "{\"input\":\"x\",\"low_latency\":1}", 0);
    CHECK(strstr(r.data, " 400 ") && strstr(r.data, "'low_latency' must be true or false"),
          "B: low_latency that is not a bool is a 400");
    free(r.data);
}

/* Concatenated decoded "audio" of every delta event, in order. */
static pn_bytes deltas(const char *s)
{
    pn_bytes all = { 0 };

    for (const char *p = s; (p = strstr(p, "event: speech.audio.delta\ndata: ")) != NULL;) {
        jr_value *ev = jr_parse(p += 32);
        size_t n = 0;
        unsigned char *d = ev ? pn_base64_decode(jr_as_string(jr_object_get(ev, "audio")), &n) : NULL;

        if (d)
            pn_bytes_append(&all, d, n);
        free(d);
        jr_free(ev);
    }
    return all;
}

static void test_sse(fake_target *t)
{
    reply r = speak(t, "{\"input\":\"x\",\"stream\":true,\"response_format\":\"pcm\",\"seed\":5}", 0);
    const char *p1 = strstr(r.data, "event: progress\ndata: {\"step\":1,\"of\":3,\"stage\":\"synth\"}");
    const char *p3 = strstr(r.data, "event: progress\ndata: {\"step\":3,\"of\":3");
    const char *d1 = p1 ? strstr(p1, "event: speech.audio.delta") : NULL;
    const char *done = strstr(r.data, "event: done\ndata: ");
    pn_bytes got = deltas(r.data), want = { 0 };
    jr_value *ev = done ? jr_parse(done + 18) : NULL;
    const jr_value *usage = jr_object_get(ev, "usage");

    expected_pcm(&want);
    CHECK(strstr(r.data, "Content-Type: text/event-stream") && p1 && d1 && p3 && d1 < p3 && done && p3 < done,
          "C: progress then delta per chunk, in order, then done");
    CHECK(strstr(r.data, "X-Sample-Rate: 24000\r\n") && strstr(r.data, "X-Sample-Rate: 24000\r\n") < p1,
          "C: the sample rate header comes before the first event");
    CHECK(got.len == want.len && memcmp(got.data, want.data, want.len) == 0, "C: the deltas are the whole stream");
    CHECK(ev && strcmp(jr_as_string(jr_object_get(ev, "type")), "speech.audio.done") == 0 &&
          strcmp(jr_as_string(jr_object_get(ev, "format")), "pcm") == 0 &&
          jr_as_number(jr_object_get(ev, "sample_rate"), 0) == 24000 &&
          jr_as_number(jr_object_get(ev, "duration_s"), 0) == 1.5 &&
          jr_as_number(jr_object_get(ev, "chunks"), 0) == 3 && jr_as_number(jr_object_get(ev, "seed"), 0) == 5 &&
          jr_as_number(jr_object_get(usage, "input_characters"), 0) == 1 &&
          jr_as_number(jr_object_get(usage, "oov_words"), 0) == 2, "C: done carries the summary and usage");
    jr_free(ev);
    pn_bytes_free(&got);
    free(r.data);

    r = speak(t, "{\"input\":\"x\",\"stream_format\":\"sse\",\"response_format\":\"wav\"}", 0);
    got = deltas(r.data);
    CHECK(got.len > 44 && memcmp(got.data, "RIFF", 4) == 0 && got.len == want.len + 44,
          "C: a wav stream starts with its header");
    pn_bytes_free(&got);
    pn_bytes_free(&want);
    free(r.data);
}

static void test_audio_stream(fake_target *t)
{
    reply r = speak(t, "{\"input\":\"x\",\"stream_format\":\"audio\",\"response_format\":\"pcm\"}", 0);
    const char *p = body_of(&r), *end = r.data + r.len;
    pn_bytes got = { 0 }, want = { 0 };
    int pieces = 0, last = 0;

    while (p < end) {
        char *nl;
        size_t n = strtoul(p, &nl, 16);

        if (nl == p || strncmp(nl, "\r\n", 2) != 0)
            break;
        if (n == 0) {
            last = strncmp(nl, "\r\n\r\n", 4) == 0;
            break;
        }
        pn_bytes_append(&got, nl + 2, n);
        p = nl + 2 + n + 2;
        pieces++;
    }
    expected_pcm(&want);
    CHECK(strstr(r.data, "HTTP/1.1 200") && strstr(r.data, "Transfer-Encoding: chunked") &&
          !strstr(r.data, "Content-Length"), "D: chunked transfer");
    CHECK(strstr(r.data, "X-Sample-Rate: 24000\r\n") != NULL, "D: sample rate header on a chunked stream");
    CHECK(pieces >= 3 && last && got.len == want.len && memcmp(got.data, want.data, want.len) == 0,
          "D: the chunks join to the whole stream, then the zero chunk");
    pn_bytes_free(&got);
    pn_bytes_free(&want);
    free(r.data);
}

static void expect_refused(fake_target *t, const char *body, const char *status, const char *what, const char *msg)
{
    reply r = speak(t, body, 0);

    CHECK(strstr(r.data, status) && strstr(r.data, what) && !strstr(r.data, "event-stream"), msg);
    free(r.data);
}

static void test_errors(fake_target *t)
{
    char *big = malloc(100100);
    int n = snprintf(big, 100100, "{\"input\":\"");

    g_calls = 0;
    expect_refused(t, "{\"input\":\"x\",\"voice\":\"af_nobody\"}", "HTTP/1.1 400", "GET /v1/audio/voices",
                   "E: unknown voice -> 400 naming the voices route");
    expect_refused(t, "{\"input\":\"x\",\"voice\":\"af_heart,zz_x\"}", "HTTP/1.1 400", "zz_x",
                   "E: an unknown part of a voice mean -> 400");
    CHECK(g_calls == 0, "E: no synthesis for an unknown voice");
    expect_refused(t, "{\"input\":\"x\",\"voice_data\":\"AAEC\"}", "HTTP/1.1 400", "preset voices only",
                   "E: voice file on a preset-voice model -> 400");
    fake_target clone = { k_clone, PTHREAD_MUTEX_INITIALIZER, 0 }, chat = { k_chat, PTHREAD_MUTEX_INITIALIZER, 0 };
    reply r = speak(&clone, "{\"input\":\"x\",\"voice_data\":\"AAEC\"}", 0);
    CHECK(strstr(r.data, "HTTP/1.1 200") && g_seen.voice_len == 3, "E: a cloning model takes the voice file");
    free(r.data);
    expect_refused(&chat, "{\"input\":\"x\"}", "HTTP/1.1 400", "model_not_supported", "E: a model that does not speak");
    oai_speech_set_backend(NULL);
    expect_refused(t, "{\"input\":\"x\"}", "HTTP/1.1 400", "model_not_supported", "E: no backend");
    oai_speech_set_backend(&k_fake);
    g_fail_at = 1;
    expect_refused(t, "{\"input\":\"x\",\"stream\":true}", "HTTP/1.1 500", "the vocoder fell over",
                   "E: a failure before the first chunk is plain HTTP");
    g_fail_at = 2;
    r = speak(t, "{\"input\":\"x\",\"stream\":true}", 0);
    CHECK(strstr(r.data, "event: error\ndata: {\"error\":{\"message\":\"the vocoder fell over\"") &&
          !strstr(r.data, "event: done"), "E: a failure mid-stream is an error event, no done");
    free(r.data);
    g_fail_at = 0;
    expect_refused(t, "{\"input\":\"x\",\"response_format\":\"opus\"}", "HTTP/1.1 400", "unsupported_format",
                   "E: opus -> 400");
    expect_refused(t, "{\"input\":\"\"}", "HTTP/1.1 400", "must not be empty", "E: empty input");
    expect_refused(t, "{\"voice\":\"af_heart\"}", "HTTP/1.1 400", "missing_required_parameter", "E: no input");
    expect_refused(t, "{\"input\":\"x\",\"speed\":3}", "HTTP/1.1 400", "\"param\":\"speed\"", "E: speed range");
    expect_refused(t, "{\"input\":\"x\",\"exaggeration\":\"x\"}", "HTTP/1.1 400", "\"param\":\"exaggeration\"",
                   "E: a number field given a string");
    expect_refused(t, "{\"input\":\"x\",\"stream\":true,\"stream_format\":\"audio\"}", "HTTP/1.1 400",
                   "\"param\":\"stream\"", "E: stream true with an audio stream");
    expect_refused(t, "{\"input\":\"x\",\"lang\":\"fr\"}", "HTTP/1.1 400", "\"param\":\"lang\"", "E: lang");
    memset(big + n, 'a', 100001);
    snprintf(big + n + 100001, 100100 - n - 100001, "\"}");
    expect_refused(t, big, "HTTP/1.1 413", "input_too_long", "E: input over 100000 characters -> 413");
    free(big);
}

static reply handle(mr_registry *reg, const char *method, const char *path, const char *body)
{
    hs_request req;
    int sv[2];
    reply r;

    memset(&req, 0, sizeof(req));
    req.method = (char *)method;
    req.path = (char *)path;
    req.body = (char *)body;
    req.body_len = body ? strlen(body) : 0;
    socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    if (strcmp(method, "GET") == 0)
        oai_handle_voices(sv[1], reg, &req);
    else
        oai_handle_speech(sv[1], reg, &req);
    close(sv[1]);
    r = drain(sv[0]);
    close(sv[0]);
    return r;
}

static void test_handler(void)
{
    mr_registry reg;
    reply r;

    if (mr_init(&reg) != 0) {
        CHECK(0, "E: mr_init");
        return;
    }
    r = handle(&reg, "POST", "/v1/audio/speech", "{\"input\":\"x\",\"speed\":0.1}");
    CHECK(strstr(r.data, "HTTP/1.1 400") && strstr(r.data, "\"param\":\"speed\""), "E: a bad field before routing");
    free(r.data);
    r = handle(&reg, "POST", "/v1/audio/speech", "{\"input\":\"x\"}");
    CHECK(strstr(r.data, "HTTP/1.1 503") && strstr(r.data, "no_models_loaded"), "E: empty registry -> 503");
    free(r.data);
    r = handle(&reg, "GET", "/v1/audio/voices?model=kokoro", NULL);
    CHECK(strstr(r.data, "HTTP/1.1 503"), "E: voices on an empty registry -> 503");
    free(r.data);
    mr_free(&reg);
}

static void test_serialized(fake_target *t)
{
    g_expect_locked = &t->lock;
    g_lock_was_held = 0;
    free(speak(t, "{\"input\":\"x\"}", 0).data);
    g_expect_locked = NULL;
    CHECK(g_lock_was_held, "F: the backend ran under the model's lock");

    oai_speech_set_backend(&k_fake_sessions);
    t->sessions = 4;
    g_expect_locked = &t->lock;
    g_lock_was_held = 1;
    free(speak(t, "{\"input\":\"x\"}", 0).data);
    CHECK(!g_lock_was_held && g_sessions_asked == 4 && g_finish && strcmp(g_finish, "stop") == 0,
          "F: a model that runs 4 sessions synthesises without the whole-request lock (its cap set to 4)");
    t->sessions = 1;
    g_lock_was_held = 0;
    free(speak(t, "{\"input\":\"x\"}", 0).data);
    CHECK(g_lock_was_held && g_sessions_asked == 1, "F: the same model with its entry at 1 session runs under the lock");
    g_expect_locked = NULL;
    t->sessions = 0;
    oai_speech_set_backend(&k_fake);
}

static void test_cancel(fake_target *t)
{
    free(speak(t, "{\"input\":\"x\"}", 1).data);
    CHECK(g_finish && strcmp(g_finish, "cancelled") == 0 && g_chunks_run == 1,
          "G: plain: the client leaving stops at that chunk");
    free(speak(t, "{\"input\":\"x\",\"stream\":true}", 2).data);
    CHECK(g_finish && strcmp(g_finish, "cancelled") == 0 && g_chunks_run == 2,
          "G: sse: stops at the next chunk, no third");
}

static void test_capability_and_voices(void)
{
    char *ids[] = { "af_heart", "bm_george", "custom" };
    char *body = pn_sp_voices_body("kokoro", ids, 3);
    jr_value *v = body ? jr_parse(body) : NULL;
    const jr_value *data = jr_object_get(v, "data"), *a = jr_array_get(data, 0), *b = jr_array_get(data, 1);

    CHECK(oai_speech_model_speaks(k_speech) && !oai_speech_model_speaks(k_chat), "H: the backend's speech model only");
    oai_speech_set_backend(NULL);
    CHECK(!oai_speech_model_speaks(k_speech), "H: none without a backend");
    oai_speech_set_backend(&k_fake);
    CHECK(jr_array_len(data) == 3 && strcmp(jr_as_string(jr_object_get(a, "name")), "Heart") == 0 &&
          strcmp(jr_as_string(jr_object_get(a, "language")), "en-us") == 0 &&
          strcmp(jr_as_string(jr_object_get(a, "gender")), "female") == 0 &&
          strcmp(jr_as_string(jr_object_get(b, "language")), "en-gb") == 0 &&
          strcmp(jr_as_string(jr_object_get(b, "gender")), "male") == 0 &&
          strcmp(jr_as_string(jr_object_get(jr_array_get(data, 2), "language")), "unknown") == 0,
          "H: voices body: name, language, gender from the id");
    jr_free(v);
    free(body);
}

static long peak_rss_kb(void)
{
    struct rusage ru;

    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return ru.ru_maxrss / 1024;
#else
    return ru.ru_maxrss;
#endif
}

static void test_many(fake_target *t)
{
    long at100 = 0;

    g_quiet = 1;
    for (int i = 1; i <= 1000; i++) {
        free(speak(t, i % 2 ? "{\"input\":\"x\",\"response_format\":\"wav\"}"
                            : "{\"input\":\"x\",\"stream\":true,\"response_format\":\"mp3\"}", 0).data);
        if (i == 100)
            at100 = peak_rss_kb();
    }
    g_quiet = 0;
    CHECK(peak_rss_kb() - at100 < 2048, "I: 1,000 requests, peak RSS flat (< 2 MiB growth after the first 100)");
    printf("  peak RSS after 100: %ld KiB, after 1000: %ld KiB\n", at100, peak_rss_kb());
}

int main(void)
{
    fake_target t = { k_speech, PTHREAD_MUTEX_INITIALIZER, 0 };

    printf("test_openai_speech\n");
    signal(SIGPIPE, SIG_IGN);   /* a write to a client that left fails instead of killing us */
    oai_speech_set_backend(&k_fake);
    test_plain(&t);
    test_fields(&t);
    test_sse(&t);
    test_audio_stream(&t);
    test_errors(&t);
    test_handler();
    test_serialized(&t);
    test_cancel(&t);
    test_capability_and_voices();
    test_many(&t);
    if (g_failed) {
        printf("test_openai_speech: %d FAILED\n", g_failed);
        return 1;
    }
    printf("test_openai_speech: all passed\n");
    return 0;
}
