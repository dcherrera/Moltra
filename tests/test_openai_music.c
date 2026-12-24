/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_openai_music.c — POST /v1/audio/generations through the real handler, over a
 * socketpair, with a fake music backend (no model)
 *
 *   A. json: 200, the encoded file in b64_json, the seed, duration (frames / rate), the plan
 *      and usage; the backend sees every request field;
 *   B. output binary: the raw file with the format's Content-Type;
 *   C. n = 3: songs in order with seeds s, s + 1, s + 2; no seed: a drawn seed below 2^53,
 *      different on the next request;
 *   D. stream: progress events in order, then "event: done" with the json body; an error
 *      after the first progress is an "event: error"; one before it is plain HTTP;
 *   E. clean errors: lyrics over 2,048 tokens (413 with the count), a format the build cannot
 *      encode (400 unsupported_format), a model the backend does not make music with (400), no
 *      backend (400), a bad field through oai_handle_music (400), an empty registry (503);
 *   F. one request at a time per model: the backend runs under the model's lock;
 *   G. the client leaving stops the song at the next progress report (json and stream);
 *   H. the capability probe follows the backend.
 *
 * Red proof (by hand): drop the pthread_mutex_lock in oai_music_answer and F fails; send seed
 * instead of seed + i and C fails; skip the hs_client_alive check in on_progress and G fails.
 */

#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <sys/socket.h>
#include <unistd.h>

#include "../src/serve/base64.h"
#include "../src/serve/http_server.h"
#include "../src/serve/json_reader.h"
#include "../src/serve/model_registry.h"
#include "../src/serve/openai_music.h"

static int g_failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_failed++; \
    } else { \
        printf("  ok: %s\n", (msg)); \
    } \
} while (0)

/* ---- the fake backend ---- */

#define FAKE_STEPS 8

static pn_model *const k_music_model = (pn_model *)0x1;   /* never dereferenced */
static pn_model *const k_chat_model = (pn_model *)0x2;
static pn_music_gen_opts g_seen;          /* the last request the backend got */
static char g_seen_prompt[64], g_seen_lyrics[64], g_seen_key[16], g_seen_lang[8];
static uint64_t g_seeds[8];
static int g_calls;
static int g_fail_after;                  /* D: fail at this progress step (0 = never; -1 = at once) */
static int g_close_at;                    /* G: the client leaves after this step (0 = never) */
static int g_close_fd = -1;
static int g_steps_run;
static pthread_mutex_t *g_expect_locked;  /* F: the lock that must be held while generating */
static int g_lock_was_held;

static int fake_is_music(const pn_model *m) { return m == k_music_model; }

static int fake_lyric_tokens(pn_model *m, const char *lyrics)
{
    (void)m;
    return (int)strlen(lyrics) / 2;   /* two bytes a token */
}

static void copy(char *dst, size_t cap, const char *s) { snprintf(dst, cap, "%s", s ? s : ""); }

static int fake_generate(pn_model *model, pn_state *state, const pn_music_gen_opts *opts,
                         pn_music_progress_fn on_progress, void *user, pn_music_gen_result *out,
                         char *err, size_t err_cap)
{
    (void)model; (void)state;
    g_seen = *opts;
    copy(g_seen_prompt, sizeof g_seen_prompt, opts->prompt);
    copy(g_seen_lyrics, sizeof g_seen_lyrics, opts->lyrics);
    copy(g_seen_key, sizeof g_seen_key, opts->key);
    copy(g_seen_lang, sizeof g_seen_lang, opts->language);
    if (g_calls < 8)
        g_seeds[g_calls] = opts->seed;
    g_calls++;
    if (g_expect_locked)
        g_lock_was_held = pthread_mutex_trylock(g_expect_locked) != 0;
    if (g_fail_after < 0) {
        snprintf(err, err_cap, "the planner refused");
        return PN_MUSIC_EINVALID;
    }
    if (on_progress("plan", 1, 1, user) != 0)
        return PN_MUSIC_ESTOPPED;
    for (int k = 1; k <= FAKE_STEPS; k++) {
        g_steps_run = k;
        if (g_fail_after == k) {
            snprintf(err, err_cap, "the die fell over");
            return PN_MUSIC_ESERVER;
        }
        if (g_close_at == k && g_close_fd >= 0) {
            shutdown(g_close_fd, SHUT_RDWR);   /* the client leaves */
            close(g_close_fd);
            g_close_fd = -1;
        }
        if (on_progress("diffuse", k, FAKE_STEPS, user) != 0)
            return PN_MUSIC_ESTOPPED;
    }
    out->n_frames = 48000 * 3 / 2;   /* 1.5 s */
    out->channels = 2;
    out->rate = 48000;
    out->pcm = calloc(out->n_frames * 2, sizeof(float));
    out->bpm = 96;
    out->time_sig = 3;
    copy(out->key, sizeof out->key, "D minor");
    copy(out->language, sizeof out->language, "en");
    out->lm_tokens = 7;
    return PN_MUSIC_OK;
}

static void fake_result_free(pn_music_gen_result *r) { free(r->pcm); r->pcm = NULL; }

static int fake_encode(const pn_music_gen_result *r, int format, unsigned char **bytes,
                       size_t *len, char *err, size_t err_cap)
{
    if (format == PN_MU_FMT_MP3) {
        snprintf(err, err_cap, "this build has no MP3 encoder");
        return PN_MUSIC_EFORMAT;
    }
    char buf[64];
    int n = snprintf(buf, sizeof buf, "%s:%zu:%d", format == PN_MU_FMT_WAV ? "RIFF" : "fLaC",
                     r->n_frames, r->channels);
    *bytes = malloc((size_t)n);
    memcpy(*bytes, buf, (size_t)n);
    *len = (size_t)n;
    return PN_MUSIC_OK;
}

static const pn_music_backend k_fake = { fake_is_music, fake_lyric_tokens, fake_generate,
                                         fake_result_free, fake_encode };

/* ---- request plumbing ---- */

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

typedef struct {
    pn_model *model;
    pthread_mutex_t lock;
} fake_target;

static const char *g_finish;

/* One request through pn_mu_request_parse + oai_music_answer; returns the raw reply. With
 * close_at > 0 the client end closes at that step and the reply is "". */
static char *generate(fake_target *t, const char *body, int close_at)
{
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0)
        return strdup("");
    g_close_at = close_at;
    g_close_fd = close_at ? sv[0] : -1;
    pn_mu_request mreq;
    pn_mu_refusal why;
    g_finish = NULL;
    if (pn_mu_request_parse(body, &mreq, &why) == 0) {
        oai_music_target target = { "m", t->model, NULL, &t->lock };
        int lm = 0;
        g_finish = oai_music_answer(sv[1], &target, &mreq, &lm);
        pn_mu_request_free(&mreq);
    } else {
        hs_send_openai_error(sv[1], why.status, "invalid_request_error", why.code, why.param,
                             why.message);
    }
    close(sv[1]);
    char *out = g_close_fd >= 0 || !close_at ? drain(sv[0]) : strdup("");
    if (g_close_fd >= 0)
        close(sv[0]);
    g_close_at = 0;
    g_close_fd = -1;
    return out;
}

/* The JSON object after the HTTP header (or after "event: done\ndata: "). */
static jr_value *json_after(const char *reply, const char *marker)
{
    const char *p = strstr(reply, marker);
    return p ? jr_parse(p + strlen(marker)) : NULL;
}

static char *b64_of(const jr_value *song)
{
    size_t n = 0;
    unsigned char *d = pn_base64_decode(jr_as_string(jr_object_get(song, "b64_json")), &n);
    char *s = calloc(n + 1, 1);
    if (d)
        memcpy(s, d, n);
    free(d);
    return s;
}

static void test_json(fake_target *t)
{
    char *r = generate(t, "{\"prompt\":\"dream pop\",\"lyrics\":\"[Chorus] oh\",\"duration\":45,"
                          "\"bpm\":96,\"key\":\"D minor\",\"time_signature\":3,\"language\":\"en\","
                          "\"seed\":1234,\"plan\":false,\"steps\":6,\"shift\":3}", 0);
    jr_value *root = json_after(r, "\r\n\r\n");
    const jr_value *song = jr_array_get(jr_object_get(root, "data"), 0);
    char *file = song ? b64_of(song) : strdup("");
    const jr_value *plan = jr_object_get(song, "plan");
    CHECK(strstr(r, "HTTP/1.1 200") && strstr(r, "Content-Type: application/json") &&
          strcmp(file, "fLaC:72000:2") == 0, "A: json with the encoded file");
    CHECK(jr_as_number(jr_object_get(song, "seed"), 0) == 1234 &&
          jr_as_number(jr_object_get(song, "duration"), 0) == 1.5 &&
          jr_as_number(jr_object_get(plan, "bpm"), 0) == 96 &&
          strcmp(jr_as_string(jr_object_get(plan, "key")), "D minor") == 0,
          "A: seed, duration and plan");
    const jr_value *usage = jr_object_get(root, "usage");
    CHECK(jr_as_number(jr_object_get(usage, "lm_tokens"), 0) == 7 &&
          jr_as_number(jr_object_get(usage, "audio_seconds"), 0) == 1.5, "A: usage");
    CHECK(strcmp(g_seen_prompt, "dream pop") == 0 && strcmp(g_seen_lyrics, "[Chorus] oh") == 0 &&
          strcmp(g_seen_key, "D minor") == 0 && strcmp(g_seen_lang, "en") == 0 &&
          g_seen.duration_s == 45 && g_seen.bpm == 96 && g_seen.time_sig == 3 &&
          g_seen.seed == 1234 && g_seen.plan == 0 && g_seen.steps == 6 && g_seen.shift == 3,
          "A: the backend got every field");
    CHECK(g_finish && strcmp(g_finish, "stop") == 0, "A: finish stop");
    free(file);
    jr_free(root);
    free(r);
}

static void test_binary(fake_target *t)
{
    char *r = generate(t, "{\"prompt\":\"x\",\"output\":\"binary\",\"response_format\":\"wav\"}", 0);
    CHECK(strstr(r, "HTTP/1.1 200") && strstr(r, "Content-Type: audio/wav") &&
          strstr(r, "Content-Length: 12\r\n") && strstr(r, "\r\n\r\nRIFF:72000:2"),
          "B: binary wav body");
    free(r);
}

static void test_n_and_seeds(fake_target *t)
{
    g_calls = 0;
    char *r = generate(t, "{\"prompt\":\"x\",\"n\":3,\"seed\":9007199254740990}", 0);
    jr_value *root = json_after(r, "\r\n\r\n");
    const jr_value *data = jr_object_get(root, "data");
    CHECK(g_calls == 3 && jr_array_len(data) == 3, "C: three songs");
    /* 2^53 - 2 + i, kept below 2^53 (the last wraps to 0) */
    CHECK(g_seeds[0] == 9007199254740990ull && g_seeds[1] == 9007199254740991ull &&
          g_seeds[2] == 0, "C: seeds s, s + 1, s + 2 (masked to 53 bits)");
    CHECK(jr_as_number(jr_object_get(jr_array_get(data, 1), "seed"), 0) == 9007199254740991.0 &&
          jr_as_number(jr_object_get(jr_object_get(root, "usage"), "lm_tokens"), 0) == 21,
          "C: each song reports its seed; usage sums");
    jr_free(root);
    free(r);
    g_calls = 0;
    free(generate(t, "{\"prompt\":\"x\"}", 0));
    free(generate(t, "{\"prompt\":\"x\"}", 0));
    CHECK(g_calls == 2 && g_seeds[0] != g_seeds[1] && g_seeds[0] < (1ull << 53) &&
          g_seeds[1] < (1ull << 53), "C: drawn seeds differ and stay below 2^53");
}

static void test_stream(fake_target *t)
{
    char *r = generate(t, "{\"prompt\":\"x\",\"stream\":true}", 0);
    const char *p1 = strstr(r, "event: progress\ndata: {\"step\":1,\"of\":1,\"stage\":\"plan\"");
    const char *p8 = strstr(r, "{\"step\":8,\"of\":8,\"stage\":\"diffuse\",\"index\":0}");
    const char *done = strstr(r, "event: done\ndata: {\"created\":");
    CHECK(strstr(r, "text/event-stream") && p1 && p8 && done && p1 < p8 && p8 < done,
          "D: progress in order, then done");
    jr_value *root = json_after(r, "event: done\ndata: ");
    CHECK(root && jr_array_len(jr_object_get(root, "data")) == 1, "D: done carries the json body");
    jr_free(root);
    free(r);
    g_fail_after = 3;
    r = generate(t, "{\"prompt\":\"x\",\"stream\":true}", 0);
    CHECK(strstr(r, "event: error\ndata: {\"error\":{\"message\":\"the die fell over\"") &&
          !strstr(r, "event: done"), "D: a mid-stream failure is an error event");
    free(r);
    g_fail_after = -1;
    r = generate(t, "{\"prompt\":\"x\",\"stream\":true}", 0);
    CHECK(strstr(r, "HTTP/1.1 400") && strstr(r, "the planner refused") &&
          !strstr(r, "event-stream"), "D: an error before any progress is plain HTTP");
    free(r);
    g_fail_after = 0;
}

static void test_errors(fake_target *t)
{
    char body[8192];
    int n = snprintf(body, sizeof body, "{\"prompt\":\"x\",\"lyrics\":\"");
    memset(body + n, 'a', 4100);   /* 2,050 tokens to the fake */
    snprintf(body + n + 4100, sizeof body - n - 4100, "\"}");
    g_calls = 0;
    char *r = generate(t, body, 0);
    CHECK(strstr(r, "HTTP/1.1 413") && strstr(r, "2050 tokens") && strstr(r, "lyrics_too_long") &&
          g_calls == 0, "E: lyrics over 2048 tokens -> 413 with the count, no generation");
    free(r);
    r = generate(t, "{\"prompt\":\"x\",\"response_format\":\"mp3\"}", 0);
    CHECK(strstr(r, "HTTP/1.1 400") && strstr(r, "unsupported_format") &&
          strstr(r, "no MP3 encoder"), "E: unencodable format -> 400");
    free(r);
    fake_target chat = { k_chat_model, PTHREAD_MUTEX_INITIALIZER };
    r = generate(&chat, "{\"prompt\":\"x\"}", 0);
    CHECK(strstr(r, "HTTP/1.1 400") && strstr(r, "model_not_supported"), "E: not a music model");
    free(r);
    oai_music_set_backend(NULL);
    r = generate(t, "{\"prompt\":\"x\"}", 0);
    CHECK(strstr(r, "HTTP/1.1 400") && strstr(r, "model_not_supported"), "E: no backend");
    free(r);
    oai_music_set_backend(&k_fake);
}

static char *handle(mr_registry *reg, const char *body)
{
    hs_request req;
    memset(&req, 0, sizeof req);
    req.method = "POST";
    req.path = "/v1/audio/generations";
    req.body = (char *)body;
    req.body_len = strlen(body);
    int sv[2];
    socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    oai_handle_music(sv[1], reg, &req);
    close(sv[1]);
    char *r = drain(sv[0]);
    close(sv[0]);
    return r;
}

static void test_handler(void)
{
    mr_registry reg;
    if (mr_init(&reg) != 0) {
        CHECK(0, "E: mr_init");
        return;
    }
    char *r = handle(&reg, "{\"prompt\":\"x\",\"duration\":5}");
    CHECK(strstr(r, "HTTP/1.1 400") && strstr(r, "\"param\":\"duration\""),
          "E: a bad field is refused before routing");
    free(r);
    r = handle(&reg, "{\"prompt\":\"x\"}");
    CHECK(strstr(r, "HTTP/1.1 503") && strstr(r, "no_models_loaded"), "E: empty registry -> 503");
    free(r);
    mr_free(&reg);
}

static void test_serialized(fake_target *t)
{
    g_expect_locked = &t->lock;
    g_lock_was_held = 0;
    free(generate(t, "{\"prompt\":\"x\"}", 0));
    g_expect_locked = NULL;
    CHECK(g_lock_was_held, "F: the backend ran under the model's lock");
}

static void test_cancel(fake_target *t)
{
    free(generate(t, "{\"prompt\":\"x\"}", 3));
    CHECK(g_finish && strcmp(g_finish, "cancelled") == 0 && g_steps_run == 3,
          "G: json: the client leaving stops at the next progress");
    free(generate(t, "{\"prompt\":\"x\",\"stream\":true,\"n\":2}", 5));
    CHECK(g_finish && strcmp(g_finish, "cancelled") == 0 && g_steps_run == 5,
          "G: stream: stops at the next progress, no second song");
}

static void test_capability(void)
{
    CHECK(oai_music_model_makes_music(k_music_model) && !oai_music_model_makes_music(k_chat_model),
          "H: the backend's music model only");
    oai_music_set_backend(NULL);
    CHECK(!oai_music_model_makes_music(k_music_model), "H: none without a backend");
    oai_music_set_backend(&k_fake);
}

int main(void)
{
    printf("test_openai_music\n");
    signal(SIGPIPE, SIG_IGN);   /* a write to a client that left fails instead of killing us */
    oai_music_set_backend(&k_fake);
    fake_target t = { k_music_model, PTHREAD_MUTEX_INITIALIZER };
    test_json(&t);
    test_binary(&t);
    test_n_and_seeds(&t);
    test_stream(&t);
    test_errors(&t);
    test_handler();
    test_serialized(&t);
    test_cancel(&t);
    test_capability();
    if (g_failed) {
        printf("test_openai_music: %d FAILED\n", g_failed);
        return 1;
    }
    printf("test_openai_music: all passed\n");
    return 0;
}
