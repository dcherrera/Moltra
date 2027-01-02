/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_openai_audio.c — POST /v1/audio/transcriptions through the real handler, over a
 * socketpair, with a fake transcription backend (no model)
 *
 *   A. json / text / verbose_json replies carry the backend's text, language and usage;
 *      the backend sees the forced language name and the prompt as context;
 *   B. stream=true: one SSE delta per piece, then transcript.text.done; an error before the
 *      first piece is a plain HTTP error;
 *   C. clean errors: no Content-Type boundary, truncated body, missing file, srt, a body over
 *      PN_AUDIO_MAX_BYTES (413), audio the backend cannot read (400), a model the backend
 *      does not transcribe with (400), no backend installed (400);
 *   D. routing: an empty registry answers 503 no_models_loaded;
 *   E. one request at a time per model: the backend runs under the model's lock;
 *   F. "Expect: 100-continue" gets the interim 100 before the body is read (hs_read_request).
 *
 * Red proof (by hand): drop the pthread_mutex_lock in oai_audio_answer and E fails; send the
 * done event before the deltas and B fails; skip the 100 Continue write and F fails.
 */

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include "../src/serve/http_server.h"
#include "../src/serve/model_registry.h"
#include "../src/serve/openai_audio.h"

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

static pn_model *const k_asr_model = (pn_model *)0x1;     /* never dereferenced */
static pn_model *const k_chat_model = (pn_model *)0x2;
static char g_seen_language[32], g_seen_context[64];
static pthread_mutex_t *g_expect_locked;   /* E: the lock that must be held while transcribing */
static int g_lock_was_held;

static int fake_is_transcriber(const pn_model *m) { return m == k_asr_model; }

static int fake_transcribe(pn_model *model, pn_state *state, const void *audio, size_t n,
                           const pn_audio_asr_opts *opts, pn_audio_delta_fn on_delta, void *user,
                           pn_audio_asr_result *out, char *err, size_t err_cap)
{
    (void)model; (void)state;
    snprintf(g_seen_language, sizeof g_seen_language, "%s", opts->language ? opts->language : "");
    snprintf(g_seen_context, sizeof g_seen_context, "%s", opts->context ? opts->context : "");
    if (g_expect_locked)
        g_lock_was_held = pthread_mutex_trylock(g_expect_locked) != 0;
    if (n < 4 || memcmp(audio, "RIFF", 4) != 0) {
        snprintf(err, err_cap, "send WAV audio");
        return PN_AUDIO_EBADAUDIO;
    }
    static const char *pieces[] = { "Hello", " wor", "ld." };
    for (int i = 0; i < 3; i++)
        if (on_delta(pieces[i], user) != 0)
            return PN_AUDIO_ESTOPPED;
    out->text = strdup("Hello world.");
    snprintf(out->language, sizeof out->language, "%s", opts->language ? opts->language : "English");
    out->n_tokens = 3;
    out->audio_s = 1.25;
    return PN_AUDIO_OK;
}

static void fake_result_free(pn_audio_asr_result *r) { free(r->text); r->text = NULL; }

static const pn_audio_backend k_fake = { .is_transcriber = fake_is_transcriber, .transcribe = fake_transcribe,
                                         .result_free = fake_result_free };

/* ---- request plumbing ---- */

static char *build_body(const char *boundary, const char *file, const char **fields, size_t *len)
{
    size_t cap = 8192 + (file ? strlen(file) : 0);
    char *b = malloc(cap);
    int n = 0;
    if (file)
        n += snprintf(b + n, cap - n, "--%s\r\nContent-Disposition: form-data; name=\"file\"; "
                      "filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n%s\r\n", boundary, file);
    for (int i = 0; fields && fields[i]; i += 2)
        n += snprintf(b + n, cap - n, "--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n"
                      "%s\r\n", boundary, fields[i], fields[i + 1]);
    n += snprintf(b + n, cap - n, "--%s--\r\n", boundary);
    *len = (size_t)n;
    return b;
}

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

/* Send one request to oai_audio_parse + oai_audio_answer; returns the raw reply. */
static char *transcribe(fake_target *t, const char *ctype, char *body, size_t len)
{
    hs_request req;
    memset(&req, 0, sizeof req);
    req.method = "POST";
    req.path = "/v1/audio/transcriptions";
    req.content_type = (char *)ctype;
    req.body = body;
    req.body_len = len;
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0)
        return strdup("");
    pn_tx_request *tx = malloc(sizeof *tx);
    if (oai_audio_parse(sv[1], &req, tx) == 0) {
        oai_audio_target target = { "m", t->model, NULL, &t->lock, NULL, 0 };
        int tokens = 0;
        oai_audio_answer(sv[1], &target, tx, &tokens);
    }
    free(tx);
    close(sv[1]);
    char *out = drain(sv[0]);
    close(sv[0]);
    return out;
}

static char *simple(fake_target *t, const char *file, const char **fields)
{
    size_t len;
    char *body = build_body("bnd", file, fields, &len);
    char *out = transcribe(t, "multipart/form-data; boundary=bnd", body, len);
    free(body);
    return out;
}

static void test_formats(fake_target *t)
{
    const char *f[] = { "language", "fr", "prompt", "Moltra", NULL };
    char *r = simple(t, "RIFFxxxx", f);
    CHECK(strstr(r, "HTTP/1.1 200") && strstr(r, "Content-Type: application/json") &&
          strstr(r, "\"text\":\"Hello world.\"") && strstr(r, "\"output_tokens\":3"), "A: json");
    CHECK(strcmp(g_seen_language, "French") == 0 && strcmp(g_seen_context, "Moltra") == 0,
          "A: backend got language name and context");
    free(r);
    const char *ft[] = { "response_format", "text", NULL };
    r = simple(t, "RIFFxxxx", ft);
    CHECK(strstr(r, "Content-Type: text/plain") && strstr(r, "\r\n\r\nHello world.\n"), "A: text");
    free(r);
    const char *fv[] = { "response_format", "verbose_json", NULL };
    r = simple(t, "RIFFxxxx", fv);
    CHECK(strstr(r, "\"language\":\"english\",\"duration\":1.250"), "A: verbose_json");
    free(r);
}

static void test_stream(fake_target *t)
{
    const char *f[] = { "stream", "true", NULL };
    char *r = simple(t, "RIFFxxxx", f);
    const char *d1 = strstr(r, "\"delta\":\"Hello\""), *d3 = strstr(r, "\"delta\":\"ld.\"");
    const char *done = strstr(r, "transcript.text.done");
    CHECK(strstr(r, "text/event-stream") && d1 && d3 && done && d1 < d3 && d3 < done,
          "B: deltas in order, then done");
    free(r);
    r = simple(t, "notaudio", f);
    CHECK(strstr(r, "HTTP/1.1 400") && strstr(r, "invalid_audio") && !strstr(r, "event-stream"),
          "B: early error is plain HTTP");
    free(r);
}

static void test_errors(fake_target *t)
{
    size_t len;
    char *body = build_body("bnd", "RIFFxxxx", NULL, &len);
    char *r = transcribe(t, "application/json", body, len);
    CHECK(strstr(r, "HTTP/1.1 400") && strstr(r, "invalid_multipart"), "C: no boundary");
    free(r);
    r = transcribe(t, "multipart/form-data; boundary=bnd", body, len - 8);
    CHECK(strstr(r, "HTTP/1.1 400") && strstr(r, "truncated"), "C: truncated body");
    free(r);
    setenv("PN_AUDIO_MAX_BYTES", "4", 1);
    r = transcribe(t, "multipart/form-data; boundary=bnd", body, len);
    CHECK(strstr(r, "HTTP/1.1 413"), "C: file over PN_AUDIO_MAX_BYTES -> 413");
    unsetenv("PN_AUDIO_MAX_BYTES");
    free(r);
    free(body);
    r = simple(t, NULL, (const char *[]){ "model", "m", NULL });
    CHECK(strstr(r, "HTTP/1.1 400") && strstr(r, "\"param\":\"file\""), "C: missing file");
    free(r);
    r = simple(t, "RIFFxxxx", (const char *[]){ "response_format", "srt", NULL });
    CHECK(strstr(r, "HTTP/1.1 400") && strstr(r, "response_format"), "C: srt refused");
    free(r);
    r = simple(t, "OggS....", NULL);
    CHECK(strstr(r, "HTTP/1.1 400") && strstr(r, "send WAV audio"), "C: unreadable audio -> 400");
    free(r);
    fake_target chat = { k_chat_model, PTHREAD_MUTEX_INITIALIZER };
    r = simple(&chat, "RIFFxxxx", NULL);
    CHECK(strstr(r, "HTTP/1.1 400") && strstr(r, "model_not_supported"), "C: not a speech model");
    free(r);
    oai_audio_set_backend(NULL);
    r = simple(t, "RIFFxxxx", NULL);
    CHECK(strstr(r, "HTTP/1.1 400") && strstr(r, "model_not_supported"), "C: no backend");
    free(r);
    oai_audio_set_backend(&k_fake);
}

static void test_empty_registry(void)
{
    mr_registry reg;
    if (mr_init(&reg) != 0) {
        CHECK(0, "D: mr_init");
        return;
    }
    size_t len;
    char *body = build_body("bnd", "RIFFxxxx", NULL, &len);
    hs_request req;
    memset(&req, 0, sizeof req);
    req.method = "POST";
    req.path = "/v1/audio/transcriptions";
    req.content_type = "multipart/form-data; boundary=bnd";
    req.body = body;
    req.body_len = len;
    int sv[2];
    socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    oai_handle_transcriptions(sv[1], &reg, &req);
    close(sv[1]);
    char *r = drain(sv[0]);
    close(sv[0]);
    CHECK(strstr(r, "HTTP/1.1 503") && strstr(r, "no_models_loaded"), "D: no model loaded -> 503");
    free(r);
    free(body);
    mr_free(&reg);
}

static void test_serialized(fake_target *t)
{
    g_expect_locked = &t->lock;
    g_lock_was_held = 0;
    free(simple(t, "RIFFxxxx", NULL));
    g_expect_locked = NULL;
    CHECK(g_lock_was_held, "E: the backend ran under the model's lock");
}

/* The client side of F: wait for the interim 100, then send the 4-byte body. */
static void *continue_client(void *arg)
{
    int fd = *(int *)arg;
    char buf[64] = "";
    ssize_t n = read(fd, buf, sizeof buf - 1);
    int ok = n > 0 && strncmp(buf, "HTTP/1.1 100 Continue\r\n\r\n", 25) == 0 &&
             write(fd, "abcd", 4) == 4;
    if (!ok)
        shutdown(fd, SHUT_RDWR);   /* unblock the server's body read */
    return ok ? arg : NULL;
}

/* F: a client sending Expect: 100-continue waits for the interim reply before the body. */
static void test_expect_continue(void)
{
    int sv[2];
    socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    const char *head = "POST /v1/audio/transcriptions HTTP/1.1\r\nContent-Type: multipart/form-data; "
                       "boundary=b\r\nContent-Length: 4\r\nExpect: 100-continue\r\n\r\n";
    if (write(sv[0], head, strlen(head)) < 0)
        CHECK(0, "F: write head");
    struct timeval two_s = { 2, 0 };
    setsockopt(sv[0], SOL_SOCKET, SO_RCVTIMEO, &two_s, sizeof two_s);
    pthread_t client;
    int client_fd = sv[0], status = 1;
    pthread_create(&client, NULL, continue_client, &client_fd);
    hs_request req;
    int rc = hs_read_request(sv[1], &req);
    void *client_rc = NULL;
    pthread_join(client, &client_rc);
    status = client_rc ? 0 : 1;
    CHECK(rc == 0 && req.body_len == 4 && memcmp(req.body, "abcd", 4) == 0 && status == 0 &&
          req.content_type && strstr(req.content_type, "boundary=b"),
          "F: 100 Continue sent, body read, Content-Type kept");
    if (rc == 0)
        hs_request_free(&req);
    close(sv[0]);
    close(sv[1]);
}

int main(void)
{
    printf("test_openai_audio\n");
    oai_audio_set_backend(&k_fake);
    fake_target t = { k_asr_model, PTHREAD_MUTEX_INITIALIZER };
    test_formats(&t);
    test_stream(&t);
    test_errors(&t);
    test_empty_registry();
    test_serialized(&t);
    test_expect_continue();
    if (g_failed) {
        printf("test_openai_audio: %d FAILED\n", g_failed);
        return 1;
    }
    printf("test_openai_audio: all passed\n");
    return 0;
}
