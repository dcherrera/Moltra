/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_openai_voice_encode.c
 * @brief  POST /v1/audio/voices/encode on a fake speech backend (no model):
 *   A. a full form: 200, the voice file as application/octet-stream with X-Voice-Similarity; the
 *      backend gets both clips byte for byte and the three texts, under the model's lock;
 *   B. a check that says no (other speaker, wrong consent words): 400 voice_check_failed with
 *      the backend's reason; a backend failure: 500;
 *   C. each required field missing: 400 naming it; no reference_text: encoded with ""; text over its cap: 400; not multipart: 400;
 *      over 25 MB: 413 before any parsing;
 *   D. a preset-voice model, a model that does not speak, a backend without encode: 400, no
 *      encode run; an empty registry: 503;
 *   E. the "voice_clone" probe: only a cloning model with an encode slot;
 *   F. 1,000 encodes: peak RSS flat.
 */
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

#include "../src/serve/http_server.h"
#include "../src/serve/model_registry.h"
#include "../src/serve/openai_speech.h"

static int g_failed = 0, g_quiet;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_failed++; \
    } else if (!g_quiet) { \
        printf("  ok: %s\n", (msg)); \
    } \
} while (0)

/* ---- the fake backend ---- */

static pn_model *const k_speech = (pn_model *)0x1;   /* preset voices only; never dereferenced */
static pn_model *const k_chat = (pn_model *)0x2;
static pn_model *const k_clone = (pn_model *)0x3;
static const uint8_t k_voice[] = { 'V', 'O', 'I', 'C', 0, 1, 2, 3 };

static int g_calls, g_refuse, g_break, g_lock_was_held, g_seen_rtext_set;
static pthread_mutex_t *g_expect_locked;
static char g_seen_ref[64], g_seen_consent[64], g_seen_rtext[64], g_seen_name[64], g_seen_ctext[64];

static int fake_is_speech(const pn_model *m) { return m == k_speech || m == k_clone; }
static int fake_clones(const pn_model *m) { return m == k_clone; }

static int fake_voices(const pn_model *m, char ***ids, size_t *n)
{
    (void)m;
    *ids = NULL;
    *n = 0;
    return 0;
}

static int fake_synthesize(pn_model *m, const char *text, const pn_tts_opts *o, pn_tts_chunk_fn on_chunk,
                           void *user, pn_tts_result *out, char *err, size_t err_cap)
{
    (void)m, (void)text, (void)o, (void)on_chunk, (void)user, (void)out;
    snprintf(err, err_cap, "not in this test");
    return -1;
}

static void fake_free(pn_tts_result *r) { (void)r; }

static int fake_encode(pn_model *m, const pn_speech_voice_req *req, pn_bytes *voice, double *similarity, char *err,
                       size_t err_cap)
{
    (void)m;
    g_calls++;
    if (g_expect_locked)
        g_lock_was_held = pthread_mutex_trylock(g_expect_locked) != 0;
    memset(g_seen_ref, 0, sizeof(g_seen_ref));
    memset(g_seen_consent, 0, sizeof(g_seen_consent));
    memcpy(g_seen_ref, req->reference, req->reference_len < 63 ? req->reference_len : 63);
    memcpy(g_seen_consent, req->consent, req->consent_len < 63 ? req->consent_len : 63);
    g_seen_rtext_set = req->reference_text != NULL;
    snprintf(g_seen_rtext, sizeof(g_seen_rtext), "%s", req->reference_text ? req->reference_text : "");
    snprintf(g_seen_name, sizeof(g_seen_name), "%s", req->speaker_name);
    snprintf(g_seen_ctext, sizeof(g_seen_ctext), "%s", req->consent_text);
    if (g_refuse) {
        snprintf(err, err_cap, "the consent clip is another speaker (similarity 0.21)");
        return 1;
    }
    if (g_break) {
        snprintf(err, err_cap, "the speaker encoder fell over");
        return -1;
    }
    voice->data = malloc(sizeof(k_voice));
    memcpy(voice->data, k_voice, sizeof(k_voice));
    voice->len = sizeof(k_voice);
    *similarity = 0.8125;
    return 0;
}

static const pn_speech_backend k_fake = { fake_is_speech, fake_clones, fake_voices, fake_synthesize, fake_free,
                                          fake_encode, NULL };
static const pn_speech_backend k_no_encode = { fake_is_speech, fake_clones, fake_voices, fake_synthesize,
                                               fake_free, NULL, NULL };

/* ---- request plumbing ---- */

#define BOUNDARY "XyZ123"

typedef struct {
    char  *data;
    size_t len;
} buf;

static void put(buf *b, const void *p, size_t n)
{
    b->data = realloc(b->data, b->len + n + 1);
    memcpy(b->data + b->len, p, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void put_s(buf *b, const char *s) { put(b, s, strlen(s)); }

/* A form part: a file when filename is set. */
static void part(buf *b, const char *name, const char *filename, const void *data, size_t n)
{
    char head[256];

    snprintf(head, sizeof(head), "--" BOUNDARY "\r\nContent-Disposition: form-data; name=\"%s\"%s%s%s\r\n%s\r\n",
             name, filename ? "; filename=\"" : "", filename ? filename : "", filename ? "\"" : "",
             filename ? "Content-Type: audio/wav\r\n" : "");
    put_s(b, head);
    put(b, data, n);
    put_s(b, "\r\n");
}

/* The full form, leaving out the field named skip (NULL = none). The clips hold a NUL each. */
static buf form(const char *skip)
{
    static const char ref[] = "RIFF\0ref-clip", consent[] = "RIFF\0consent-clip";
    buf b = { NULL, 0 };

    if (!skip || strcmp(skip, "model"))
        part(&b, "model", NULL, "qwen3-tts", 9);
    if (!skip || strcmp(skip, "reference"))
        part(&b, "reference", "ref.wav", ref, sizeof(ref) - 1);
    if (!skip || strcmp(skip, "consent_audio"))
        part(&b, "consent_audio", "consent.wav", consent, sizeof(consent) - 1);
    if (!skip || strcmp(skip, "reference_text"))
        part(&b, "reference_text", NULL, "Hello from my kitchen.", 22);
    if (!skip || strcmp(skip, "speaker_name"))
        part(&b, "speaker_name", NULL, "Ada", 3);
    if (!skip || strcmp(skip, "consent_text"))
        part(&b, "consent_text", NULL, "I agree to this voice.", 22);
    put_s(&b, "--" BOUNDARY "--\r\n");
    return b;
}

static buf drain(int fd)
{
    buf r = { malloc(1 << 16), 0 };

    for (ssize_t got; (got = read(fd, r.data + r.len, (1 << 16) - r.len - 1)) > 0;)
        r.len += (size_t)got;
    r.data[r.len] = '\0';
    return r;
}

static const char *g_finish;

/* One request through oai_voice_encode_parse + oai_voice_encode_answer on model m. */
static buf encode(pn_model *m, pthread_mutex_t *lock, const buf *body, const char *ctype)
{
    hs_request req;
    pn_speech_voice_req vreq;
    oai_voice_fields f;
    int sv[2];
    buf out;

    memset(&req, 0, sizeof(req));
    req.method = (char *)"POST";
    req.path = (char *)"/v1/audio/voices/encode";
    req.body = body->data;
    req.body_len = body->len;
    req.content_type = (char *)ctype;
    socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    g_finish = NULL;
    if (oai_voice_encode_parse(sv[1], &req, &vreq, &f) == 0) {
        oai_speech_target t = { "m", m, lock, 1 };
        g_finish = oai_voice_encode_answer(sv[1], &t, &vreq);
        oai_voice_fields_free(&f);
    }
    hs_set_thread_response_headers(NULL);
    close(sv[1]);
    out = drain(sv[0]);
    close(sv[0]);
    return out;
}

static const char *k_ctype = "multipart/form-data; boundary=" BOUNDARY;

static void test_ok(pthread_mutex_t *lock)
{
    buf b = form(NULL), r;
    const char *body;

    g_expect_locked = lock;
    r = encode(k_clone, lock, &b, k_ctype);
    g_expect_locked = NULL;
    body = strstr(r.data, "\r\n\r\n");
    CHECK(strstr(r.data, "HTTP/1.1 200") && strstr(r.data, "Content-Type: application/octet-stream") &&
          strstr(r.data, "X-Voice-Similarity: 0.8125\r\n") && body &&
          (size_t)(r.data + r.len - (body + 4)) == sizeof(k_voice) && memcmp(body + 4, k_voice, sizeof(k_voice)) == 0,
          "A: the voice file with its similarity");
    CHECK(g_finish && strcmp(g_finish, "stop") == 0, "A: finish stop");
    CHECK(memcmp(g_seen_ref, "RIFF", 4) == 0 && g_seen_ref[4] == '\0' &&
          strcmp(g_seen_consent + 5, "consent-clip") == 0 && strcmp(g_seen_ref + 5, "ref-clip") == 0,
          "A: both clips byte for byte (binary-safe)");
    CHECK(strcmp(g_seen_rtext, "Hello from my kitchen.") == 0 && strcmp(g_seen_name, "Ada") == 0 &&
          strcmp(g_seen_ctext, "I agree to this voice.") == 0, "A: the three texts");
    CHECK(g_lock_was_held, "A: encode ran under the model's lock");
    free(r.data);
    free(b.data);
}

static void test_refused(pthread_mutex_t *lock)
{
    buf b = form(NULL), r;

    g_refuse = 1;
    r = encode(k_clone, lock, &b, k_ctype);
    g_refuse = 0;
    CHECK(strstr(r.data, "HTTP/1.1 400") && strstr(r.data, "voice_check_failed") &&
          strstr(r.data, "the consent clip is another speaker (similarity 0.21)") && g_finish &&
          strcmp(g_finish, "refused") == 0, "B: a failed check is a 400 in the backend's words");
    free(r.data);
    g_break = 1;
    r = encode(k_clone, lock, &b, k_ctype);
    g_break = 0;
    CHECK(strstr(r.data, "HTTP/1.1 500") && strstr(r.data, "the speaker encoder fell over"), "B: a failure is a 500");
    free(r.data);
    free(b.data);
}

static void test_fields(pthread_mutex_t *lock)
{
    static const char *const required[] = { "reference", "consent_audio", "speaker_name", "consent_text" };
    char want[64], msg[96];
    buf b, r;
    int calls = g_calls;

    for (size_t i = 0; i < sizeof(required) / sizeof(required[0]); i++) {
        b = form(required[i]);
        r = encode(k_clone, lock, &b, k_ctype);
        snprintf(want, sizeof(want), "\"param\":\"%s\"", required[i]);
        snprintf(msg, sizeof(msg), "C: no %s -> 400 naming it", required[i]);
        CHECK(strstr(r.data, "HTTP/1.1 400") && strstr(r.data, "missing_required_parameter") && strstr(r.data, want),
              msg);
        free(r.data);
        free(b.data);
    }
    b = form("reference_text");
    r = encode(k_clone, lock, &b, k_ctype);
    CHECK(strstr(r.data, "HTTP/1.1 200") && g_seen_rtext_set && g_seen_rtext[0] == '\0',
          "C: no reference_text -> encoded with \"\" (an x-vector-only voice)");
    free(r.data);
    free(b.data);
    b = form("model");
    r = encode(k_clone, lock, &b, k_ctype);
    CHECK(strstr(r.data, "HTTP/1.1 200"), "C: model is optional (one loaded model answers)");
    free(r.data);
    free(b.data);
    calls = g_calls - calls;
    CHECK(calls == 2, "C: no encode ran for a refused form");

    b = (buf){ NULL, 0 };
    char *long_text = malloc(5000);
    memset(long_text, 'a', 5000);
    part(&b, "reference", "r.wav", "RIFF", 4);
    part(&b, "consent_audio", "c.wav", "RIFF", 4);
    part(&b, "reference_text", NULL, long_text, 5000);
    part(&b, "speaker_name", NULL, "Ada", 3);
    part(&b, "consent_text", NULL, "ok", 2);
    put_s(&b, "--" BOUNDARY "--\r\n");
    r = encode(k_clone, lock, &b, k_ctype);
    CHECK(strstr(r.data, "HTTP/1.1 400") && strstr(r.data, "\"param\":\"reference_text\""), "C: text over 4096 -> 400");
    free(r.data);
    free(long_text);

    r = encode(k_clone, lock, &b, "application/json");
    CHECK(strstr(r.data, "HTTP/1.1 400") && strstr(r.data, "invalid_multipart"), "C: not multipart -> 400");
    free(r.data);
    free(b.data);
    /* a well-formed form one byte over the cap: refused for its size, not read */
    b = (buf){ NULL, 0 };
    char *clip = calloc(1, PN_SP_VOICE_UPLOAD_MAX);
    part(&b, "reference", "r.wav", clip, PN_SP_VOICE_UPLOAD_MAX);
    put_s(&b, "--" BOUNDARY "--\r\n");
    free(clip);
    r = encode(k_clone, lock, &b, k_ctype);
    CHECK(strstr(r.data, "HTTP/1.1 413") && strstr(r.data, "file_too_large"), "C: over 25 MB -> 413");
    free(r.data);
    free(b.data);
}

static void test_models(pthread_mutex_t *lock)
{
    buf b = form(NULL), r;
    int calls = g_calls;
    mr_registry reg;
    hs_request req;
    int sv[2];

    r = encode(k_speech, lock, &b, k_ctype);
    CHECK(strstr(r.data, "HTTP/1.1 400") && strstr(r.data, "preset voices only"), "D: a preset-voice model -> 400");
    free(r.data);
    r = encode(k_chat, lock, &b, k_ctype);
    CHECK(strstr(r.data, "HTTP/1.1 400") && strstr(r.data, "does not speak"), "D: a model that does not speak -> 400");
    free(r.data);
    oai_speech_set_backend(&k_no_encode);
    r = encode(k_clone, lock, &b, k_ctype);
    CHECK(strstr(r.data, "HTTP/1.1 400") && strstr(r.data, "preset voices only"), "D: a backend without encode -> 400");
    CHECK(!oai_speech_model_clones(k_clone), "E: no voice_clone without an encode slot");
    oai_speech_set_backend(&k_fake);
    free(r.data);
    CHECK(g_calls == calls, "D: no encode ran");
    CHECK(oai_speech_model_clones(k_clone) && !oai_speech_model_clones(k_speech) && !oai_speech_model_clones(k_chat),
          "E: voice_clone for the cloning model only");

    if (mr_init(&reg) == 0) {
        memset(&req, 0, sizeof(req));
        req.method = (char *)"POST";
        req.path = (char *)"/v1/audio/voices/encode";
        req.body = b.data;
        req.body_len = b.len;
        req.content_type = (char *)k_ctype;
        socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
        oai_handle_voice_encode(sv[1], &reg, &req);
        close(sv[1]);
        r = drain(sv[0]);
        close(sv[0]);
        CHECK(strstr(r.data, "HTTP/1.1 503") && strstr(r.data, "no_models_loaded"), "D: empty registry -> 503");
        free(r.data);
        mr_free(&reg);
    }
    free(b.data);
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

static void test_many(pthread_mutex_t *lock)
{
    buf b = form(NULL);
    long at100 = 0;

    g_quiet = 1;
    for (int i = 1; i <= 1000; i++) {
        g_refuse = i % 3 == 0;
        free(encode(k_clone, lock, &b, k_ctype).data);
        if (i == 100)
            at100 = peak_rss_kb();
    }
    g_refuse = 0;
    g_quiet = 0;
    CHECK(peak_rss_kb() - at100 < 1024, "F: 1,000 encodes, peak RSS flat (< 1 MiB growth after the first 100)");
    printf("  peak RSS after 100: %ld KiB, after 1000: %ld KiB\n", at100, peak_rss_kb());
    free(b.data);
}

int main(void)
{
    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

    printf("test_openai_voice_encode\n");
    signal(SIGPIPE, SIG_IGN);
    oai_speech_set_backend(&k_fake);
    test_ok(&lock);
    test_refused(&lock);
    test_fields(&lock);
    test_models(&lock);
    test_many(&lock);
    if (g_failed) {
        printf("test_openai_voice_encode: %d FAILED\n", g_failed);
        return 1;
    }
    printf("test_openai_voice_encode: all passed\n");
    return 0;
}
