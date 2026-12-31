/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_asr_route_e2e.c
 * @brief  POST /v1/audio/transcriptions end to end on the CPU core: a real (tiny) Qwen3-ASR
 *         model (qwen3_asr_tiny.c), the engine backend (asr_backend.c) and the real handler,
 *         over a socketpair. The reply's text equals pn_asr_transcribe on the same WAV.
 * @status Done.
 * @issues None
 * @todo   None
 *
 *   A. response_format=text: the body is the direct transcript plus a newline;
 *   B. stream=true, language=en: the direct forced run's pieces arrive as delta events in order,
 *      and the done event is exactly pn_tx_done_event of that result;
 *   C. the comparison can fail: the direct transcript with its last byte changed differs.
 * A reader thread drains the socket while the handler writes (a long stream fills the buffer).
 */
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../include/moltra.h"
#include "../src/serve/asr_backend.h"
#include "../src/serve/http_server.h"
#include "../src/serve/openai_audio.h"
#include "../src/serve/transcription_request.h"
#include "qwen3_asr_tiny.h"

#define DIR "build/test_asr_route_e2e"
#define SR 16000
#define N_SAMPLES (SR * 2)

static int g_failed;

#define CHECK(cond, msg) do { \
    if (!(cond)) { fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); g_failed++; } \
    else printf("  ok: %s\n", (msg)); \
} while (0)

static void put32(unsigned char *p, uint32_t v) { p[0] = v; p[1] = v >> 8; p[2] = v >> 16; p[3] = v >> 24; }
static void put16(unsigned char *p, uint16_t v) { p[0] = v; p[1] = v >> 8; }

/* A mono PCM16 16 kHz WAV of two tones; caller frees. */
static unsigned char *make_wav(size_t *len)
{
    *len = 44 + (size_t)N_SAMPLES * 2;
    unsigned char *w = calloc(1, *len);
    if (!w)
        return NULL;
    memcpy(w, "RIFF", 4);
    put32(w + 4, (uint32_t)(*len - 8));
    memcpy(w + 8, "WAVEfmt ", 8);
    put32(w + 16, 16);
    put16(w + 20, 1);
    put16(w + 22, 1);
    put32(w + 24, SR);
    put32(w + 28, SR * 2);
    put16(w + 32, 2);
    put16(w + 34, 16);
    memcpy(w + 36, "data", 4);
    put32(w + 40, (uint32_t)N_SAMPLES * 2);
    for (int i = 0; i < N_SAMPLES; i++) {
        float s = 0.3f * sinf(2.0f * 3.14159265f * 330.0f * (float)i / SR) +
                  0.1f * sinf(2.0f * 3.14159265f * 1700.0f * (float)i / SR);
        put16(w + 44 + 2 * i, (uint16_t)(int16_t)lrintf(s * 32767.0f));
    }
    return w;
}

/* multipart body: the file part (binary) and text fields. */
static char *build_body(const unsigned char *file, size_t file_len, const char **fields, size_t *len)
{
    size_t cap = file_len + 4096;
    char *b = malloc(cap);
    if (!b)
        return NULL;
    int n = snprintf(b, cap, "--bnd\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
                             "Content-Type: audio/wav\r\n\r\n");
    memcpy(b + n, file, file_len);
    size_t at = (size_t)n + file_len;
    at += (size_t)snprintf(b + at, cap - at, "\r\n");
    for (int i = 0; fields && fields[i]; i += 2)
        at += (size_t)snprintf(b + at, cap - at, "--bnd\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n",
                               fields[i], fields[i + 1]);
    at += (size_t)snprintf(b + at, cap - at, "--bnd--\r\n");
    *len = at;
    return b;
}

typedef struct {
    int fd;
    char *buf;
    size_t len;
} drain_job;

static void *drain(void *arg)
{
    drain_job *d = arg;
    size_t cap = 1 << 16;
    d->buf = malloc(cap);
    for (;;) {
        if (d->len + 1 >= cap) {
            char *g = realloc(d->buf, cap * 2);
            if (!g)
                break;
            d->buf = g;
            cap *= 2;
        }
        ssize_t r = read(d->fd, d->buf + d->len, cap - d->len - 1);
        if (r <= 0)
            break;
        d->len += (size_t)r;
    }
    d->buf[d->len] = '\0';
    return NULL;
}

/* One request through oai_audio_parse + oai_audio_answer; the raw reply (caller frees). */
static char *post(pn_model *m, pn_state *st, pthread_mutex_t *lock, char *body, size_t len)
{
    hs_request req;
    memset(&req, 0, sizeof req);
    req.method = "POST";
    req.path = "/v1/audio/transcriptions";
    req.content_type = "multipart/form-data; boundary=bnd";
    req.body = body;
    req.body_len = len;
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0)
        return strdup("");
    drain_job d = { sv[0], NULL, 0 };
    pthread_t th;
    if (pthread_create(&th, NULL, drain, &d) != 0) {
        close(sv[0]);
        close(sv[1]);
        return strdup("");
    }
    pn_tx_request *tx = malloc(sizeof *tx);
    if (tx && oai_audio_parse(sv[1], &req, tx) == 0) {
        oai_audio_target target = { "tiny", m, st, lock, NULL, 0 };
        int tokens = 0;
        oai_audio_answer(sv[1], &target, tx, &tokens);
    }
    free(tx);
    close(sv[1]);
    pthread_join(th, NULL);
    close(sv[0]);
    return d.buf;
}

/* The direct run's pieces, as the handler would send them. */
typedef struct {
    char **piece;
    int n, cap;
} pieces;

static int collect(const char *piece, void *user)
{
    pieces *p = user;
    if (p->n == p->cap) {
        char **g = realloc(p->piece, (size_t)(p->cap * 2 + 64) * sizeof *g);
        if (!g)
            return 1;
        p->piece = g;
        p->cap = p->cap * 2 + 64;
    }
    p->piece[p->n++] = strdup(piece);
    return 0;
}

/* Whether reply carries every piece's delta event, in order. */
static int deltas_in_order(const char *reply, const pieces *p)
{
    const char *at = reply;
    for (int i = 0; i < p->n; i++) {
        char *ev = pn_tx_delta_event(p->piece[i]);
        const char *hit = ev ? strstr(at, ev) : NULL;
        if (hit)
            at = hit + strlen(ev);
        free(ev);
        if (!hit)
            return 0;
    }
    return p->n > 0;
}

int main(void)
{
    char path[256];
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    snprintf(path, sizeof path, "%s/tiny-qwen3asr.gguf", DIR);
    printf("test_asr_route_e2e\n");
    size_t wav_len = 0;
    unsigned char *wav = make_wav(&wav_len);
    pn_model *m = qwen3_asr_tiny_write(path) == 0 ? pn_load(path) : NULL;
    pn_state *st = m ? pn_state_new(m) : NULL;
    CHECK(wav && m && st, "the tiny model loads");
    if (!wav || !m || !st)
        return 1;
    oai_audio_set_backend(pn_asr_audio_backend());

    /* the direct result, on the same decoded samples the backend gets */
    float *pcm = NULL;
    size_t n = 0;
    int rate = 0;
    /* forced: a forced language streams from the first piece (the tiny vocab has no <asr_text>) */
    pieces got = { NULL, 0, 0 };
    pn_asr_result direct, forced;
    memset(&direct, 0, sizeof direct);
    memset(&forced, 0, sizeof forced);
    pn_asr_opts fo = { "English", NULL, 0, 0 };
    int rc = pn_audio_wav_decode(wav, wav_len, &pcm, &n, &rate) == 0 &&
                     pn_asr_transcribe(m, st, pcm, n, rate, NULL, NULL, NULL, &direct) == 0 &&
                     pn_asr_transcribe(m, st, pcm, n, rate, &fo, collect, &got, &forced) == 0
                 ? 0
                 : -1;
    double clip_s = rate > 0 ? (double)n / rate : 0;
    free(pcm);
    CHECK(rc == 0 && direct.text && direct.n_tokens > 0 && got.n > 0, "pn_asr_transcribe decodes tokens");
    pn_model_status ms;   /* each transcription is noted: the loaded row's live real-time factor */
    CHECK(pn_model_status_get(m, &ms) == 0 && ms.rtf_last > 0 && ms.rtf_p50 > 0 &&
              ms.audio_s_total > 2 * clip_s - 1e-6 && ms.audio_s_total < 2 * clip_s + 1e-6,
          "status: rtf_last, rtf_p50 and both clips' seconds");
    printf("  direct: %d tokens, %zu bytes\n", direct.n_tokens, direct.text ? strlen(direct.text) : 0);

    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    const char *text_fields[] = { "model", "tiny", "response_format", "text", NULL };
    size_t len;
    char *body = build_body(wav, wav_len, text_fields, &len);
    char *reply = post(m, st, &lock, body, len);
    free(body);
    const char *rbody = strstr(reply, "\r\n\r\n");
    size_t want_len = direct.text ? strlen(direct.text) + 1 : 0;
    char *want = malloc(want_len + 1);
    if (want && direct.text)
        snprintf(want, want_len + 1, "%s\n", direct.text);
    CHECK(strstr(reply, " 200 ") && rbody && want && strcmp(rbody + 4, want) == 0,
          "A: text reply == the direct transcript");
    /* C: the comparison can fail */
    if (want && want_len >= 2) {
        want[want_len - 2] ^= 1;
        CHECK(!rbody || strcmp(rbody + 4, want) != 0, "C: a one-byte change differs");
    }
    free(want);
    free(reply);

    const char *stream_fields[] = { "model", "tiny", "stream", "true", "language", "en", NULL };
    body = build_body(wav, wav_len, stream_fields, &len);
    reply = post(m, st, &lock, body, len);
    free(body);
    pn_tx_output out = { forced.text, forced.language, forced.audio_s, forced.n_tokens };
    char *done = pn_tx_done_event(&out);
    CHECK(deltas_in_order(reply, &got), "B: every piece's delta event, in order");
    CHECK(done && strstr(reply, done) != NULL, "B: the done event is the direct result's");
    free(done);
    free(reply);

    for (int i = 0; i < got.n; i++)
        free(got.piece[i]);
    free(got.piece);
    pn_asr_result_free(&direct);
    pn_asr_result_free(&forced);
    pn_state_free(st);
    pn_model_free(m);
    free(wav);
    printf(g_failed ? "test_asr_route_e2e: %d FAILED\n" : "test_asr_route_e2e: all passed\n", g_failed);
    return g_failed ? 1 : 0;
}
