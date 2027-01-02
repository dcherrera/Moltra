/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_asr_replica_route.c
 * @brief  Live transcription sessions across two copies of one speech model (the registry's replicas, as on two dies
 *         of a card): with one live session a copy, a second open goes to the other copy (201, not 429), a third is
 *         429; each session's pushes and its finish go to the copy its stream runs on, and each one's live text and
 *         finish equal its audio streamed alone. Tiny Qwen3-ASR model on the CPU, the real route
 *         (oai_handle_transcription_sessions on a registry).
 * @status Done.
 * @issues None
 * @todo   None
 *
 * Red proof: -DPN_AUDIO_STREAM_RED=3 (every request to the first copy) fails the second open and the texts.
 * No child processes (a socketpair per request).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../include/moltra.h"
#include "../src/serve/asr_backend.h"
#include "../src/serve/model_registry.h"
#include "../src/serve/openai_audio.h"
#include "../src/serve/openai_audio_stream.h"
#include "qwen3_asr_tiny.h"

#define DIR "build/test_asr_replica_route"
#define SR 16000
#define PIECE (SR / 4)

static int g_failed;
static mr_registry g_reg;

static void check(int ok, const char *what)
{
    printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    g_failed |= !ok;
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

static char *call(const char *method, const char *path, const void *body, size_t len)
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
    socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    oai_handle_transcription_sessions(sv[1], &g_reg, &req);
    close(sv[1]);
    char *out = drain(sv[0]);
    close(sv[0]);
    free(copy);
    return out;
}

/* The JSON string after `"key":"`, unescaped for \" and \\ only (enough for a compare). New string. */
static char *field(const char *r, const char *key)
{
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\":\"", key);
    const char *p = strstr(r, pat);
    if (!p)
        return NULL;
    p += strlen(pat);
    char *out = malloc(strlen(p) + 1);
    size_t n = 0;
    for (; *p && *p != '"'; p++) {
        if (*p == '\\' && p[1] == 'u') {   /* \u00XX control bytes */
            unsigned v = 0;
            sscanf(p + 2, "%4x", &v);
            out[n++] = (char)v;
            p += 5;
            continue;
        }
        if (*p == '\\' && p[1]) {
            p++;
            const char *esc = strchr("nrtbf", *p);
            out[n++] = esc ? "\n\r\t\b\f"[esc - "nrtbf"] : *p;
            continue;
        }
        out[n++] = *p;
    }
    out[n] = 0;
    return out;
}

static float *make_audio(size_t n, float f0, float f1)
{
    float *x = malloc(n * sizeof(float));
    for (size_t i = 0; x && i < n; i++)
        x[i] = 0.3f * sinf(2.0f * 3.14159265f * f0 * (float)i / SR) + 0.1f * sinf(2.0f * 3.14159265f * f1 * (float)i / SR);
    return x;
}

static char *open_session(int *status)
{
    const char *j = "{\"model\":\"tiny\",\"sample_rate\":16000,\"format\":\"f32le\",\"interval_s\":1.0}";
    char *r = call("POST", "/v1/audio/transcriptions/sessions", j, strlen(j));
    *status = strstr(r, "201 ") ? 201 : strstr(r, "429 ") ? 429 : 0;
    char *id = *status == 201 ? field(r, "id") : NULL;
    free(r);
    return id;
}

/* Push x in pieces on session id; its finish text (new string) or NULL. *live: the last push's text. */
static char *stream(const char *id, const float *x, size_t n, char **live)
{
    char path[160];
    snprintf(path, sizeof path, "/v1/audio/transcriptions/sessions/%s/audio", id);
    *live = NULL;
    for (size_t at = 0; at + PIECE <= n; at += PIECE) {
        char *r = call("POST", path, x + at, PIECE * sizeof(float));
        char *t = field(r, "text");
        if (t) {
            free(*live);
            *live = t;
        }
        free(r);
    }
    snprintf(path, sizeof path, "/v1/audio/transcriptions/sessions/%s/finish", id);
    char *r = call("POST", path, "", 0);
    char *t = field(r, "text");
    free(r);
    return t;
}

/* The same audio straight through the stream API: live text and finish (new strings). */
static void alone(pn_model *m, const float *x, size_t n, char **live, char **fin)
{
    pn_state *st = pn_state_new(m);
    pn_asr_stream_opts so = { PN_ASR_STREAM_DICTATE, 1.0, 0 };
    char err[128];
    pn_asr_stream *s = pn_asr_stream_open(m, st, SR, NULL, &so, err, sizeof err);
    for (size_t at = 0; s && at + PIECE <= n; at += PIECE)
        pn_asr_stream_push(s, x + at, PIECE);
    pn_asr_stream_info info;
    pn_asr_stream_get(s, &info);
    *live = strdup(info.text ? info.text : "");
    pn_asr_result r;
    *fin = s && pn_asr_stream_finish(s, &r) == 0 ? strdup(r.text ? r.text : "") : NULL;
    if (*fin)
        pn_asr_result_free(&r);
    pn_asr_stream_close(s);
    pn_state_free(st);
}

int main(void)
{
    char path[256], err[256];
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    snprintf(path, sizeof path, "%s/tiny-qwen3asr.gguf", DIR);
    printf("test_asr_replica_route\n");
    setenv("PN_ASR_FINISH", "exact", 1);
    check(qwen3_asr_tiny_write(path) == 0 && mr_init(&g_reg) == 0, "the tiny model and a registry");
    oai_audio_set_backend(pn_asr_audio_backend());
    pn_load_opts lo = { 0 };
    int ok = mr_load_replica(&g_reg, path, "tiny", &lo, NULL, 0, 0, 1, 0, 1, err, sizeof err) == 0 &&
             mr_load_replica(&g_reg, path, "tiny", &lo, NULL, 0, 0, 1, 0, 2, err, sizeof err) == 0;
    check(ok, "two copies of the model, one live session each");
    if (!ok) {
        printf("  (%s)\ntest_asr_replica_route: FAILED\n", err);
        return 1;
    }
    size_t na = (size_t)(6.5 * SR), nb = (size_t)(5.25 * SR);
    float *xa = make_audio(na, 220.0f, 700.0f), *xb = make_audio(nb, 330.0f, 1100.0f);
    int s1 = 0, s2 = 0, s3 = 0;
    char *a = open_session(&s1), *b = open_session(&s2), *c = open_session(&s3);
    check(s1 == 201 && s2 == 201, "the second open goes to the other copy (201)");
    check(s3 == 429, "a third open: both copies full (429)");
    free(c);
    char *la = NULL, *lb = NULL, *fa = a ? stream(a, xa, na, &la) : NULL, *fb = b ? stream(b, xb, nb, &lb) : NULL;
    mr_entry *e = mr_acquire(&g_reg, "tiny");
    char *ra = NULL, *rfa = NULL, *rb = NULL, *rfb = NULL;
    if (e) {
        alone(e->model, xa, na, &ra, &rfa);
        alone(e->model, xb, nb, &rb, &rfb);
        mr_release(&g_reg, e);
    }
    printf("  A: live \"%.30s\" finish \"%.30s\"\n  B: live \"%.30s\" finish \"%.30s\"\n", la ? la : "-", fa ? fa : "-",
           lb ? lb : "-", fb ? fb : "-");
    check(fa && fb && rfa && rfb && la && lb && ra && rb && strcmp(fa, rfa) == 0 && strcmp(fb, rfb) == 0 &&
              strcmp(la, ra) == 0 && strcmp(lb, rb) == 0,
          "each session's live text and finish = its audio alone, on its own copy");
    free(a), free(b), free(la), free(lb), free(fa), free(fb), free(ra), free(rfa), free(rb), free(rfb);
    free(xa), free(xb);
    mr_free(&g_reg);
    printf(g_failed ? "test_asr_replica_route: FAILED\n" : "test_asr_replica_route: all passed\n");
    return g_failed;
}
