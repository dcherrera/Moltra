/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_asr_stream_route_e2e.c
 * @brief  /v1/audio/transcriptions/sessions end to end on the CPU core with the tiny Qwen3-ASR model and the engine
 *         backend: a 48 kHz pcm16le dictation pushed in 0.2 s pieces ends with the same live text and the same
 *         finish text as pn_asr_stream_* called directly on the same samples; a wake session that turns into a
 *         dictation does too; so does a background session whose decode keeps up (each push's decode runs after its
 *         answer, so an empty push reads the text). Two background sessions on a pool of two states, their pushes in
 *         turns, each end with the live text and finish of its own audio streamed alone.
 *
 * No child processes (a socketpair per request).
 *
 * @status Done.
 * @issues None
 * @todo   None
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
#include "../src/serve/openai_audio_stream.h"
#include "qwen3_asr_tiny.h"

#define DIR "build/test_asr_stream_route_e2e"

static int g_failed;
static pn_model *g_m;
static pn_state *g_st;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static pn_state *g_pool[2];   /* the two-session part: [0] = g_st */
static int g_n_pool;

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
    oai_audio_target t = { "tiny", g_m, g_st, &g_lock, g_n_pool ? g_pool : NULL, g_n_pool };
    oai_audio_session_request(sv[1], &t, &req);
    close(sv[1]);
    char *out = drain(sv[0]);
    close(sv[0]);
    free(copy);
    return out;
}

static char *post_json(const char *path, const char *json)
{
    return call("POST", path, json, strlen(json));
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

int main(void)
{
    char path[256], p[160];
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    snprintf(path, sizeof path, "%s/tiny-qwen3asr.gguf", DIR);
    printf("test_asr_stream_route_e2e\n");
    g_m = qwen3_asr_tiny_write(path) == 0 ? pn_load(path) : NULL;
    g_st = g_m ? pn_state_new(g_m) : NULL;
    check(g_m && g_st, "the tiny model loads");
    if (!g_m || !g_st)
        return 1;
    oai_audio_set_backend(pn_asr_audio_backend());

    /* 6.4 s at 48 kHz, as pcm16le, and the floats the route makes of it */
    size_t n = (size_t)(6.4 * 48000);
    int16_t *pcm = malloc(n * 2);
    float *f = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        double t = (double)i / 48000.0;
        pcm[i] = (int16_t)lrint(9000.0 * sin(2 * 3.14159265 * 220.0 * t) +
                                3000.0 * sin(2 * 3.14159265 * (600.0 + 90.0 * floor(t)) * t));
        f[i] = (float)pcm[i] / 32768.0f;
    }

    /* the direct run */
    pn_asr_stream_opts so = { PN_ASR_STREAM_DICTATE, 2.0, 0 };
    pn_asr_stream *s = pn_asr_stream_open(g_m, g_st, 48000, NULL, &so, NULL, 0);
    size_t piece = 9600;   /* 0.2 s */
    for (size_t at = 0; s && at < n; at += piece)
        pn_asr_stream_push(s, f + at, n - at < piece ? n - at : piece);
    pn_asr_stream_info info;
    pn_asr_stream_get(s, &info);
    char *want_live = strdup(info.text ? info.text : "");
    pn_asr_result fin;
    int frc = s ? pn_asr_stream_finish(s, &fin) : -1;
    char *want_final = frc == 0 ? strdup(fin.text) : NULL;
    if (frc == 0)
        pn_asr_result_free(&fin);
    pn_asr_stream_close(s);

    /* the same through the route */
    char *r = post_json(PN_AUDIO_SESSION_PATH, "{\"sample_rate\":48000,\"format\":\"pcm16le\"}");
    char *id = field(r, "id");
    check(strstr(r, " 201 ") && id, "open a 48 kHz pcm16le dictation");
    free(r);
    snprintf(p, sizeof p, "%s/%s/audio", PN_AUDIO_SESSION_PATH, id ? id : "x");
    char *last = NULL;
    int updated = 0, all200 = 1;
    for (size_t at = 0; at < n; at += piece) {
        size_t k = n - at < piece ? n - at : piece;
        r = call("POST", p, pcm + at, k * 2);
        all200 &= strstr(r, " 200 ") != NULL;
        updated += strstr(r, "\"updated\":true") != NULL;
        free(last);
        last = r;
    }
    char *got_live = last ? field(last, "text") : NULL;
    printf("  live: %d updated replies; \"%.40s\"\n", updated, got_live ? got_live : "");
    check(all200 && updated == 3, "every push 200, one update per 2 s chunk");
    check(got_live && want_live && strcmp(got_live, want_live) == 0, "the live text equals the direct stream's");
    free(last);
    snprintf(p, sizeof p, "%s/%s/finish", PN_AUDIO_SESSION_PATH, id ? id : "x");
    r = call("POST", p, NULL, 0);
    char *got_final = field(r, "text");
    check(strstr(r, " 200 ") && got_final && want_final && strcmp(got_final, want_final) == 0,
          "finish equals the direct stream's finish");
    free(r);

    /* a background session: the decode runs after each answer (here, before the next call) */
    free(id);
    r = post_json(PN_AUDIO_SESSION_PATH, "{\"sample_rate\":48000,\"format\":\"pcm16le\",\"background\":true}");
    id = field(r, "id");
    check(strstr(r, " 201 ") && strstr(r, "\"background\":true") && id, "open a background dictation");
    free(r);
    snprintf(p, sizeof p, "%s/%s/audio", PN_AUDIO_SESSION_PATH, id ? id : "x");
    all200 = 1;
    for (size_t at = 0; at < n; at += piece) {
        size_t k = n - at < piece ? n - at : piece;
        r = call("POST", p, pcm + at, k * 2);
        all200 &= strstr(r, " 200 ") != NULL;
        free(r);
    }
    r = call("POST", p, NULL, 0);   /* nothing new: the answer is the last decode's */
    char *bg_live = field(r, "text");
    check(all200 && bg_live && want_live && strcmp(bg_live, want_live) == 0 && strstr(r, "\"decoded_s\":6.000"),
          "background: a decode that keeps up has the direct stream's live text, decoded to 6 s");
    free(r);
    free(bg_live);
    snprintf(p, sizeof p, "%s/%s/finish", PN_AUDIO_SESSION_PATH, id ? id : "x");
    r = call("POST", p, NULL, 0);
    char *bg_final = field(r, "text");
    check(strstr(r, " 200 ") && bg_final && want_final && strcmp(bg_final, want_final) == 0,
          "background: finish equals the direct stream's finish");
    free(r);
    free(bg_final);

    /* wake, then dictate from 2.5 s, through the route vs direct */
    pn_asr_stream_opts wo = { PN_ASR_STREAM_WAKE, 1.0, 3.0 };
    s = pn_asr_stream_open(g_m, g_st, 48000, NULL, &wo, NULL, 0);
    for (size_t at = 0; s && at < 4 * 48000; at += piece)
        pn_asr_stream_push(s, f + at, piece);
    pn_asr_stream_dictate(s, 2.5);
    for (size_t at = 4 * 48000; s && at < n; at += piece)
        pn_asr_stream_push(s, f + at, n - at < piece ? n - at : piece);
    pn_asr_stream_get(s, &info);
    char *want_wake = strdup(info.text);
    pn_asr_stream_close(s);
    free(id);
    r = post_json(PN_AUDIO_SESSION_PATH, "{\"sample_rate\":48000,\"mode\":\"wake\",\"interval_s\":1}");
    id = field(r, "id");
    free(r);
    snprintf(p, sizeof p, "%s/%s/audio", PN_AUDIO_SESSION_PATH, id ? id : "x");
    for (size_t at = 0; at < 4 * 48000; at += piece)
        free(call("POST", p, pcm + at, piece * 2));
    char dp[160];
    snprintf(dp, sizeof dp, "%s/%s/dictate", PN_AUDIO_SESSION_PATH, id ? id : "x");
    r = post_json(dp, "{\"start_s\":2.5}");
    check(strstr(r, " 200 ") && strstr(r, "\"mode\":\"dictate\""), "wake -> dictate from 2.5 s");
    free(r);
    last = NULL;
    for (size_t at = 4 * 48000; at < n; at += piece) {
        free(last);
        last = call("POST", p, pcm + at, (n - at < piece ? n - at : piece) * 2);
    }
    char *got_wake = last ? field(last, "text") : NULL;
    check(got_wake && strcmp(got_wake, want_wake) == 0, "the dictation after wake equals the direct stream's");
    snprintf(p, sizeof p, "%s/%s", PN_AUDIO_SESSION_PATH, id ? id : "x");
    r = call("DELETE", p, NULL, 0);
    check(strstr(r, " 204 ") != NULL, "delete");
    free(r);
    free(last);

    /* two background sessions on a pool of two, pushes in turns: B's audio is A's backwards */
    int16_t *pcm_b = malloc(n * 2);
    float *f_b = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        pcm_b[i] = pcm[n - 1 - i];
        f_b[i] = f[n - 1 - i];
    }
    s = pn_asr_stream_open(g_m, g_st, 48000, NULL, &so, NULL, 0);
    for (size_t at = 0; s && at < n; at += piece)
        pn_asr_stream_push(s, f_b + at, n - at < piece ? n - at : piece);
    pn_asr_stream_get(s, &info);
    char *want_live_b = strdup(info.text ? info.text : "");
    frc = s ? pn_asr_stream_finish(s, &fin) : -1;
    char *want_final_b = frc == 0 ? strdup(fin.text) : NULL;
    if (frc == 0)
        pn_asr_result_free(&fin);
    pn_asr_stream_close(s);
    g_pool[0] = g_st;
    g_pool[1] = pn_state_new(g_m);
    g_n_pool = 2;
    char *ids[2] = { NULL, NULL }, pa[2][160];
    for (int k = 0; k < 2; k++) {
        r = post_json(PN_AUDIO_SESSION_PATH, "{\"sample_rate\":48000,\"format\":\"pcm16le\",\"background\":true}");
        ids[k] = field(r, "id");
        free(r);
        snprintf(pa[k], sizeof pa[k], "%s/%s/audio", PN_AUDIO_SESSION_PATH, ids[k] ? ids[k] : "x");
    }
    r = post_json(PN_AUDIO_SESSION_PATH, "{\"sample_rate\":48000}");
    check(ids[0] && ids[1] && strstr(r, " 429 "), "a pool of two: two sessions open, the third is 429");
    free(r);
    all200 = 1;
    for (size_t at = 0; at < n; at += piece)
        for (int k = 0; k < 2; k++) {
            size_t len = n - at < piece ? n - at : piece;
            r = call("POST", pa[k], (k ? pcm_b : pcm) + at, len * 2);
            all200 &= strstr(r, " 200 ") != NULL;
            free(r);
        }
    char *live2[2], *fin2[2];
    for (int k = 0; k < 2; k++) {
        r = call("POST", pa[k], NULL, 0);
        live2[k] = field(r, "text");
        free(r);
        snprintf(p, sizeof p, "%s/%s/finish", PN_AUDIO_SESSION_PATH, ids[k] ? ids[k] : "x");
        r = call("POST", p, NULL, 0);
        fin2[k] = field(r, "text");
        free(r);
    }
    printf("  two sessions: \"%.30s\" / \"%.30s\"\n", live2[0] ? live2[0] : "", live2[1] ? live2[1] : "");
    check(all200 && live2[0] && live2[1] && strcmp(live2[0], want_live) == 0 && strcmp(live2[1], want_live_b) == 0,
          "two sessions in turns: each one's live text = its audio streamed alone");
    check(fin2[0] && fin2[1] && want_final_b && strcmp(fin2[0], want_final) == 0 && strcmp(fin2[1], want_final_b) == 0,
          "two sessions in turns: each one's finish = its audio streamed alone");
    check(strcmp(want_live, want_live_b) != 0, "(the two audios give different texts)");
    for (int k = 0; k < 2; k++) {
        free(ids[k]);
        free(live2[k]);
        free(fin2[k]);
    }
    g_n_pool = 0;
    oai_audio_sessions_reset();
    pn_state_free(g_pool[1]);
    free(want_live_b);
    free(want_final_b);
    free(pcm_b);
    free(f_b);
    free(got_wake);
    free(want_wake);
    free(got_live);
    free(want_live);
    free(got_final);
    free(want_final);
    free(id);
    free(pcm);
    free(f);
    oai_audio_sessions_reset();
    pn_state_free(g_st);
    pn_model_free(g_m);
    printf(g_failed ? "test_asr_stream_route_e2e: FAILED\n" : "test_asr_stream_route_e2e: all passed\n");
    return g_failed;
}
