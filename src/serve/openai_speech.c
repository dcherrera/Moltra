/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   openai_speech.c
 * @brief  POST /v1/audio/speech and GET /v1/audio/voices handlers (see openai_speech.h).
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "openai_speech.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "gateway_mode.h"
#include "request_id.h"
#include "usage_record.h"

#define SP_ID_MAX 64
#define SP_ERR_MAX 256
#define SP_SEED_MASK ((1ull << 53) - 1)   /* a drawn seed stays exact as a JSON number */

/* A fresh seed: splitmix64 over the clock, the pid and a counter. */
static uint64_t draw_seed(void)
{
    static uint64_t counter;
    struct timespec ts;
    uint64_t z;

    clock_gettime(CLOCK_REALTIME, &ts);
    z = ((uint64_t)ts.tv_sec * 1000000007ull) ^ (uint64_t)ts.tv_nsec ^ ((uint64_t)getpid() << 32) ^
        (__atomic_add_fetch(&counter, 1, __ATOMIC_RELAXED) * 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return (z ^ (z >> 31)) & SP_SEED_MASK;
}

/* The client side of one request. A stream opens at the first finished chunk, so an early error
 * stays plain HTTP. */
typedef struct {
    int               fd;
    int               mode;      /* PN_SP_STREAM_* */
    pn_audio_fmt      format;
    int               opened, gone, failed;
    pn_audio_encoder *enc;
} sp_stream;

/* X-Sample-Rate / X-Audio-Channels on the response: a streamed body's player starts before any done event. */
static void add_rate_headers(int rate)
{
    char extra[HS_THREAD_HEADERS_MAX], mine[64];
    const char *had = hs_thread_response_headers();

    snprintf(mine, sizeof(mine), "X-Sample-Rate: %d\r\nX-Audio-Channels: 1\r\n", rate);
    const int w = snprintf(extra, sizeof(extra), "%s%s", had, mine);
    if (w > 0 && (size_t)w < sizeof(extra))   /* a header block that does not fit is not sent cut */
        hs_set_thread_response_headers(extra);
}

static int sp_open(sp_stream *s, int rate)
{
    int err = 0;

    if (s->opened || s->gone)
        return s->gone ? -1 : 0;
    add_rate_headers(rate);
    if (!(s->enc = pn_audio_encoder_begin(s->format, 1, rate, NULL, &err))) {
        s->failed = 1;   /* not opened yet: the error goes out as plain HTTP */
        return -1;
    }
    s->opened = 1;
    if ((s->mode == PN_SP_STREAM_AUDIO ? hs_begin_chunked(s->fd, pn_audio_fmt_mime(s->format))
                                       : hs_begin_sse(s->fd)) != 0)
        s->gone = 1;
    return s->gone ? -1 : 0;
}

/* Send the encoded bytes of one piece: a chunk of the body, or a delta event. */
static void sp_send_bytes(sp_stream *s, const pn_bytes *b)
{
    char *ev;

    if (s->gone || b->len == 0)
        return;
    if (s->mode == PN_SP_STREAM_AUDIO) {
        s->gone = hs_send_chunk(s->fd, b->data, b->len) != 0;
        return;
    }
    ev = pn_sp_delta_event(b->data, b->len);
    if (!ev || hs_send_sse_event(s->fd, "speech.audio.delta", ev) != 0)
        s->gone = 1;
    free(ev);
}

static int on_chunk(const float *pcm, size_t n, int rate, const pn_tts_progress *p, void *user)
{
    sp_stream *s = user;
    pn_bytes b = { 0 };
    char *ev;

    if (!s->gone && !hs_client_alive(s->fd))
        s->gone = 1;
    if (s->gone || s->failed || s->mode == PN_SP_STREAM_NONE)
        return s->gone || s->failed;
    if (sp_open(s, rate) != 0)
        return 1;
    if (s->mode == PN_SP_STREAM_SSE) {
        ev = pn_sp_progress_event(p ? p->k + 1 : 0, p ? p->n : 0, "synth");
        if (!ev || hs_send_sse_event(s->fd, "progress", ev) != 0)
            s->gone = 1;
        free(ev);
    }
    if (!s->gone && pn_audio_encoder_push(s->enc, pcm, n, &b) != 0)
        s->failed = 1;
    sp_send_bytes(s, &b);
    pn_bytes_free(&b);
    return s->gone || s->failed;
}

/* An error: a plain HTTP error before the stream opened, else an "event: error" (an audio stream
 * just ends without its last chunk, which a client reads as a broken transfer). */
static void send_error(sp_stream *s, int status, const char *type, const char *code, const char *param,
                       const char *msg)
{
    char *ev;

    if (!s->opened) {
        hs_send_openai_error(s->fd, status, type, code, param, msg);
        return;
    }
    if (s->mode != PN_SP_STREAM_SSE || s->gone)
        return;
    ev = pn_sp_error_event(type, code, msg);
    if (ev)
        hs_send_sse_event(s->fd, "error", ev);
    free(ev);
}

/* Every part of a voice ("a,b" = their mean) is a preset of the model. Sends the 400 and returns
 * -1 when not. */
static int check_voice(int fd, const pn_speech_backend *be, pn_model *model, const char *voice)
{
    char **ids = NULL, part[128], msg[256];
    size_t n = 0;
    int rc = 0;

    if (!voice)
        return 0;
    if (!be->voices || be->voices(model, &ids, &n) != 0) {
        hs_send_openai_error(fd, 500, "server_error", "server_error", NULL, "the voice list is not readable");
        return -1;
    }
    for (const char *p = voice; *p && rc == 0;) {
        size_t len = strcspn(p, ","), i;

        snprintf(part, sizeof(part), "%.*s", (int)(len < sizeof(part) ? len : sizeof(part) - 1), p);
        for (i = 0; i < n && strcmp(ids[i], part) != 0; i++)
            ;
        if (i == n) {
            snprintf(msg, sizeof(msg), "unknown voice '%s' for this model (see GET /v1/audio/voices)", part);
            hs_send_openai_error(fd, 400, "invalid_request_error", "invalid_value", "voice", msg);
            rc = -1;
        }
        p += len + (p[len] == ',');
    }
    for (size_t i = 0; i < n; i++)
        free(ids[i]);
    free(ids);
    return rc;
}

/* The whole file in one response, with the length and timing headers. */
static int send_whole(sp_stream *s, const pn_tts_result *r, const pn_sp_summary *sum)
{
    pn_bytes b = { 0 };
    char extra[HS_THREAD_HEADERS_MAX], mine[96];
    const char *had = hs_thread_response_headers();

    if (pn_audio_encode(r->pcm, r->n, 1, r->rate, s->format, NULL, &b) != 0) {
        pn_bytes_free(&b);
        return -1;
    }
    add_rate_headers(r->rate);
    had = hs_thread_response_headers();
    snprintf(mine, sizeof(mine), "X-Audio-Duration: %.3f\r\nX-Synth-Seconds: %.3f\r\nX-Seed: %llu\r\n",
             sum->duration_s, sum->synth_s, (unsigned long long)sum->seed);
    const int w = snprintf(extra, sizeof(extra), "%s%s", had, mine);
    if (w > 0 && (size_t)w < sizeof(extra))   /* a header block that does not fit is not sent cut */
        hs_set_thread_response_headers(extra);
    hs_send_body(s->fd, 200, pn_audio_fmt_mime(s->format), (const char *)b.data, b.len);
    pn_bytes_free(&b);
    return 0;
}

/* The end of a stream: the encoder's tail, then the zero chunk or the done event. */
static void finish_stream(sp_stream *s, const pn_tts_result *r, const pn_sp_summary *sum)
{
    pn_bytes b = { 0 };
    char *ev;

    if (!s->opened && sp_open(s, r->rate) != 0)
        return;
    if (pn_audio_encoder_end(s->enc, &b) != 0)
        s->failed = 1;
    s->enc = NULL;
    sp_send_bytes(s, &b);
    pn_bytes_free(&b);
    if (s->gone || s->failed)
        return;
    if (s->mode == PN_SP_STREAM_AUDIO) {
        hs_end_chunked(s->fd);
        return;
    }
    ev = pn_sp_done_event(sum);
    if (ev)
        hs_send_sse_event(s->fd, "done", ev);
    free(ev);
}

const char *oai_speech_answer(int client_fd, const oai_speech_target *target, const pn_sp_request *sreq,
                              pn_sp_summary *sum)
{
    const pn_speech_backend *be = oai_speech_backend();
    sp_stream s = { client_fd, sreq->stream, sreq->format, 0, 0, 0, NULL };
    pn_tts_result r;
    pn_tts_opts o;
    char err[SP_ERR_MAX] = "";
    const char *finish = "stop";
    int rc;

    memset(sum, 0, sizeof(*sum));
    memset(&r, 0, sizeof(r));
    if (!oai_speech_model_speaks(target->model) || !be->synthesize) {
        hs_send_openai_error(client_fd, 400, "invalid_request_error", "model_not_supported", "model",
                             "this model does not speak");
        return "error";
    }
    if (sreq->voice_data && !(be->clones && be->clones(target->model))) {
        hs_send_openai_error(client_fd, 400, "invalid_request_error", "invalid_value", "voice_data",
                             "this model has preset voices only (see GET /v1/audio/voices)");
        return "error";
    }
    if (check_voice(client_fd, be, target->model, sreq->voice) != 0)
        return "error";
    o = (pn_tts_opts){ .voice = sreq->voice, .voice_data = sreq->voice_data, .voice_len = sreq->voice_len,
                       .speed = (float)sreq->speed, .exaggeration = (float)sreq->exaggeration,
                       .cfg_weight = (float)sreq->cfg_weight, .temperature = (float)sreq->temperature,
                       .seed = sreq->has_seed ? sreq->seed : draw_seed(),
                       .pause_sentence_ms = sreq->pause_sentence_ms, .pause_paragraph_ms = sreq->pause_paragraph_ms,
                       .normalize_text = sreq->normalize, .lang = sreq->lang, .low_latency = sreq->low_latency };
    /* a model that runs several requests admits and interleaves them itself; else one at a time here */
    int whole = !be->sessions || be->sessions(target->model, target->sessions > 0 ? target->sessions : 1) <= 1;
    if (whole)
        pthread_mutex_lock(target->lock);
    rc = be->synthesize(target->model, sreq->input, &o, on_chunk, &s, &r, err, sizeof(err));
    if (whole)
        pthread_mutex_unlock(target->lock);
    *sum = (pn_sp_summary){ sreq->format, r.rate, r.rate > 0 ? (double)r.n / r.rate : 0.0, r.chunks,
                            r.oov_words, r.retries, sreq->input_chars, o.seed, r.synth_s };
    if (rc == 1 || s.gone) {
        finish = "cancelled";
    } else if (rc != 0 || s.failed) {
        send_error(&s, 500, "server_error", "server_error", NULL,
                   rc != 0 && err[0] ? err : "speech synthesis failed");
        finish = "error";
    } else if (s.mode == PN_SP_STREAM_NONE) {
        if (send_whole(&s, &r, sum) != 0) {
            send_error(&s, 500, "server_error", "server_error", NULL, "audio encoding failed");
            finish = "error";
        }
    } else {
        finish_stream(&s, &r, sum);
        finish = s.gone ? "cancelled" : s.failed ? "error" : "stop";
    }
    if (s.enc)
        pn_audio_encoder_abort(s.enc);
    if (be->result_free)
        be->result_free(&r);
    return finish;
}

mr_entry *oai_speech_route(int client_fd, mr_registry *reg, const char *name)
{
    mr_entry *entry = name && name[0] ? mr_acquire(reg, name) : mr_acquire(reg, NULL);

    if (!entry && name && name[0] && !pn_gateway_enabled() && mr_count(reg) == 1)
        entry = mr_acquire(reg, NULL);
    if (entry)
        return entry;
    if (mr_count(reg) == 0)
        hs_send_openai_error(client_fd, 503, "server_error", "no_models_loaded", NULL,
                             "no model is currently loaded");
    else
        hs_send_openai_error(client_fd, 404, "invalid_request_error", "model_not_found", "model",
                             "the requested model is not loaded (see GET /v1/models)");
    return NULL;
}

void oai_handle_speech(int client_fd, mr_registry *reg, const hs_request *req)
{
    char id[SP_ID_MAX];
    const char *tenant = pn_gateway_enabled() ? pn_gateway_thread_tenant() : NULL, *finish;
    pn_usage_counts usage = { 0 };
    pn_sp_request sreq;
    pn_sp_refusal why;
    pn_sp_summary sum;
    mr_entry *entry;

    pn_request_id_new("sp-", id, sizeof(id));
    if (pn_sp_request_parse(req->body, &sreq, &why) != 0) {
        hs_send_openai_error(client_fd, why.status, "invalid_request_error", why.code, why.param, why.message);
        pn_usage_line_log(id, tenant, NULL, &usage, "error");
        return;
    }
    if (!(entry = oai_speech_route(client_fd, reg, sreq.model))) {
        pn_usage_line_log(id, tenant, sreq.model, &usage, "error");
        pn_sp_request_free(&sreq);
        return;
    }
    oai_speech_target target = { entry->name, entry->model, &entry->gen_lock, entry->max_sessions };
    finish = oai_speech_answer(client_fd, &target, &sreq, &sum);
    usage.prompt = (int)sum.input_chars;   /* speech meters characters in, chunks out */
    usage.completion = sum.chunks;
    usage.choices = strcmp(finish, "stop") == 0;
    pn_usage_line_log(id, tenant, entry->name, &usage, finish);
    mr_release(reg, entry);
    pn_sp_request_free(&sreq);
}

/* Query parameter key of path ("...?a=1&model=x"), %XX and '+' decoded; "" when absent. */
static void query_param(const char *path, const char *key, char *out, size_t cap)
{
    const char *q = strchr(path, '?');
    size_t klen = strlen(key), o = 0;

    out[0] = '\0';
    for (const char *p = q ? q + 1 : NULL; p && *p; p += strcspn(p, "&"), p += *p == '&') {
        if (strncmp(p, key, klen) != 0 || p[klen] != '=')
            continue;
        for (p += klen + 1; *p && *p != '&' && o + 1 < cap; p++) {
            if (*p == '%' && isxdigit((unsigned char)p[1]) && isxdigit((unsigned char)p[2])) {
                char hex[3] = { p[1], p[2], 0 };
                out[o++] = (char)strtol(hex, NULL, 16);
                p += 2;
            } else {
                out[o++] = *p == '+' ? ' ' : *p;
            }
        }
        out[o] = '\0';
        return;
    }
}

void oai_handle_voices(int client_fd, mr_registry *reg, const hs_request *req)
{
    const pn_speech_backend *be = oai_speech_backend();
    char name[256], **ids = NULL, *body;
    size_t n = 0;
    mr_entry *entry;

    query_param(req->path, "model", name, sizeof(name));
    if (!(entry = oai_speech_route(client_fd, reg, name)))
        return;
    if (!oai_speech_model_speaks(entry->model) || !be->voices) {
        hs_send_openai_error(client_fd, 400, "invalid_request_error", "model_not_supported", "model",
                             "this model does not speak");
    } else if (be->voices(entry->model, &ids, &n) != 0 || !(body = pn_sp_voices_body(entry->name, ids, n))) {
        hs_send_openai_error(client_fd, 500, "server_error", "server_error", NULL, "the voice list is not readable");
    } else {
        hs_send_json(client_fd, 200, body);
        free(body);
    }
    for (size_t i = 0; i < n; i++)
        free(ids[i]);
    free(ids);
    mr_release(reg, entry);
}
