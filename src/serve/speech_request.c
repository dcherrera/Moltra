/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   speech_request.c
 * @brief  POST /v1/audio/speech request parsing and the reply pieces (see speech_request.h).
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "speech_request.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../include/moltra.h"
#include "base64.h"
#include "json_writer.h"

static int refuse(pn_sp_refusal *why, int status, const char *code, const char *param, const char *message)
{
    why->status = status;
    why->code = code;
    why->param = param;
    why->message = message;
    return -1;
}

/* The field's value, or NULL when absent or JSON null. */
static const jr_value *field(const jr_value *root, const char *key)
{
    const jr_value *v = jr_object_get(root, key);
    return v && jr_kind(v) != JR_NULL ? v : NULL;
}

static int string_field(const jr_value *root, const char *key, const char **out, pn_sp_refusal *why,
                        const char *message)
{
    const jr_value *v = field(root, key);

    if (!v)
        return 0;
    if (jr_kind(v) != JR_STRING)
        return refuse(why, 400, "invalid_type", key, message);
    *out = jr_as_string(v);
    return 0;
}

/* A number in [lo, hi]; *out untouched when absent. */
static int number_field(const jr_value *root, const char *key, double lo, double hi, double *out,
                        pn_sp_refusal *why, const char *message)
{
    const jr_value *v = field(root, key);
    double d;

    if (!v)
        return 0;
    d = jr_as_number(v, 0.0);   /* the kind check below decides a non-number */
    if (jr_kind(v) != JR_NUMBER || !(d >= lo && d <= hi))
        return refuse(why, 400, "invalid_value", key, message);
    *out = d;
    return 0;
}

static int int_field(const jr_value *root, const char *key, int lo, int hi, int *out, pn_sp_refusal *why,
                     const char *message)
{
    double d = *out;

    if (number_field(root, key, lo, hi, &d, why, message) != 0)
        return -1;
    if (d != floor(d))
        return refuse(why, 400, "invalid_value", key, message);
    *out = (int)d;
    return 0;
}

static size_t utf8_chars(const char *s)
{
    size_t n = 0;

    for (; *s; s++)
        n += ((unsigned char)*s & 0xC0) != 0x80;
    return n;
}

static int parse_text(const jr_value *root, pn_sp_request *req, pn_sp_refusal *why)
{
    const jr_value *v;

    if (string_field(root, "model", &req->model, why, "'model' must be a string") != 0)
        return -1;
    if (!field(root, "input"))
        return refuse(why, 400, "missing_required_parameter", "input", "'input' is required");
    if (string_field(root, "input", &req->input, why, "'input' must be a string") != 0)
        return -1;
    req->input_chars = utf8_chars(req->input);
    if (req->input_chars == 0)
        return refuse(why, 400, "invalid_value", "input", "'input' must not be empty");
    if (req->input_chars > PN_SP_INPUT_MAX_CHARS)
        return refuse(why, 413, "input_too_long", "input",
                      "'input' is over 100000 characters: split the text into several requests");
    if (string_field(root, "voice", &req->voice, why, "'voice' must be a string") != 0 ||
        string_field(root, "lang", &req->lang, why, "'lang' must be a string") != 0)
        return -1;
    if (req->voice && !req->voice[0])
        req->voice = NULL;
    if (req->lang && strcmp(req->lang, "en-us") != 0 && strcmp(req->lang, "en-gb") != 0)
        return refuse(why, 400, "invalid_value", "lang", "'lang' must be \"en-us\" or \"en-gb\"");
    if ((v = field(root, "voice_data")) != NULL) {
        if (jr_kind(v) != JR_STRING || !(req->voice_data = pn_base64_decode(jr_as_string(v), &req->voice_len)) ||
            req->voice_len == 0)
            return refuse(why, 400, "invalid_value", "voice_data", "'voice_data' must be a base64 voice file");
        if (req->voice_len > PN_SP_VOICE_MAX_BYTES)
            return refuse(why, 413, "voice_data_too_large", "voice_data", "'voice_data' is over 1 MiB");
    }
    return 0;
}

static int parse_output(const jr_value *root, pn_sp_request *req, pn_sp_refusal *why)
{
    const char *fmt = NULL, *sf = NULL;
    const jr_value *st = field(root, "stream");
    int rc;

    if (string_field(root, "response_format", &fmt, why, "'response_format' must be a string") != 0 ||
        string_field(root, "stream_format", &sf, why, "'stream_format' must be a string") != 0)
        return -1;
    if (fmt && (rc = pn_audio_fmt_parse(fmt, &req->format)) != 0)
        return rc == PN_AUDIO_ERR_UNSUPPORTED
                   ? refuse(why, 400, "unsupported_format", "response_format",
                            "this server does not encode opus or aac: use mp3, wav, flac or pcm")
                   : refuse(why, 400, "invalid_value", "response_format",
                            "'response_format' must be mp3, wav, flac or pcm");
    if (sf && strcmp(sf, "audio") == 0)
        req->stream = PN_SP_STREAM_AUDIO;
    else if (sf && strcmp(sf, "sse") == 0)
        req->stream = PN_SP_STREAM_SSE;
    else if (sf)
        return refuse(why, 400, "invalid_value", "stream_format", "'stream_format' must be \"audio\" or \"sse\"");
    if (st) {
        if (jr_kind(st) != JR_BOOL)
            return refuse(why, 400, "invalid_type", "stream", "'stream' must be true or false");
        if (jr_as_bool(st, false)) {
            if (req->stream == PN_SP_STREAM_AUDIO)
                return refuse(why, 400, "invalid_value", "stream",
                              "'stream' true is the sse stream: drop it or use stream_format \"sse\"");
            req->stream = PN_SP_STREAM_SSE;
        }
    }
    return 0;
}

static int parse_numbers(const jr_value *root, pn_sp_request *req, pn_sp_refusal *why)
{
    const jr_value *seed = field(root, "seed"), *norm = field(root, "normalize"), *fast = field(root, "low_latency");
    double d;

    if (number_field(root, "speed", 0.5, 2.0, &req->speed, why, "'speed' must be a number from 0.5 to 2.0") != 0 ||
        number_field(root, "exaggeration", 0.0, 2.0, &req->exaggeration, why,
                     "'exaggeration' must be a number from 0 to 2") != 0 ||
        number_field(root, "cfg_weight", 0.0, 1.0, &req->cfg_weight, why,
                     "'cfg_weight' must be a number from 0 to 1") != 0 ||
        number_field(root, "temperature", 0.05, 5.0, &req->temperature, why,
                     "'temperature' must be a number from 0.05 to 5") != 0 ||
        int_field(root, "pause_sentence_ms", -1, PN_SP_PAUSE_MAX_MS, &req->pause_sentence_ms, why,
                  "'pause_sentence_ms' must be an integer from -1 (none) to 10000") != 0 ||
        int_field(root, "pause_paragraph_ms", -1, PN_SP_PAUSE_MAX_MS, &req->pause_paragraph_ms, why,
                  "'pause_paragraph_ms' must be an integer from -1 (none) to 10000") != 0)
        return -1;
    if (seed) {
        d = jr_as_number(seed, -1.0);
        if (jr_kind(seed) != JR_NUMBER || d != floor(d) || d < 0 || d > 9007199254740991.0)
            return refuse(why, 400, "invalid_value", "seed", "'seed' must be an integer from 0 to 2^53 - 1");
        req->has_seed = true;
        req->seed = (uint64_t)d;
    }
    if (norm) {
        if (jr_kind(norm) != JR_BOOL)
            return refuse(why, 400, "invalid_type", "normalize", "'normalize' must be true or false");
        req->normalize = jr_as_bool(norm, false) ? PN_TTS_NORM_ON : PN_TTS_NORM_OFF;
    }
    if (fast) {
        if (jr_kind(fast) != JR_BOOL)
            return refuse(why, 400, "invalid_type", "low_latency", "'low_latency' must be true or false");
        req->low_latency = jr_as_bool(fast, false);
    }
    return 0;
}

int pn_sp_request_parse(const char *body, pn_sp_request *req, pn_sp_refusal *why)
{
    memset(req, 0, sizeof(*req));
    req->format = PN_AUDIO_MP3;
    req->root = body ? jr_parse(body) : NULL;
    if (!req->root || jr_kind(req->root) != JR_OBJECT) {
        pn_sp_request_free(req);
        return refuse(why, 400, "invalid_json", NULL, "the body is not a JSON object");
    }
    if (parse_text(req->root, req, why) != 0 || parse_output(req->root, req, why) != 0 ||
        parse_numbers(req->root, req, why) != 0) {
        pn_sp_request_free(req);
        return -1;
    }
    return 0;
}

void pn_sp_request_free(pn_sp_request *req)
{
    if (!req)
        return;
    jr_free(req->root);
    free(req->voice_data);
    req->root = NULL;
    req->voice_data = NULL;
}

static char *jw_take(json_writer *jw)
{
    if (jw->oom) {
        jw_free(jw);
        return NULL;
    }
    return jw->data;   /* ownership passes to the caller */
}

char *pn_sp_progress_event(int step, int of, const char *stage)
{
    json_writer jw;

    if (!jw_init(&jw))
        return NULL;
    jw_printf(&jw, "{\"step\":%d,\"of\":%d,\"stage\":", step, of);
    jw_string(&jw, stage ? stage : "");
    jw_raw(&jw, "}");
    return jw_take(&jw);
}

char *pn_sp_delta_event(const uint8_t *bytes, size_t n)
{
    json_writer jw;
    char *b64 = pn_base64_encode(bytes, n);

    if (!b64 || !jw_init(&jw)) {
        free(b64);
        return NULL;
    }
    jw_raw(&jw, "{\"type\":\"speech.audio.delta\",\"audio\":\"");
    jw_raw(&jw, b64);   /* base64 needs no escaping */
    jw_raw(&jw, "\"}");
    free(b64);
    return jw_take(&jw);
}

char *pn_sp_done_event(const pn_sp_summary *s)
{
    json_writer jw;

    if (!jw_init(&jw))
        return NULL;
    jw_printf(&jw,
              "{\"type\":\"speech.audio.done\",\"format\":\"%s\",\"sample_rate\":%d,\"duration_s\":%.3f,"
              "\"chunks\":%d,\"seed\":%llu,\"usage\":{\"input_characters\":%zu,\"audio_seconds\":%.3f,"
              "\"chunks\":%d,\"oov_words\":%d,\"synth_seconds\":%.3f}}",
              pn_audio_fmt_name(s->format), s->rate, s->duration_s, s->chunks, (unsigned long long)s->seed,
              s->input_chars, s->duration_s, s->chunks, s->oov_words, s->synth_s);
    return jw_take(&jw);
}

char *pn_sp_error_event(const char *type, const char *code, const char *message)
{
    json_writer jw;

    if (!jw_init(&jw))
        return NULL;
    jw_raw(&jw, "{\"error\":{\"message\":");
    jw_string(&jw, message ? message : "");
    jw_raw(&jw, ",\"type\":");
    jw_string(&jw, type ? type : "server_error");
    jw_raw(&jw, ",\"code\":");
    jw_string(&jw, code ? code : "server_error");
    jw_raw(&jw, "}}");
    return jw_take(&jw);
}

/* Kokoro's id prefix: language letter, gender letter ("af_heart" = American English, female). */
static const char *voice_language(char c)
{
    static const char *const langs[] = { "a", "en-us", "b", "en-gb", "e", "es", "f", "fr", "h", "hi",
                                         "i", "it", "j", "ja", "p", "pt-br", "z", "zh" };

    for (size_t i = 0; i < sizeof(langs) / sizeof(langs[0]); i += 2)
        if (langs[i][0] == c)
            return langs[i + 1];
    return "unknown";
}

char *pn_sp_voices_body(const char *model, char *const *ids, size_t n)
{
    json_writer jw;

    if (!jw_init(&jw))
        return NULL;
    jw_raw(&jw, "{\"object\":\"list\",\"model\":");
    jw_string(&jw, model ? model : "");
    jw_raw(&jw, ",\"data\":[");
    for (size_t i = 0; i < n; i++) {
        const char *id = ids[i], *us = strchr(id, '_');
        int kokoro = us && us - id == 2 && (id[1] == 'f' || id[1] == 'm');
        char name[64];

        snprintf(name, sizeof(name), "%s", kokoro ? us + 1 : id);
        name[0] = (char)toupper((unsigned char)name[0]);
        jw_raw(&jw, i ? ",{\"id\":" : "{\"id\":");
        jw_string(&jw, id);
        jw_raw(&jw, ",\"name\":");
        jw_string(&jw, name);
        jw_raw(&jw, ",\"language\":");
        jw_string(&jw, kokoro ? voice_language(id[0]) : "unknown");
        jw_raw(&jw, ",\"gender\":");
        jw_string(&jw, kokoro ? (id[1] == 'f' ? "female" : "male") : "unknown");
        jw_raw(&jw, "}");
    }
    jw_raw(&jw, "]}");
    return jw_take(&jw);
}
