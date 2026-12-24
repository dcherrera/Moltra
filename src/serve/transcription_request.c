/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   transcription_request.c
 * @brief  POST /v1/audio/transcriptions request and response bodies (transcription_request.h).
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "transcription_request.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "json_writer.h"

/* The model's 30 languages and their ISO codes (639-1 where one exists). */
static const struct { const char *code, *name; } k_languages[] = {
    { "zh", "Chinese" },    { "en", "English" },   { "yue", "Cantonese" }, { "ar", "Arabic" },
    { "de", "German" },     { "fr", "French" },    { "es", "Spanish" },    { "pt", "Portuguese" },
    { "id", "Indonesian" }, { "it", "Italian" },   { "ko", "Korean" },     { "ru", "Russian" },
    { "th", "Thai" },       { "vi", "Vietnamese" }, { "ja", "Japanese" },  { "tr", "Turkish" },
    { "hi", "Hindi" },      { "ms", "Malay" },     { "nl", "Dutch" },      { "sv", "Swedish" },
    { "da", "Danish" },     { "fi", "Finnish" },   { "pl", "Polish" },     { "cs", "Czech" },
    { "tl", "Filipino" },   { "fa", "Persian" },   { "el", "Greek" },      { "ro", "Romanian" },
    { "hu", "Hungarian" },  { "mk", "Macedonian" },
};
#define N_LANGUAGES (sizeof k_languages / sizeof k_languages[0])

const char *pn_tx_language_name(const char *s)
{
    if (!s || !*s)
        return NULL;
    if (strcasecmp(s, "fil") == 0)
        return "Filipino";
    for (size_t i = 0; i < N_LANGUAGES; i++)
        if (strcasecmp(s, k_languages[i].code) == 0 || strcasecmp(s, k_languages[i].name) == 0)
            return k_languages[i].name;
    return NULL;
}

void pn_tx_language_lower(const char *name, char *out, size_t cap)
{
    size_t i = 0;
    for (; name && name[i] && i + 1 < cap; i++)
        out[i] = (char)tolower((unsigned char)name[i]);
    if (cap)
        out[i] = '\0';
}

static int refuse(pn_tx_refusal *why, int status, const char *code, const char *param,
                  const char *message)
{
    why->status = status;
    why->code = code;
    why->param = param;
    why->message = message;
    return -1;
}

/* A text field copied into out (NUL-terminated). Returns 0, or -1 when it does not fit. */
static int copy_field(const pn_mp_part *p, char *out, size_t cap)
{
    if (!p) {
        out[0] = '\0';
        return 0;
    }
    if (p->data.len >= cap)
        return -1;
    memcpy(out, p->data.ptr, p->data.len);
    out[p->data.len] = '\0';
    return 0;
}

static int parse_format(const pn_mp_part *p, pn_tx_request *req, pn_tx_refusal *why)
{
    req->format = PN_TX_FORMAT_JSON;
    if (!p || pn_mp_span_is(p->data, "json"))
        return 0;
    if (pn_mp_span_is(p->data, "text"))
        req->format = PN_TX_FORMAT_TEXT;
    else if (pn_mp_span_is(p->data, "verbose_json"))
        req->format = PN_TX_FORMAT_VERBOSE_JSON;
    else if (pn_mp_span_is(p->data, "srt") || pn_mp_span_is(p->data, "vtt"))
        return refuse(why, 400, "unsupported_value", "response_format",
                      "srt and vtt need timestamps, which this server does not produce; "
                      "use json, text or verbose_json");
    else
        return refuse(why, 400, "invalid_value", "response_format",
                      "response_format must be json, text or verbose_json");
    return 0;
}

static int parse_options(const pn_mp_form *form, pn_tx_request *req, pn_tx_refusal *why)
{
    char buf[64];
    const pn_mp_part *t = pn_mp_find(form, "temperature");
    if (t) {
        char *end = NULL;
        if (copy_field(t, buf, sizeof buf) != 0)
            return refuse(why, 400, "invalid_value", "temperature", "temperature must be a number");
        double v = strtod(buf, &end);
        if (end == buf || *end != '\0')
            return refuse(why, 400, "invalid_value", "temperature", "temperature must be a number");
        if (v != 0.0)
            return refuse(why, 400, "unsupported_value", "temperature",
                          "only temperature 0 is supported: decoding is greedy");
    }
    const pn_mp_part *s = pn_mp_find(form, "stream");
    req->stream = false;
    if (s) {
        if (pn_mp_span_is(s->data, "true") || pn_mp_span_is(s->data, "1"))
            req->stream = true;
        else if (!pn_mp_span_is(s->data, "false") && !pn_mp_span_is(s->data, "0"))
            return refuse(why, 400, "invalid_value", "stream", "stream must be true or false");
    }
    if (pn_mp_find(form, "timestamp_granularities[]") || pn_mp_find(form, "timestamp_granularities"))
        return refuse(why, 400, "unsupported_parameter", "timestamp_granularities",
                      "timestamps are not supported");
    return 0;
}

int pn_tx_request_parse(const pn_mp_form *form, size_t max_file_bytes, pn_tx_request *req,
                        pn_tx_refusal *why)
{
    memset(req, 0, sizeof *req);
    const pn_mp_part *file = pn_mp_find(form, "file");
    if (!file || !file->filename.ptr)
        return refuse(why, 400, "missing_required_parameter", "file",
                      "a 'file' part with the audio is required");
    if (file->data.len == 0)
        return refuse(why, 400, "invalid_value", "file", "the audio file is empty");
    if (file->data.len > max_file_bytes)
        return refuse(why, 413, "file_too_large", "file", "the audio file exceeds the size limit");
    req->file = file->data;
    if (copy_field(pn_mp_find(form, "model"), req->model, sizeof req->model) != 0)
        return refuse(why, 400, "invalid_value", "model", "model name too long");
    if (copy_field(pn_mp_find(form, "prompt"), req->prompt, sizeof req->prompt) != 0)
        return refuse(why, 400, "invalid_value", "prompt", "prompt too long");
    const pn_mp_part *lang = pn_mp_find(form, "language");
    if (lang && lang->data.len > 0) {
        char buf[32];
        if (copy_field(lang, buf, sizeof buf) != 0 || !(req->language = pn_tx_language_name(buf)))
            return refuse(why, 400, "unsupported_value", "language",
                          "this model does not support that language");
    }
    if (parse_format(pn_mp_find(form, "response_format"), req, why) != 0)
        return -1;
    return parse_options(form, req, why);
}

/* The writer's buffer (ownership to the caller), or NULL after an allocation failure. */
static char *writer_result(json_writer *jw)
{
    if (jw->oom) {
        jw_free(jw);
        return NULL;
    }
    return jw->data;
}

static void write_usage(json_writer *jw, const pn_tx_output *out)
{
    jw_printf(jw, "\"usage\":{\"type\":\"duration\",\"seconds\":%.3f,\"output_tokens\":%d}",
              out->audio_s, out->n_tokens);
}

char *pn_tx_response_body(const pn_tx_request *req, const pn_tx_output *out,
                          const char **content_type)
{
    if (req->format == PN_TX_FORMAT_TEXT) {
        *content_type = "text/plain; charset=utf-8";
        size_t n = strlen(out->text);
        char *body = malloc(n + 2);
        if (body) {
            memcpy(body, out->text, n);
            body[n] = '\n';
            body[n + 1] = '\0';
        }
        return body;
    }
    *content_type = "application/json";
    json_writer jw;
    if (!jw_init(&jw))
        return NULL;
    jw_raw(&jw, "{");
    if (req->format == PN_TX_FORMAT_VERBOSE_JSON) {
        char lower[32];
        pn_tx_language_lower(out->language, lower, sizeof lower);
        jw_raw(&jw, "\"task\":\"transcribe\",\"language\":");
        jw_string(&jw, lower);
        jw_printf(&jw, ",\"duration\":%.3f,", out->audio_s);
    }
    jw_raw(&jw, "\"text\":");
    jw_string(&jw, out->text);
    jw_raw(&jw, ",");
    write_usage(&jw, out);
    jw_raw(&jw, "}");
    return writer_result(&jw);
}

char *pn_tx_delta_event(const char *piece)
{
    json_writer jw;
    if (!jw_init(&jw))
        return NULL;
    jw_raw(&jw, "{\"type\":\"transcript.text.delta\",\"delta\":");
    jw_string(&jw, piece);
    jw_raw(&jw, "}");
    return writer_result(&jw);
}

char *pn_tx_done_event(const pn_tx_output *out)
{
    json_writer jw;
    if (!jw_init(&jw))
        return NULL;
    jw_raw(&jw, "{\"type\":\"transcript.text.done\",\"text\":");
    jw_string(&jw, out->text);
    jw_raw(&jw, ",");
    write_usage(&jw, out);
    jw_raw(&jw, "}");
    return writer_result(&jw);
}
