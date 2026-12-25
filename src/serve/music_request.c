/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   music_request.c
 * @brief  Parse a POST /v1/audio/generations request; write its response bodies and SSE
 *         events (see music_request.h).
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "music_request.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "base64.h"
#include "json_writer.h"

/* The model's language list ("unknown" = let the model decide). */
static const char *const k_languages[] = {
    "ar", "az", "bg", "bn", "ca", "cs", "da", "de", "el", "en", "es", "fa", "fi",
    "fr", "he", "hi", "hr", "ht", "hu", "id", "is", "it", "ja", "ko", "la", "lt",
    "ms", "ne", "nl", "no", "pa", "pl", "pt", "ro", "ru", "sa", "sk", "sr", "sv",
    "sw", "ta", "te", "th", "tl", "tr", "uk", "ur", "vi", "yue", "zh", "unknown",
};

static int refuse(pn_mu_refusal *why, int status, const char *code, const char *param,
                  const char *message)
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

/* An integer field in [lo, hi]; *out untouched when absent. */
static int int_field(const jr_value *root, const char *key, int lo, int hi, int *out,
                     pn_mu_refusal *why, const char *message)
{
    const jr_value *v = field(root, key);
    if (!v)
        return 0;
    double d = jr_as_number(v, -1.0);
    if (jr_kind(v) != JR_NUMBER || d != floor(d) || d < lo || d > hi)
        return refuse(why, 400, "invalid_value", key, message);
    *out = (int)d;
    return 0;
}

static int string_field(const jr_value *root, const char *key, size_t max_bytes,
                        const char **out, pn_mu_refusal *why, const char *message)
{
    const jr_value *v = field(root, key);
    if (!v)
        return 0;
    const char *s = jr_kind(v) == JR_STRING ? jr_as_string(v) : NULL;
    if (!s || strlen(s) > max_bytes)
        return refuse(why, 400, "invalid_value", key, message);
    *out = s;
    return 0;
}

static int bool_field(const jr_value *root, const char *key, bool *out, pn_mu_refusal *why,
                      const char *message)
{
    const jr_value *v = field(root, key);
    if (!v)
        return 0;
    if (jr_kind(v) != JR_BOOL)
        return refuse(why, 400, "invalid_type", key, message);
    *out = jr_as_bool(v, *out);
    return 0;
}

/* "<A-G>[#|b|♯|♭] major|minor", the model's key-scale vocabulary. */
static bool valid_key(const char *s)
{
    if (!s || s[0] < 'A' || s[0] > 'G')
        return false;
    s++;
    if (*s == '#' || *s == 'b')
        s++;
    else if (strncmp(s, "\xE2\x99\xAF", 3) == 0 || strncmp(s, "\xE2\x99\xAD", 3) == 0)
        s += 3;
    return strcmp(s, " major") == 0 || strcmp(s, " minor") == 0;
}

static bool valid_language(const char *s)
{
    for (size_t i = 0; i < sizeof k_languages / sizeof k_languages[0]; i++)
        if (strcmp(s, k_languages[i]) == 0)
            return true;
    return false;
}

static int parse_text(const jr_value *root, pn_mu_request *req, pn_mu_refusal *why)
{
    const jr_value *model = field(root, "model");
    if (model) {
        if (jr_kind(model) != JR_STRING)
            return refuse(why, 400, "invalid_type", "model", "'model' must be a string");
        req->model = jr_as_string(model);
    }
    if (!field(root, "prompt"))
        return refuse(why, 400, "missing_required_parameter", "prompt", "'prompt' is required");
    if (string_field(root, "prompt", PN_MU_PROMPT_MAX_BYTES, &req->prompt, why,
                     "'prompt' must be a string of at most 8192 bytes") != 0)
        return -1;
    if (!req->prompt[0])
        return refuse(why, 400, "invalid_value", "prompt", "'prompt' must not be empty");
    req->lyrics = "";
    if (string_field(root, "lyrics", PN_MU_LYRICS_MAX_BYTES, &req->lyrics, why,
                     "'lyrics' must be a string of at most 65536 bytes") != 0)
        return -1;
    if (string_field(root, "key", 32, &req->key, why, "'key' must be a string") != 0)
        return -1;
    if (req->key && !valid_key(req->key))
        return refuse(why, 400, "invalid_value", "key",
                      "'key' must be a note A-G, an optional # or b, then major or minor "
                      "(e.g. \"F# minor\")");
    if (string_field(root, "language", 16, &req->language, why,
                     "'language' must be a language code") != 0)
        return -1;
    if (req->language && !valid_language(req->language))
        return refuse(why, 400, "invalid_value", "language",
                      "'language' must be one of the model's language codes (e.g. \"en\", "
                      "\"zh\", \"ja\") or \"unknown\"");
    return 0;
}

static int parse_numbers(const jr_value *root, pn_mu_request *req, pn_mu_refusal *why)
{
    const jr_value *dur = field(root, "duration");
    if (dur) {
        double d = jr_as_number(dur, -1.0);
        if (jr_kind(dur) != JR_NUMBER || !(d >= PN_MU_DURATION_MIN && d <= PN_MU_DURATION_MAX))
            return refuse(why, 400, "invalid_value", "duration",
                          "'duration' must be between 10 and 600 seconds");
        req->duration_s = d;
    }
    if (int_field(root, "bpm", PN_MU_BPM_MIN, PN_MU_BPM_MAX, &req->bpm, why,
                  "'bpm' must be an integer from 30 to 300") != 0)
        return -1;
    if (int_field(root, "time_signature", 2, 6, &req->time_sig, why,
                  "'time_signature' must be 2, 3, 4 or 6") != 0)
        return -1;
    if (req->time_sig == 5)
        return refuse(why, 400, "invalid_value", "time_signature",
                      "'time_signature' must be 2, 3, 4 or 6");
    const jr_value *seed = field(root, "seed");
    if (seed) {
        double d = jr_as_number(seed, -1.0);
        if (jr_kind(seed) != JR_NUMBER || d != floor(d) || d < 0 || d > PN_MU_SEED_MAX)
            return refuse(why, 400, "invalid_value", "seed",
                          "'seed' must be an integer from 0 to 2^53 - 1");
        req->has_seed = true;
        req->seed = (uint64_t)d;
    }
    if (int_field(root, "n", 1, PN_MU_N_MAX, &req->n, why,
                  "'n' must be an integer from 1 to 4") != 0 ||
        int_field(root, "steps", 1, PN_MU_STEPS_MAX, &req->steps, why,
                  "'steps' must be an integer from 1 to 20") != 0)
        return -1;
    int shift = 0;
    if (int_field(root, "shift", 1, 3, &shift, why, "'shift' must be 1, 2 or 3") != 0)
        return -1;
    req->shift = shift;
    return 0;
}

static int parse_output(const jr_value *root, pn_mu_request *req, pn_mu_refusal *why)
{
    const char *fmt = NULL, *output = NULL;
    if (string_field(root, "response_format", 8, &fmt, why,
                     "'response_format' must be \"flac\", \"wav\" or \"mp3\"") != 0)
        return -1;
    if (fmt) {
        if (strcmp(fmt, "flac") == 0)
            req->format = PN_MU_FMT_FLAC;
        else if (strcmp(fmt, "wav") == 0)
            req->format = PN_MU_FMT_WAV;
        else if (strcmp(fmt, "mp3") == 0)
            req->format = PN_MU_FMT_MP3;
        else
            return refuse(why, 400, "invalid_value", "response_format",
                          "'response_format' must be \"flac\", \"wav\" or \"mp3\"");
    }
    if (string_field(root, "output", 8, &output, why,
                     "'output' must be \"json\" or \"binary\"") != 0)
        return -1;
    if (output && strcmp(output, "binary") == 0)
        req->binary = true;
    else if (output && strcmp(output, "json") != 0)
        return refuse(why, 400, "invalid_value", "output", "'output' must be \"json\" or \"binary\"");
    if (bool_field(root, "plan", &req->plan, why, "'plan' must be true or false") != 0 ||
        bool_field(root, "stream", &req->stream, why, "'stream' must be true or false") != 0)
        return -1;
    if (req->binary && req->n != 1)
        return refuse(why, 400, "invalid_value", "output",
                      "'output' \"binary\" returns one song: use n = 1, or output \"json\"");
    if (req->binary && req->stream)
        return refuse(why, 400, "invalid_value", "output",
                      "'output' \"binary\" cannot stream: the stream's done event carries the "
                      "json body");
    return 0;
}

int pn_mu_request_parse(const char *body, pn_mu_request *req, pn_mu_refusal *why)
{
    memset(req, 0, sizeof(*req));
    req->n = 1;
    req->plan = true;
    req->format = PN_MU_FMT_FLAC;
    req->root = body ? jr_parse(body) : NULL;
    if (!req->root || jr_kind(req->root) != JR_OBJECT) {
        pn_mu_request_free(req);
        return refuse(why, 400, "invalid_json", NULL, "the body is not a JSON object");
    }
    if (parse_text(req->root, req, why) != 0 || parse_numbers(req->root, req, why) != 0 ||
        parse_output(req->root, req, why) != 0) {
        pn_mu_request_free(req);
        return -1;
    }
    return 0;
}

void pn_mu_request_free(pn_mu_request *req)
{
    if (!req)
        return;
    jr_free(req->root);
    req->root = NULL;
}

const char *pn_mu_format_name(int format)
{
    return format == PN_MU_FMT_WAV ? "wav" : format == PN_MU_FMT_MP3 ? "mp3" : "flac";
}

const char *pn_mu_format_mime(int format)
{
    return format == PN_MU_FMT_WAV ? "audio/wav"
         : format == PN_MU_FMT_MP3 ? "audio/mpeg" : "audio/flac";
}

static char *jw_take(json_writer *jw)
{
    if (jw->oom) {
        jw_free(jw);
        return NULL;
    }
    return jw->data;   /* ownership passes to the caller */
}

char *pn_mu_response_body(const pn_mu_song *songs, int n, int format, int lm_tokens,
                          long long created)
{
    json_writer jw;
    if (!songs || n <= 0 || !jw_init(&jw))
        return NULL;
    double audio_s = 0.0;
    jw_printf(&jw, "{\"created\":%lld,\"data\":[", created);
    for (int i = 0; i < n; i++) {
        const pn_mu_song *s = &songs[i];
        char *b64 = pn_base64_encode(s->bytes, s->n_bytes);
        if (!b64) {
            jw_free(&jw);
            return NULL;
        }
        jw_raw(&jw, i ? ",{\"b64_json\":\"" : "{\"b64_json\":\"");
        jw_raw(&jw, b64);   /* base64 needs no escaping */
        free(b64);
        jw_printf(&jw, "\",\"seed\":%llu,\"duration\":%.3f,\"format\":\"%s\",\"plan\":{",
                  (unsigned long long)s->seed, s->duration_s, pn_mu_format_name(format));
        int first = 1;
        if (s->bpm > 0) {
            jw_printf(&jw, "\"bpm\":%d", s->bpm);
            first = 0;
        }
        if (s->time_sig > 0) {
            jw_printf(&jw, "%s\"time_signature\":%d", first ? "" : ",", s->time_sig);
            first = 0;
        }
        if (s->key && s->key[0]) {
            jw_raw(&jw, first ? "\"key\":" : ",\"key\":");
            jw_string(&jw, s->key);
            first = 0;
        }
        if (s->language && s->language[0]) {
            jw_raw(&jw, first ? "\"language\":" : ",\"language\":");
            jw_string(&jw, s->language);
        }
        jw_raw(&jw, "}}");
        audio_s += s->duration_s;
    }
    jw_printf(&jw, "],\"usage\":{\"audio_seconds\":%.3f,\"lm_tokens\":%d}}", audio_s, lm_tokens);
    return jw_take(&jw);
}

char *pn_mu_progress_event(const char *stage, int step, int of, int index)
{
    json_writer jw;
    if (!jw_init(&jw))
        return NULL;
    jw_printf(&jw, "{\"step\":%d,\"of\":%d,\"stage\":", step, of);
    jw_string(&jw, stage ? stage : "");
    jw_printf(&jw, ",\"index\":%d}", index);
    return jw_take(&jw);
}

char *pn_mu_error_event(const char *type, const char *code, const char *message)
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
