/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   speech_request.h
 * @brief  POST /v1/audio/speech request body (OpenAI shape plus Moltra extensions) and the
 *         JSON / SSE pieces the route sends back.
 * @status complete
 * @issues None
 * @todo   None
 * Fields: model, input (required, at most PN_SP_INPUT_MAX_CHARS characters, else 413), voice,
 * response_format (mp3 default; wav, flac, pcm; opus / aac -> 400), speed (0.5-2.0),
 * stream_format ("audio" | "sse"), stream (true = "sse"). Extensions: voice_data (base64 voice
 * file), seed, exaggeration, cfg_weight, temperature, pause_sentence_ms, pause_paragraph_ms
 * (-1 = no pause, 0 = default, up to 10000), normalize (bool), lang ("en-us" | "en-gb"), low_latency (bool: a
 * short first chunk and growing chunks after it, so a stream starts speaking at once).
 */
#ifndef PN_SERVE_SPEECH_REQUEST_H
#define PN_SERVE_SPEECH_REQUEST_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../audio/audio_encode.h"
#include "json_reader.h"

#define PN_SP_INPUT_MAX_CHARS 100000
#define PN_SP_VOICE_MAX_BYTES (1u << 20)   /* a decoded voice file */
#define PN_SP_PAUSE_MAX_MS 10000

enum { PN_SP_STREAM_NONE = 0, PN_SP_STREAM_AUDIO = 1, PN_SP_STREAM_SSE = 2 };

typedef struct {
    jr_value      *root;          /* owns every string below */
    const char    *model;         /* NULL when absent */
    const char    *input;
    const char    *voice;         /* NULL = the model's default */
    unsigned char *voice_data;    /* decoded voice file (owned), or NULL */
    size_t         voice_len;
    pn_audio_fmt   format;
    double         speed;         /* 0 = 1.0 */
    int            stream;        /* PN_SP_STREAM_* */
    bool           has_seed;
    uint64_t       seed;
    double         exaggeration, cfg_weight, temperature;   /* 0 = model default */
    int            pause_sentence_ms, pause_paragraph_ms;   /* 0 = default, -1 = none */
    int            normalize;     /* PN_TTS_NORM_* */
    const char    *lang;          /* NULL = "en-us" */
    bool           low_latency;   /* a short first chunk, growing chunks after it */
    size_t         input_chars;   /* code points in input */
} pn_sp_request;

/* Why a request was refused: the HTTP status and the OpenAI error triple. */
typedef struct {
    int         status;
    const char *code;
    const char *param;            /* the offending field, or NULL */
    const char *message;
} pn_sp_refusal;

/**
 * Parse a request body. On success fills *req (free with pn_sp_request_free) and returns 0; on
 * refusal fills *why and returns -1 (nothing to free).
 * Thread-safe: yes  Reentrant: yes  Signal-safe: no
 */
int pn_sp_request_parse(const char *body, pn_sp_request *req, pn_sp_refusal *why);
void pn_sp_request_free(pn_sp_request *req);

/* What the done event and the usage report carry. */
typedef struct {
    pn_audio_fmt format;
    int          rate;
    double       duration_s;
    int          chunks, oov_words, retries;
    size_t       input_chars;
    uint64_t     seed;
    double       synth_s;
} pn_sp_summary;

/** SSE progress data {"step":k,"of":n,"stage":".."}. malloc'd, or NULL. */
char *pn_sp_progress_event(int step, int of, const char *stage);
/** SSE delta data {"type":"speech.audio.delta","audio":"<base64>"}. malloc'd, or NULL. */
char *pn_sp_delta_event(const uint8_t *bytes, size_t n);
/** SSE done data {"type":"speech.audio.done","format",..,"usage":{..}}. malloc'd, or NULL. */
char *pn_sp_done_event(const pn_sp_summary *s);
/** SSE error data {"error":{"message","type","code"}}. malloc'd, or NULL. */
char *pn_sp_error_event(const char *type, const char *code, const char *message);

/** GET /v1/audio/voices body for preset ids: {"object":"list","data":[{"id","name","language",
 *  "gender"}..]} (Kokoro ids: language and gender from the two-letter prefix). malloc'd, or NULL. */
char *pn_sp_voices_body(const char *model, char *const *ids, size_t n);

#endif /* PN_SERVE_SPEECH_REQUEST_H */
