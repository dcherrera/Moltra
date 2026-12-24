/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   transcription_request.h
 * @brief  POST /v1/audio/transcriptions: the multipart form read into a request, and the
 *         response bodies (json, text, verbose_json, the SSE events).
 *
 * OpenAI's request shape: `file` (required), `model`, `language` (ISO-639-1, or the model's
 * own language name), `prompt` (biasing text), `response_format` (json | text |
 * verbose_json), `temperature` (0 only: decoding is greedy), `stream` (true | false).
 * `srt`, `vtt` and `timestamp_granularities[]` are refused: there are no timestamps.
 * Unknown fields are ignored, as OpenAI does.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#ifndef PN_SERVE_TRANSCRIPTION_REQUEST_H
#define PN_SERVE_TRANSCRIPTION_REQUEST_H

#include <stdbool.h>
#include <stddef.h>

#include "multipart.h"

typedef enum {
    PN_TX_FORMAT_JSON = 0,
    PN_TX_FORMAT_TEXT,
    PN_TX_FORMAT_VERBOSE_JSON,
} pn_tx_format;

#define PN_TX_MODEL_MAX 128
#define PN_TX_PROMPT_MAX 4096

typedef struct {
    pn_mp_span   file;                     /* the audio bytes (points into the body) */
    char         model[PN_TX_MODEL_MAX];   /* "" when absent */
    const char  *language;                 /* the model's language name ("English"), or NULL */
    char         prompt[PN_TX_PROMPT_MAX]; /* "" when absent */
    pn_tx_format format;
    bool         stream;
} pn_tx_request;

/* Why a request was refused: the HTTP status and the OpenAI error triple. */
typedef struct {
    int         status;    /* 400 or 413 */
    const char *code;
    const char *param;     /* the offending field, or NULL */
    const char *message;
} pn_tx_refusal;

/**
 * Read a parsed form into req. A file over max_file_bytes is refused (413).
 * @return 0, or -1 with *why filled.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
int pn_tx_request_parse(const pn_mp_form *form, size_t max_file_bytes, pn_tx_request *req,
                        pn_tx_refusal *why);

/**
 * The model's language name for an ISO-639-1 code or a language name in any case
 * ("en", "EN", "english" -> "English"; "yue" -> "Cantonese"), or NULL when unsupported.
 */
const char *pn_tx_language_name(const char *code_or_name);

/** OpenAI's lowercase language name for verbose_json ("English" -> "english"). */
void pn_tx_language_lower(const char *name, char *out, size_t cap);

/* What a transcription produced, for the response writers. */
typedef struct {
    const char *text;
    const char *language;   /* model language name, or "" when none was detected */
    double      audio_s;
    int         n_tokens;
} pn_tx_output;

/** The full response body for req->format (malloc'd, NUL-terminated), or NULL on OOM.
 *  *content_type is "application/json" or "text/plain; charset=utf-8". */
char *pn_tx_response_body(const pn_tx_request *req, const pn_tx_output *out,
                          const char **content_type);

/** SSE data for one decoded piece: {"type":"transcript.text.delta","delta":...}. malloc'd. */
char *pn_tx_delta_event(const char *piece);

/** SSE data for the end: {"type":"transcript.text.done","text":...,"usage":...}. malloc'd. */
char *pn_tx_done_event(const pn_tx_output *out);

#endif /* PN_SERVE_TRANSCRIPTION_REQUEST_H */
