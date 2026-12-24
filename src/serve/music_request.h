/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   music_request.h
 * @brief  The wire half of POST /v1/audio/generations (songs): parse a request and write
 *         its response bodies and SSE events. No model, no registry: the handler
 *         (openai_music.h) runs the generation in between.
 *
 * Request fields (JSON): `prompt` (required, the style / caption), `model`, `lyrics`
 * ("" = instrumental), `duration` (seconds, 10-600; absent = the model picks, or 30 without
 * a plan), `bpm` (30-300), `key` ("<A-G>[#|b|♯|♭] major|minor"), `time_signature` (2, 3, 4,
 * 6), `language` (an ISO 639-1 code from the model's list, or "unknown"), `seed`
 * (0 .. 2^53 - 1; absent = random), `n` (1-4 songs, one after another), `plan` (default true;
 * false = no planner pass), `steps` (1-20; absent = the model's default), `shift` (1, 2 or
 * 3; absent = the model's default), `response_format` ("flac" default, "wav", "mp3"),
 * `output` ("json" default, "binary": the raw file, n = 1, no stream), `stream` (SSE
 * progress). Unknown fields are ignored. Refusals are 400 with the field named.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#ifndef PN_SERVE_MUSIC_REQUEST_H
#define PN_SERVE_MUSIC_REQUEST_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "json_reader.h"

#define PN_MU_DURATION_MIN 10.0
#define PN_MU_DURATION_MAX 600.0
#define PN_MU_BPM_MIN 30
#define PN_MU_BPM_MAX 300
#define PN_MU_STEPS_MAX 20
#define PN_MU_N_MAX 4
#define PN_MU_SEED_MAX 9007199254740991.0   /* 2^53 - 1: every seed a JSON number holds exactly */
#define PN_MU_PROMPT_MAX_BYTES 8192
#define PN_MU_LYRICS_MAX_BYTES 65536
#define PN_MU_LYRICS_MAX_TOKENS 2048        /* the model's lyric context (413 above it) */

/* response_format */
#define PN_MU_FMT_FLAC 0
#define PN_MU_FMT_WAV 1
#define PN_MU_FMT_MP3 2

typedef struct {
    jr_value   *root;           /* owns every string below */
    const char *model;          /* NULL when absent */
    const char *prompt;
    const char *lyrics;         /* "" when absent */
    const char *key;            /* NULL = auto */
    const char *language;       /* NULL = auto */
    double      duration_s;     /* 0 = auto */
    int         bpm;            /* 0 = auto */
    int         time_sig;       /* 0 = auto */
    bool        has_seed;
    uint64_t    seed;
    int         n;
    bool        plan;
    int         steps;          /* 0 = model default */
    double      shift;          /* 0 = model default */
    int         format;         /* PN_MU_FMT_* */
    bool        binary;         /* output == "binary" */
    bool        stream;
} pn_mu_request;

/* Why a request was refused: the HTTP status and the OpenAI error triple. */
typedef struct {
    int         status;
    const char *code;
    const char *param;          /* the offending field, or NULL */
    const char *message;
} pn_mu_refusal;

/**
 * Parse a request body. On success fills *req (free with pn_mu_request_free) and returns
 * 0; on refusal fills *why and returns -1 (nothing to free).
 *
 * Thread-safe: yes  Reentrant: yes  Signal-safe: no
 */
int pn_mu_request_parse(const char *body, pn_mu_request *req, pn_mu_refusal *why);

/** Free what pn_mu_request_parse allocated. NULL-safe. */
void pn_mu_request_free(pn_mu_request *req);

/** "flac", "wav", "mp3"; and the matching Content-Type ("audio/flac", "audio/wav", "audio/mpeg"). */
const char *pn_mu_format_name(int format);
const char *pn_mu_format_mime(int format);

/* One finished song as the response reports it. */
typedef struct {
    const unsigned char *bytes; /* the encoded file */
    size_t      n_bytes;
    uint64_t    seed;
    double      duration_s;     /* audio length */
    int         bpm;            /* the plan the song was made with; 0 / "" when unknown */
    int         time_sig;
    const char *key;
    const char *language;
} pn_mu_song;

/**
 * The json response: {"created":T,"data":[{"b64_json":..,"seed":..,"duration":..,
 * "format":..,"plan":{..}}...],"usage":{"audio_seconds":..,"lm_tokens":..}}. malloc'd, or NULL.
 */
char *pn_mu_response_body(const pn_mu_song *songs, int n, int format, int lm_tokens,
                          long long created);

/** SSE progress data: {"step":k,"of":n,"stage":"..","index":i}. malloc'd, or NULL. */
char *pn_mu_progress_event(const char *stage, int step, int of, int index);

/** SSE error data: {"error":{"message":..,"type":..,"code":..}}. malloc'd, or NULL. */
char *pn_mu_error_event(const char *type, const char *code, const char *message);

#endif /* PN_SERVE_MUSIC_REQUEST_H */
