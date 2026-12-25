/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   frames_request.h
 * @brief  The wire half of POST /v1/frames/interpolations: read the multipart fields, load the two
 *         PNG keyframes, and write the response body and SSE events. No model, no registry: the
 *         handler (openai_frames.h) runs the interpolation in between.
 *
 * @status complete
 * @issues None
 * @todo   None
 *
 * Fields (multipart/form-data): `image0`, `image1` (PNG files, one size; required), `times` (a
 * comma list of 1..PN_FR_TIMES_MAX values, each in (0, 1)) or `n` (1..PN_FR_TIMES_MAX evenly
 * spaced in-betweens, t = i / (n + 1)): exactly one of the two; `model`; `scale` (1.0 default, or
 * 0.5 for big motion); `response_format` (b64_json, the default and the only one); `stream`
 * (true / false). Unknown fields are ignored. Refusals are 400 with the field named.
 */
#ifndef PN_SERVE_FRAMES_REQUEST_H
#define PN_SERVE_FRAMES_REQUEST_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "multipart.h"

#define PN_FR_TIMES_MAX 15
#define PN_FR_SIDE_MAX 4096         /* the largest side without a backend limit */
#define PN_FR_MODEL_MAX 256

typedef struct {
    char        model[PN_FR_MODEL_MAX];  /* "" when absent */
    float       times[PN_FR_TIMES_MAX];
    int         n_times;
    float       scale;
    bool        stream;
    pn_mp_span  png0, png1;              /* the files, pointing into the request body */
} pn_fr_request;

/* The two keyframes, decoded (pn_fr_frames_free). */
typedef struct {
    uint8_t *rgb0, *rgb1;
    int      width, height;
} pn_fr_frames;

/* Why a request was refused: the HTTP status and the OpenAI error triple. */
typedef struct {
    int         status;
    const char *code;
    const char *param;               /* the offending field, or NULL */
    const char *message;
} pn_fr_refusal;

/**
 * Read the fields of a parsed form. Returns 0 with *req filled (nothing to free), or -1 with *why.
 *
 * Thread-safe: yes  Reentrant: yes  Signal-safe: no
 */
int pn_fr_request_parse(const pn_mp_form *form, pn_fr_request *req, pn_fr_refusal *why);

/**
 * Decode both keyframes: each a PNG with sides 1..max_side, both one size. The size is read from
 * the PNG header first, so an oversized image is refused before any allocation. Returns 0 with
 * *out filled (free with pn_fr_frames_free), or -1 with *why (nothing to free).
 *
 * Thread-safe: yes  Reentrant: yes  Signal-safe: no
 */
int pn_fr_frames_load(const pn_fr_request *req, int max_side, pn_fr_frames *out, pn_fr_refusal *why);

/** Free what pn_fr_frames_load allocated. NULL-safe. */
void pn_fr_frames_free(pn_fr_frames *frames);

/* One finished in-between: its time and its PNG in base64. */
typedef struct {
    float  t;
    char  *b64;
} pn_fr_frame_out;

/* Seconds per part of a request; head_s < 0 = the backend does not split it out (omitted). */
typedef struct {
    double head_s, flow_s, png_s;
} pn_fr_timings;

/**
 * The json response: {"created":T,"data":[{"t":..,"b64_json":..}...],
 * "timings":{"head_s":..,"flow_s":..,"png_s":..},"usage":{"frames":n}}. malloc'd, or NULL.
 */
char *pn_fr_response_body(const pn_fr_frame_out *frames, int n, const pn_fr_timings *timings,
                          long long created);

/** SSE progress data: {"step":k,"of":n,"stage":"interpolate"}. malloc'd, or NULL. */
char *pn_fr_progress_event(int step, int of);

/** SSE error data: {"error":{"message":..,"type":..,"code":..}}. malloc'd, or NULL. */
char *pn_fr_error_event(const char *type, const char *code, const char *message);

#endif /* PN_SERVE_FRAMES_REQUEST_H */
