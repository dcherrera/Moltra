/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   frames_request.c
 * @brief  POST /v1/frames/interpolations: the form fields, the keyframes, the reply pieces
 *         (see frames_request.h).
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "frames_request.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../image/png.h"
#include "json_writer.h"

#define FR_FIELD_MAX 512   /* a text field's longest value (times: 15 values with room) */

static int refuse(pn_fr_refusal *why, const char *code, const char *param, const char *message)
{
    *why = (pn_fr_refusal){ 400, code, param, message };
    return -1;
}

/* A text field as a C string: 1 and the value in out, 0 when absent, -1 when too long. */
static int field_text(const pn_mp_form *form, const char *name, char *out, size_t cap)
{
    const pn_mp_part *p = pn_mp_find(form, name);
    if (!p)
        return 0;
    if (p->data.len >= cap)
        return -1;
    memcpy(out, p->data.ptr, p->data.len);
    out[p->data.len] = '\0';
    return 1;
}

/* One time in (0, 1), the whole token a decimal number (spaces around it allowed). Only decimal
 * characters pass, so "nan" / "inf" are refused by spelling: the build's -ffast-math may fold a
 * NaN comparison away. */
static int parse_time(const char *s, float *out)
{
    if (s[strspn(s, " \t0123456789.eE+-")] != '\0')
        return -1;
    char *end = NULL;
    double v = strtod(s, &end);
    if (end == s)
        return -1;
    while (*end == ' ' || *end == '\t')
        end++;
    if (*end != '\0' || !(v > 0.0 && v < 1.0) || !((float)v > 0.0f && (float)v < 1.0f))
        return -1;
    *out = (float)v;
    return 0;
}

static int parse_times(char *list, pn_fr_request *req)
{
    req->n_times = 0;
    for (char *save = NULL, *tok = strtok_r(list, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
        if (req->n_times == PN_FR_TIMES_MAX || parse_time(tok, &req->times[req->n_times]) != 0)
            return -1;
        req->n_times++;
    }
    return req->n_times > 0 ? 0 : -1;
}

static int parse_count(const char *s, int *out)
{
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < 1 || v > PN_FR_TIMES_MAX)
        return -1;
    *out = (int)v;
    return 0;
}

static int parse_bool(const char *s, bool *out)
{
    if (strcmp(s, "true") == 0 || strcmp(s, "1") == 0)
        return *out = true, 0;
    if (strcmp(s, "false") == 0 || strcmp(s, "0") == 0)
        return *out = false, 0;
    return -1;
}

/* times or n: exactly one. */
static int parse_when(const pn_mp_form *form, pn_fr_request *req, pn_fr_refusal *why)
{
    char text[FR_FIELD_MAX];
    int has_times = field_text(form, "times", text, sizeof text);
    char count[32];
    int has_n = field_text(form, "n", count, sizeof count);
    if (has_times != 0 && has_n != 0)
        return refuse(why, "invalid_value", "times", "send times or n, not both");
    if (has_times < 0 || (has_times > 0 && parse_times(text, req) != 0))
        return refuse(why, "invalid_value", "times",
                      "times must be 1 to 15 comma-separated values, each between 0 and 1");
    if (has_n < 0 || (has_n > 0 && parse_count(count, &req->n_times) != 0))
        return refuse(why, "invalid_value", "n", "n must be a whole number from 1 to 15");
    if (has_times == 0 && has_n == 0)
        return refuse(why, "missing_field", "times", "times (or n) is required");
    if (has_n > 0)
        for (int i = 0; i < req->n_times; i++)
            req->times[i] = (float)(i + 1) / (float)(req->n_times + 1);
    return 0;
}

static int parse_options(const pn_mp_form *form, pn_fr_request *req, pn_fr_refusal *why)
{
    char text[64];
    int has = field_text(form, "scale", text, sizeof text);
    char *end = NULL;
    double scale = has > 0 ? strtod(text, &end) : 1.0;
    if (has < 0 || (has > 0 && (end == text || *end != '\0' || (scale != 1.0 && scale != 0.5))))
        return refuse(why, "invalid_value", "scale", "scale must be 1.0 or 0.5");
    req->scale = (float)scale;
    has = field_text(form, "response_format", text, sizeof text);
    if (has < 0 || (has > 0 && strcmp(text, "b64_json") != 0))
        return refuse(why, "unsupported_format", "response_format", "response_format must be b64_json");
    has = field_text(form, "stream", text, sizeof text);
    if (has < 0 || (has > 0 && parse_bool(text, &req->stream) != 0))
        return refuse(why, "invalid_value", "stream", "stream must be true or false");
    has = field_text(form, "model", req->model, sizeof req->model);
    if (has < 0)
        return refuse(why, "invalid_value", "model", "the model name is too long");
    return 0;
}

int pn_fr_request_parse(const pn_mp_form *form, pn_fr_request *req, pn_fr_refusal *why)
{
    memset(req, 0, sizeof *req);
    const pn_mp_part *p0 = pn_mp_find(form, "image0");
    const pn_mp_part *p1 = pn_mp_find(form, "image1");
    if (!p0 || p0->data.len == 0)
        return refuse(why, "missing_field", "image0", "image0 (a PNG file) is required");
    if (!p1 || p1->data.len == 0)
        return refuse(why, "missing_field", "image1", "image1 (a PNG file) is required");
    req->png0 = p0->data;
    req->png1 = p1->data;
    if (parse_when(form, req, why) != 0 || parse_options(form, req, why) != 0)
        return -1;
    return 0;
}

static uint32_t be32(const unsigned char *p)
{
    return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3];
}

/* The size in a PNG's header (signature, then IHDR first): 0, or -1 when it is not a PNG. */
static int png_size(pn_mp_span png, uint32_t *w, uint32_t *h)
{
    static const unsigned char sig[8] = { 0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n' };
    const unsigned char *b = (const unsigned char *)png.ptr;
    if (png.len < 24 || memcmp(b, sig, 8) != 0 || memcmp(b + 12, "IHDR", 4) != 0)
        return -1;
    *w = be32(b + 16);
    *h = be32(b + 20);
    return 0;
}

static int load_one(pn_mp_span png, const char *param, int max_side, uint8_t **rgb, int *w, int *h,
                    pn_fr_refusal *why)
{
    uint32_t hw, hh;
    if (png_size(png, &hw, &hh) != 0)
        return refuse(why, "invalid_image", param, "the keyframes must be PNG files");
    if (hw < 1 || hh < 1 || hw > (uint32_t)max_side || hh > (uint32_t)max_side)
        return refuse(why, "image_too_large", param, "a keyframe side is larger than this model takes");
    if (pn_png_decode((const unsigned char *)png.ptr, png.len, rgb, w, h, NULL) != 0)
        return refuse(why, "invalid_image", param,
                      "the PNG cannot be read (8-bit gray or RGB, alpha ignored, not interlaced)");
    return 0;
}

int pn_fr_frames_load(const pn_fr_request *req, int max_side, pn_fr_frames *out, pn_fr_refusal *why)
{
    memset(out, 0, sizeof *out);
    if (max_side <= 0 || max_side > PN_FR_SIDE_MAX)
        max_side = PN_FR_SIDE_MAX;
    int w1 = 0, h1 = 0;
    if (load_one(req->png0, "image0", max_side, &out->rgb0, &out->width, &out->height, why) != 0)
        return -1;
    if (load_one(req->png1, "image1", max_side, &out->rgb1, &w1, &h1, why) != 0) {
        pn_fr_frames_free(out);
        return -1;
    }
    if (w1 != out->width || h1 != out->height) {
        pn_fr_frames_free(out);
        return refuse(why, "size_mismatch", "image1", "image0 and image1 must be the same size");
    }
    return 0;
}

void pn_fr_frames_free(pn_fr_frames *frames)
{
    if (!frames)
        return;
    free(frames->rgb0);
    free(frames->rgb1);
    memset(frames, 0, sizeof *frames);
}

static char *jw_take(json_writer *jw)
{
    if (jw->oom) {
        jw_free(jw);
        return NULL;
    }
    return jw->data;   /* ownership passes to the caller */
}

char *pn_fr_response_body(const pn_fr_frame_out *frames, int n, const pn_fr_timings *timings,
                          long long created)
{
    json_writer jw;
    if (!frames || n <= 0 || !timings || !jw_init(&jw))
        return NULL;
    jw_printf(&jw, "{\"created\":%lld,\"data\":[", created);
    for (int i = 0; i < n; i++) {
        jw_printf(&jw, "%s{\"t\":%.6g,\"b64_json\":\"", i ? "," : "", (double)frames[i].t);
        jw_raw(&jw, frames[i].b64 ? frames[i].b64 : "");   /* base64 needs no escaping */
        jw_raw(&jw, "\"}");
    }
    jw_raw(&jw, "],\"timings\":{");
    if (timings->head_s >= 0.0)
        jw_printf(&jw, "\"head_s\":%.6f,", timings->head_s);
    jw_printf(&jw, "\"flow_s\":%.6f,\"png_s\":%.6f},\"usage\":{\"frames\":%d}}", timings->flow_s,
              timings->png_s, n);
    return jw_take(&jw);
}

char *pn_fr_progress_event(int step, int of)
{
    json_writer jw;
    if (!jw_init(&jw))
        return NULL;
    jw_printf(&jw, "{\"step\":%d,\"of\":%d,\"stage\":\"interpolate\"}", step, of);
    return jw_take(&jw);
}

char *pn_fr_error_event(const char *type, const char *code, const char *message)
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
