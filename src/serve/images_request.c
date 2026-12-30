/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   images_request.c
 * @brief  POST /v1/images/generations and /v1/images/edits: the fields, the image and mask, the reply
 *         (see images_request.h).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "images_request.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../image/png.h"
#include "../image/rgb.h"
#include "json_reader.h"
#include "json_writer.h"

#define IM_FIELD_MAX 64      /* a short text field's longest value */
#define IM_INPUT_SIDE_MAX 8192

static int refuse(pn_im_refusal *why, const char *code, const char *param, const char *message)
{
    *why = (pn_im_refusal){ 400, code, param, message };
    return -1;
}

/* "WxH" with both whole numbers: 0, or -1. The range is checked when the size is resolved. */
static int parse_size(const char *s, int *w, int *h)
{
    char *end = NULL;
    long a = strtol(s, &end, 10);
    if (end == s || *end != 'x' || a < 1 || a > 100000)
        return -1;
    const char *b0 = end + 1;
    long b = strtol(b0, &end, 10);
    if (end == b0 || *end != '\0' || b < 1 || b > 100000 || s[0] < '0' || s[0] > '9' || *b0 < '0' || *b0 > '9')
        return -1;
    *w = (int)a, *h = (int)b;
    return 0;
}

/* A whole number 0 .. hi spelled in decimal digits only. */
static int parse_uint(const char *s, double hi, double *out)
{
    if (!s[0] || s[strspn(s, "0123456789")] != '\0' || strlen(s) > 16)
        return -1;
    double v = strtod(s, NULL);
    if (v > hi)
        return -1;
    *out = v;
    return 0;
}

/* strength in (0, 1], decimal characters only (no nan / inf spellings). */
static int parse_strength(const char *s, double *out)
{
    if (!s[0] || s[strspn(s, "0123456789.eE+-")] != '\0')
        return -1;
    char *end = NULL;
    double v = strtod(s, &end);
    if (end == s || *end != '\0' || !(v > 0.0 && v <= 1.0))
        return -1;
    *out = v;
    return 0;
}

static int check_format(const char *rf, const char *of, pn_im_refusal *why)
{
    if (rf && strcmp(rf, "b64_json") != 0)
        return refuse(why, "unsupported_format", "response_format",
                      strcmp(rf, "url") == 0 ? "response_format url is not served; use b64_json"
                                             : "response_format must be b64_json");
    if (of && strcmp(of, "png") != 0)
        return refuse(why, "unsupported_format", "output_format", "output_format must be png");
    return 0;
}

/* ---- generations (json) ---- */

static const jr_value *field(const jr_value *root, const char *key)
{
    const jr_value *v = jr_object_get(root, key);
    return v && jr_kind(v) != JR_NULL ? v : NULL;
}

static int json_string(const jr_value *root, const char *key, char *out, size_t cap, const char **ref,
                       pn_im_refusal *why, const char *msg)
{
    const jr_value *v = field(root, key);
    if (!v)
        return 0;
    const char *s = jr_kind(v) == JR_STRING ? jr_as_string(v) : NULL;
    if (!s || (out && strlen(s) >= cap))
        return refuse(why, "invalid_value", key, msg);
    if (out)
        memcpy(out, s, strlen(s) + 1);
    if (ref)
        *ref = s;
    return 1;
}

static int json_whole(const jr_value *root, const char *key, double lo, double hi, double *out, pn_im_refusal *why,
                      const char *msg)
{
    const jr_value *v = field(root, key);
    if (!v)
        return 0;
    double d = jr_as_number(v, -1.0);
    if (jr_kind(v) != JR_NUMBER || d != floor(d) || !(d >= lo && d <= hi))
        return refuse(why, "invalid_value", key, msg);
    *out = d;
    return 1;
}

static int gen_fields(const jr_value *root, pn_im_request *req, pn_im_refusal *why)
{
    const char *size = NULL, *rf = NULL, *of = NULL;
    double d = 0;
    int has;
    if ((has = json_string(root, "prompt", req->prompt, sizeof req->prompt, NULL, why,
                           "prompt must be a string of at most 4000 bytes")) < 0)
        return -1;
    if (has == 0 || !req->prompt[0])
        return refuse(why, "missing_field", "prompt", "prompt is required");
    if (json_string(root, "model", req->model, sizeof req->model, NULL, why, "model must be a short string") < 0 ||
        json_string(root, "size", NULL, 0, &size, why, "size must be a string \"WxH\"") < 0 ||
        json_string(root, "response_format", NULL, 0, &rf, why, "response_format must be b64_json") < 0 ||
        json_string(root, "output_format", NULL, 0, &of, why, "output_format must be png") < 0)
        return -1;
    if (size && parse_size(size, &req->width, &req->height) != 0)
        return refuse(why, "invalid_value", "size", "size must be \"WxH\", e.g. \"512x512\"");
    if ((has = json_whole(root, "n", 1, PN_IM_N_MAX, &d, why, "n must be a whole number from 1 to 4")) < 0)
        return -1;
    req->n = has ? (int)d : 1;
    if ((has = json_whole(root, "seed", 0, PN_IM_SEED_MAX, &d, why, "seed must be a whole number 0 .. 2^53-1")) < 0)
        return -1;
    req->has_seed = has > 0, req->seed = has ? (uint64_t)d : 0;
    if ((has = json_whole(root, "steps", 1, 1000, &d, why, "steps must be a whole number")) < 0)
        return -1;
    req->steps = has ? (int)d : 0;
    return check_format(rf, of, why);
}

int pn_im_generation_parse(const char *body, size_t len, pn_im_request *req, pn_im_refusal *why)
{
    memset(req, 0, sizeof *req);
    char *text = body && len ? malloc(len + 1) : NULL;
    if (text)
        memcpy(text, body, len), text[len] = '\0';
    jr_value *root = text ? jr_parse(text) : NULL;
    free(text);
    int rc = root && jr_kind(root) == JR_OBJECT ? gen_fields(root, req, why)
                                                : refuse(why, "invalid_json", NULL, "the body must be a json object");
    jr_free(root);
    return rc;
}

/* ---- edits (multipart) ---- */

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

static int edit_numbers(const pn_mp_form *form, pn_im_request *req, pn_im_refusal *why)
{
    char t[IM_FIELD_MAX];
    double d = 0;
    int has = field_text(form, "n", t, sizeof t);
    if (has < 0 || (has > 0 && (parse_uint(t, PN_IM_N_MAX, &d) != 0 || d < 1)))
        return refuse(why, "invalid_value", "n", "n must be a whole number from 1 to 4");
    req->n = has ? (int)d : 1;
    has = field_text(form, "size", t, sizeof t);
    if (has < 0 || (has > 0 && parse_size(t, &req->width, &req->height) != 0))
        return refuse(why, "invalid_value", "size", "size must be \"WxH\", e.g. \"512x512\"");
    has = field_text(form, "seed", t, sizeof t);
    if (has < 0 || (has > 0 && parse_uint(t, PN_IM_SEED_MAX, &d) != 0))
        return refuse(why, "invalid_value", "seed", "seed must be a whole number 0 .. 2^53-1");
    req->has_seed = has > 0, req->seed = has ? (uint64_t)d : 0;
    has = field_text(form, "steps", t, sizeof t);
    if (has < 0 || (has > 0 && (parse_uint(t, 1000, &d) != 0 || d < 1)))
        return refuse(why, "invalid_value", "steps", "steps must be a whole number");
    req->steps = has ? (int)d : 0;
    has = field_text(form, "strength", t, sizeof t);
    if (has < 0 || (has > 0 && parse_strength(t, &req->strength) != 0))
        return refuse(why, "invalid_value", "strength", "strength must be a number in (0, 1]");
    return 0;
}

int pn_im_edit_parse(const pn_mp_form *form, pn_im_request *req, pn_im_refusal *why)
{
    memset(req, 0, sizeof *req);
    req->edit = true;
    const pn_mp_part *img = pn_mp_find(form, "image"), *mask = pn_mp_find(form, "mask");
    if (!img || img->data.len == 0)
        return refuse(why, "missing_field", "image", "image (a PNG file) is required");
    req->png = img->data;
    if (mask && mask->data.len)
        req->mask = mask->data;
    int has = field_text(form, "prompt", req->prompt, sizeof req->prompt);
    if (has < 0)
        return refuse(why, "invalid_value", "prompt", "prompt must be at most 4000 bytes");
    if (has == 0 || !req->prompt[0])
        return refuse(why, "missing_field", "prompt", "prompt is required");
    if (field_text(form, "model", req->model, sizeof req->model) < 0)
        return refuse(why, "invalid_value", "model", "the model name is too long");
    if (edit_numbers(form, req, why) != 0)
        return -1;
    char rf[IM_FIELD_MAX], of[IM_FIELD_MAX];
    int hr = field_text(form, "response_format", rf, sizeof rf), ho = field_text(form, "output_format", of, sizeof of);
    if (hr < 0 || ho < 0)
        return refuse(why, "unsupported_format", hr < 0 ? "response_format" : "output_format", "the format is too long");
    return check_format(hr ? rf : NULL, ho ? of : NULL, why);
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

static int decode(pn_mp_span png, const char *param, uint8_t **rgb, uint8_t **alpha, int *w, int *h,
                  pn_im_refusal *why)
{
    uint32_t hw, hh;
    if (png_size(png, &hw, &hh) != 0)
        return refuse(why, "invalid_image", param, "the image and mask must be PNG files");
    if (hw < 1 || hh < 1 || hw > IM_INPUT_SIDE_MAX || hh > IM_INPUT_SIDE_MAX)
        return refuse(why, "image_too_large", param, "an image side is larger than 8192");
    if (pn_png_decode((const unsigned char *)png.ptr, png.len, rgb, w, h, alpha) != 0)
        return refuse(why, "invalid_image", param, "the PNG cannot be read (8-bit gray or RGB, not interlaced)");
    return 0;
}

int pn_im_inputs_load(const pn_im_request *req, pn_im_inputs *out, pn_im_refusal *why)
{
    memset(out, 0, sizeof *out);
    if (decode(req->png, "image", &out->rgb, NULL, &out->width, &out->height, why) != 0)
        return -1;
    if (!req->mask.ptr)
        return 0;
    uint8_t *mrgb = NULL, *alpha = NULL;
    int mw = 0, mh = 0;
    if (decode(req->mask, "mask", &mrgb, &alpha, &mw, &mh, why) != 0) {
        pn_im_inputs_free(out);
        return -1;
    }
    if (mw != out->width || mh != out->height) {
        free(mrgb), free(alpha);
        pn_im_inputs_free(out);
        return refuse(why, "size_mismatch", "mask", "the mask must be the image's size");
    }
    const size_t np = (size_t)mw * mh;
    out->mask = malloc(np);
    if (!out->mask) {
        free(mrgb), free(alpha);
        pn_im_inputs_free(out);
        *why = (pn_im_refusal){ 500, "server_error", NULL, "out of memory" };
        return -1;
    }
    pn_rgb_to_luma(mrgb, mw, mh, out->mask);
    for (size_t i = 0; i < np; i++)   /* OpenAI's rule (alpha 0 = repaint), and white = repaint */
        out->mask[i] = (alpha && alpha[i] == 0) || out->mask[i] >= 128;
    free(mrgb), free(alpha);
    return 0;
}

void pn_im_inputs_free(pn_im_inputs *in)
{
    if (!in)
        return;
    free(in->rgb);
    free(in->mask);
    memset(in, 0, sizeof *in);
}

int pn_im_size_resolve(const pn_im_request *req, const pn_im_inputs *in, long max_pixels, int *w, int *h,
                       pn_im_refusal *why)
{
    *w = req->width, *h = req->height;
    if (max_pixels <= 0)
        max_pixels = PN_IM_PIXELS_MAX;
    if (*w == 0 && in && in->rgb) {   /* an edit without a size: the image's, scaled down to fit, floored to 16 */
        const double px = (double)in->width * in->height;
        double s = px > (double)max_pixels ? sqrt((double)max_pixels / px) : 1.0;
        if (in->width * s > PN_IM_SIDE_MAX)
            s = (double)PN_IM_SIDE_MAX / in->width;
        if (in->height * s > PN_IM_SIDE_MAX)
            s = (double)PN_IM_SIDE_MAX / in->height;
        *w = (int)(in->width * s), *h = (int)(in->height * s);
        *w -= *w % 16, *h -= *h % 16;
    } else if (*w == 0) {
        *w = *h = PN_IM_DEFAULT_SIDE;
    }
    if (*w % 16 || *h % 16 || *w < PN_IM_SIDE_MIN || *h < PN_IM_SIDE_MIN || *w > PN_IM_SIDE_MAX ||
        *h > PN_IM_SIDE_MAX)
        return refuse(why, "invalid_size", "size", "size must be multiples of 16, 256 to 1536 per side");
    if ((long)*w * *h > max_pixels)
        return refuse(why, "invalid_size", "size", "this model does not take an image that large");
    return 0;
}

static char *jw_take(json_writer *jw)
{
    if (jw->oom) {
        jw_free(jw);
        return NULL;
    }
    return jw->data;   /* ownership passes to the caller */
}

char *pn_im_response_body(char *const *b64, int n, uint64_t seed, const pn_im_timings *t, long long created)
{
    json_writer jw;
    if (!b64 || n <= 0 || !t || !jw_init(&jw))
        return NULL;
    jw_printf(&jw, "{\"created\":%lld,\"data\":[", created);
    for (int i = 0; i < n; i++) {
        jw_raw(&jw, i ? ",{\"b64_json\":\"" : "{\"b64_json\":\"");
        jw_raw(&jw, b64[i] ? b64[i] : "");   /* base64 needs no escaping */
        jw_raw(&jw, "\",\"revised_prompt\":null}");
    }
    jw_printf(&jw, "],\"seed\":%llu,\"timings\":{\"te_s\":%.6f,\"enc_s\":%.6f,\"dit_s\":%.6f,\"vae_s\":%.6f,"
                   "\"png_s\":%.6f},\"usage\":{\"images\":%d}}",
              (unsigned long long)seed, t->te_s, t->enc_s, t->dit_s, t->vae_s, t->png_s, n);
    return jw_take(&jw);
}
