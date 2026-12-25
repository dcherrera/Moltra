/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_frames_request.c — the wire half of POST /v1/frames/interpolations (frames_request.h)
 *
 *   A. fields: times (spaces allowed), n (t = i / (n + 1)), scale, stream, model; defaults;
 *   B. refusals, each with its code and field: no image0 / image1, times and n together,
 *      neither, times out of (0, 1) / not numbers / NaN / 16 values / empty, n 0 / 16 / "2x",
 *      scale 2, response_format url, stream "yes";
 *   C. keyframes: decoded pixels equal the source; not a PNG, sizes differ, a side over the
 *      model's limit (read from the header, so a header claiming 100000 px is refused before
 *      any allocation), a cut-off PNG;
 *   D. reply pieces: data[i].t and the PNG in b64_json, timings (head_s omitted when the backend
 *      does not split it out), usage.frames; progress and error events.
 *
 * Red proof (by hand): accept t = 1 in parse_time and B's "times 1" fails; drop the header size
 * check in load_one and C's 100000 px case fails; drop the w1 != width check and C's size
 * mismatch fails.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/serve/base64.h"
#include "../src/serve/frames_request.h"
#include "../src/serve/json_reader.h"
#include "frames_test_form.h"

static int g_failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_failed++; \
    } else { \
        printf("  ok: %s\n", (msg)); \
    } \
} while (0)

static unsigned char *g_png0, *g_png1;
static size_t g_n0, g_n1;

/* A form with both images and the given "name=value" text fields (NULL-terminated). */
static ft_body form_with(const char *const *fields, int with0, int with1)
{
    ft_body b = { 0 };
    if (with0)
        ft_file(&b, "image0", g_png0, g_n0);
    if (with1)
        ft_file(&b, "image1", g_png1, g_n1);
    for (int i = 0; fields && fields[i]; i += 2)
        ft_field(&b, fields[i], fields[i + 1]);
    ft_end(&b);
    return b;
}

/* Parse; returns the pn_fr_request_parse result, with *why filled on a refusal. */
static int parse(const char *const *fields, int with0, int with1, pn_fr_request *req, pn_fr_refusal *why)
{
    ft_body b = form_with(fields, with0, with1);
    pn_mp_form form;
    int rc = pn_mp_parse(b.data, b.len, FT_BOUNDARY, &form);
    if (rc == PN_MP_OK)
        rc = pn_fr_request_parse(&form, req, why);
    else
        rc = -2;
    free(b.data);
    return rc;
}

static int refused(const char *const *fields, int with0, int with1, const char *code, const char *param)
{
    pn_fr_request req;
    pn_fr_refusal why = { 0 };
    int rc = parse(fields, with0, with1, &req, &why);
    return rc == -1 && why.status == 400 && strcmp(why.code, code) == 0 && why.param &&
           strcmp(why.param, param) == 0;
}

static void test_fields(void)
{
    pn_fr_request req;
    pn_fr_refusal why;
    const char *const a[] = { "times", "0.25, 0.5 ,0.75", "model", "rife-4.25", "scale", "0.5",
                              "stream", "true", "response_format", "b64_json", NULL };
    CHECK(parse(a, 1, 1, &req, &why) == 0 && req.n_times == 3 && req.times[0] == 0.25f &&
          req.times[1] == 0.5f && req.times[2] == 0.75f, "A: times list with spaces");
    CHECK(req.scale == 0.5f && req.stream && strcmp(req.model, "rife-4.25") == 0 && req.png0.len == g_n0 &&
          req.png1.len == g_n1, "A: scale, stream, model, the two files");
    const char *const n[] = { "n", "3", NULL };
    CHECK(parse(n, 1, 1, &req, &why) == 0 && req.n_times == 3 && req.times[0] == 0.25f &&
          req.times[1] == 0.5f && req.times[2] == 0.75f, "A: n = 3 -> 0.25, 0.5, 0.75");
    CHECK(req.scale == 1.0f && !req.stream && req.model[0] == '\0', "A: defaults scale 1, no stream, no model");
    const char *const fmt[] = { "n", "1", "scale", "1.0", "stream", "0", NULL };
    CHECK(parse(fmt, 1, 1, &req, &why) == 0 && req.times[0] == 0.5f && req.scale == 1.0f,
          "A: n 1 -> t 0.5; scale 1.0; stream 0");
}

static void test_refusals(void)
{
    const char *const ok[] = { "n", "2", NULL };
    CHECK(refused(ok, 0, 1, "missing_field", "image0"), "B: no image0");
    CHECK(refused(ok, 1, 0, "missing_field", "image1"), "B: no image1");
    const char *const both[] = { "n", "2", "times", "0.5", NULL };
    CHECK(refused(both, 1, 1, "invalid_value", "times"), "B: times and n together");
    CHECK(refused(NULL, 1, 1, "missing_field", "times"), "B: neither times nor n");
    static const char *const bad_times[] = { "0", "1", "-0.1", "1.5", "abc", "0.5x", "nan", "inf", ",,",
                                             "0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1" };
    int all = 1;
    for (size_t i = 0; i < sizeof bad_times / sizeof bad_times[0]; i++) {
        const char *const f[] = { "times", bad_times[i], NULL };
        if (!refused(f, 1, 1, "invalid_value", "times")) {
            fprintf(stderr, "    times \"%s\" was taken\n", bad_times[i]);
            all = 0;
        }
    }
    CHECK(all, "B: times 0, 1, -0.1, 1.5, abc, 0.5x, nan, inf, empty, 16 values");
    const char *const fifteen[] = { "times", "0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1", NULL };
    pn_fr_request req;
    pn_fr_refusal why;
    CHECK(parse(fifteen, 1, 1, &req, &why) == 0 && req.n_times == 15, "B: 15 times is the limit, taken");
    static const char *const bad_n[] = { "0", "16", "2x", "", "-1" };
    all = 1;
    for (size_t i = 0; i < sizeof bad_n / sizeof bad_n[0]; i++) {
        const char *const f[] = { "n", bad_n[i], NULL };
        all &= refused(f, 1, 1, "invalid_value", "n");
    }
    CHECK(all, "B: n 0, 16, 2x, empty, -1");
    const char *const scale[] = { "n", "1", "scale", "2", NULL };
    CHECK(refused(scale, 1, 1, "invalid_value", "scale"), "B: scale 2");
    const char *const url[] = { "n", "1", "response_format", "url", NULL };
    CHECK(refused(url, 1, 1, "unsupported_format", "response_format"), "B: response_format url");
    const char *const yes[] = { "n", "1", "stream", "yes", NULL };
    CHECK(refused(yes, 1, 1, "invalid_value", "stream"), "B: stream yes");
}

/* A request whose files are the given bytes. */
static pn_fr_request request_of(const void *a, size_t na, const void *b, size_t nb)
{
    pn_fr_request r;
    memset(&r, 0, sizeof r);
    r.png0 = (pn_mp_span){ a, na };
    r.png1 = (pn_mp_span){ b, nb };
    return r;
}

static int load_refused(const pn_fr_request *r, int max_side, const char *code, const char *param)
{
    pn_fr_frames f;
    pn_fr_refusal why = { 0 };
    int rc = pn_fr_frames_load(r, max_side, &f, &why);
    if (rc == 0)
        pn_fr_frames_free(&f);
    return rc == -1 && strcmp(why.code, code) == 0 && strcmp(why.param, param) == 0 && f.rgb0 == NULL;
}

static void test_frames(void)
{
    pn_fr_request r = request_of(g_png0, g_n0, g_png1, g_n1);
    pn_fr_frames f;
    pn_fr_refusal why;
    uint8_t *src0 = ft_frame(12, 8, 1), *src1 = ft_frame(12, 8, 2);
    CHECK(pn_fr_frames_load(&r, 0, &f, &why) == 0 && f.width == 12 && f.height == 8 &&
          memcmp(f.rgb0, src0, 12 * 8 * 3) == 0 && memcmp(f.rgb1, src1, 12 * 8 * 3) == 0,
          "C: both keyframes decode to the source pixels");
    pn_fr_frames_free(&f);
    free(src0);
    free(src1);
    pn_fr_request text = request_of("GIF89a not a png at all.", 24, g_png1, g_n1);
    CHECK(load_refused(&text, 0, "invalid_image", "image0"), "C: image0 not a PNG");
    size_t nw = 0;
    unsigned char *wide = ft_png(13, 8, 2, &nw);
    pn_fr_request mism = request_of(g_png0, g_n0, wide, nw);
    CHECK(load_refused(&mism, 0, "size_mismatch", "image1"), "C: sizes differ");
    CHECK(load_refused(&r, 11, "image_too_large", "image0"), "C: a side over the model's limit");
    CHECK(pn_fr_frames_load(&r, 12, &f, &why) == 0, "C: a side at the limit is taken");
    pn_fr_frames_free(&f);
    unsigned char *huge = malloc(g_n0);
    memcpy(huge, g_png0, g_n0);
    huge[16] = 0, huge[17] = 0x01, huge[18] = 0x86, huge[19] = 0xa0;   /* width 100000 in the header */
    pn_fr_request big = request_of(g_png0, g_n0, huge, g_n0);
    CHECK(load_refused(&big, 0, "image_too_large", "image1"), "C: a header claiming 100000 px is refused");
    pn_fr_request cut = request_of(g_png0, g_n0 / 2, g_png1, g_n1);
    CHECK(load_refused(&cut, 0, "invalid_image", "image0"), "C: a cut-off PNG");
    free(huge);
    free(wide);
}

static void test_reply(void)
{
    const char png[] = "\x89PNG-ish";
    char *b64 = pn_base64_encode((const unsigned char *)png, sizeof png - 1);
    pn_fr_frame_out frames[2] = { { 0.25f, b64 }, { 0.75f, b64 } };
    pn_fr_timings tm = { -1.0, 0.125, 0.0625 };
    char *body = pn_fr_response_body(frames, 2, &tm, 1700000000);
    jr_value *root = body ? jr_parse(body) : NULL;
    const jr_value *data = jr_object_get(root, "data");
    const jr_value *d1 = jr_array_get(data, 1);
    size_t n = 0;
    unsigned char *dec = pn_base64_decode(jr_as_string(jr_object_get(d1, "b64_json")), &n);
    CHECK(root && jr_array_len(data) == 2 && jr_as_number(jr_object_get(d1, "t"), 0) == 0.75 && dec &&
          n == sizeof png - 1 && memcmp(dec, png, n) == 0, "D: data[i] {t, b64_json}");
    const jr_value *tj = jr_object_get(root, "timings");
    CHECK(tj && !jr_object_get(tj, "head_s") && jr_as_number(jr_object_get(tj, "flow_s"), 0) == 0.125 &&
          jr_as_number(jr_object_get(tj, "png_s"), 0) == 0.0625, "D: timings, head_s omitted when unknown");
    CHECK(jr_as_number(jr_object_get(jr_object_get(root, "usage"), "frames"), 0) == 2 &&
          jr_as_number(jr_object_get(root, "created"), 0) == 1700000000, "D: usage.frames, created");
    free(dec);
    jr_free(root);
    free(body);
    tm.head_s = 0.5;
    body = pn_fr_response_body(frames, 1, &tm, 1);
    CHECK(body && strstr(body, "\"timings\":{\"head_s\":0.500000,"), "D: head_s when the backend reports it");
    free(body);
    char *ev = pn_fr_progress_event(2, 5);
    CHECK(ev && strcmp(ev, "{\"step\":2,\"of\":5,\"stage\":\"interpolate\"}") == 0, "D: progress event");
    free(ev);
    ev = pn_fr_error_event("server_error", "server_error", "the \"die\" fell over");
    CHECK(ev && strcmp(ev, "{\"error\":{\"message\":\"the \\\"die\\\" fell over\",\"type\":\"server_error\","
                           "\"code\":\"server_error\"}}") == 0, "D: error event, message escaped");
    free(ev);
    CHECK(pn_fr_response_body(frames, 0, &tm, 1) == NULL, "D: no frames, no body");
    free(b64);
}

int main(void)
{
    printf("test_frames_request\n");
    g_png0 = ft_png(12, 8, 1, &g_n0);
    g_png1 = ft_png(12, 8, 2, &g_n1);
    if (!g_png0 || !g_png1) {
        fprintf(stderr, "  FAIL: fixture PNGs\n");
        return 1;
    }
    test_fields();
    test_refusals();
    test_frames();
    test_reply();
    free(g_png0);
    free(g_png1);
    printf(g_failed ? "FAILED: %d\n" : "all passed\n", g_failed);
    return g_failed ? 1 : 0;
}
