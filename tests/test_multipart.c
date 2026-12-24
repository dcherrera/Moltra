/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_multipart.c — the bounded multipart/form-data parser (src/serve/multipart.c) and the
 * transcription request / response bodies built on it (src/serve/transcription_request.c)
 *
 *   A. boundary from Content-Type: plain, quoted, missing, too long, not multipart;
 *   B. a well-formed form (binary file data holding CRLF and "--", a preamble, quoted and
 *      bare names) splits into the exact bytes of each part;
 *   C. refusals: no closing boundary, a part cut mid-data, headers past the limit, a part
 *      without a name, more parts than the limit;
 *   D. transcription fields: defaults, every response_format, srt/vtt/timestamps/temperature
 *      refused, ISO codes and names mapped to the model's language names, size cap -> 413;
 *   E. response bodies: json, text, verbose_json and the two SSE events, escaped.
 *
 * Red proof (by hand): keep the delimiter's leading CRLF in the part data (multipart.c
 * pn_mp_parse: data.len = next - data + 2) and case B fails; drop the quoted branch of
 * pn_mp_boundary and case A fails.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/serve/multipart.h"
#include "../src/serve/transcription_request.h"

static int g_failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_failed++; \
    } else { \
        printf("  ok: %s\n", (msg)); \
    } \
} while (0)

/* Builds a body: parts given as (name, filename or NULL, data, data_len). */
typedef struct {
    char  *buf;
    size_t len, cap;
} body_buf;

static void put(body_buf *b, const void *p, size_t n)
{
    if (b->len + n + 1 > b->cap) {
        b->cap = (b->len + n + 1) * 2;
        b->buf = realloc(b->buf, b->cap);
    }
    memcpy(b->buf + b->len, p, n);
    b->len += n;
    b->buf[b->len] = '\0';
}

static void puts_(body_buf *b, const char *s) { put(b, s, strlen(s)); }

static void add_part(body_buf *b, const char *boundary, const char *name, const char *filename,
                     const void *data, size_t n)
{
    puts_(b, "--");
    puts_(b, boundary);
    puts_(b, "\r\nContent-Disposition: form-data; name=\"");
    puts_(b, name);
    puts_(b, "\"");
    if (filename) {
        puts_(b, "; filename=\"");
        puts_(b, filename);
        puts_(b, "\"\r\nContent-Type: audio/wav");
    }
    puts_(b, "\r\n\r\n");
    put(b, data, n);
    puts_(b, "\r\n");
}

static void close_body(body_buf *b, const char *boundary)
{
    puts_(b, "--");
    puts_(b, boundary);
    puts_(b, "--\r\n");
}

static void test_boundary(void)
{
    char out[PN_MP_MAX_BOUNDARY + 1];
    CHECK(pn_mp_boundary("multipart/form-data; boundary=abc123", out) == 0 &&
          strcmp(out, "abc123") == 0, "A: plain boundary");
    CHECK(pn_mp_boundary("Multipart/Form-Data; charset=utf-8; boundary=\"a b;c\"", out) == 0 &&
          strcmp(out, "a b;c") == 0, "A: quoted boundary after another parameter");
    CHECK(pn_mp_boundary("multipart/form-data", out) == PN_MP_NO_BOUNDARY, "A: no boundary");
    CHECK(pn_mp_boundary("application/json; boundary=x", out) == PN_MP_NO_BOUNDARY,
          "A: not multipart");
    char longb[120] = "multipart/form-data; boundary=";
    memset(longb + strlen(longb), 'x', 71);
    CHECK(pn_mp_boundary(longb, out) == PN_MP_NO_BOUNDARY, "A: 71-char boundary refused");
    CHECK(pn_mp_boundary(NULL, out) == PN_MP_NO_BOUNDARY, "A: no Content-Type");
}

static const char k_file[] = "RIFF\r\n--not-the-boundary\r\n\0\x01\xff--b0undary";

static void test_well_formed(void)
{
    body_buf b = {0};
    puts_(&b, "preamble to ignore\r\n");
    add_part(&b, "B0undary", "file", "x.wav", k_file, sizeof k_file - 1);
    add_part(&b, "B0undary", "model", NULL, "qwen3-asr", 9);
    add_part(&b, "B0undary", "prompt", NULL, "", 0);
    close_body(&b, "B0undary");
    pn_mp_form form;
    int rc = pn_mp_parse(b.buf, b.len, "B0undary", &form);
    CHECK(rc == PN_MP_OK && form.n_parts == 3, "B: three parts");
    const pn_mp_part *f = pn_mp_find(&form, "file");
    size_t want = sizeof k_file - 1;
    CHECK(f && f->data.len == want && memcmp(f->data.ptr, k_file, sizeof k_file - 1) == 0,
          "B: file bytes exact (CRLF, -- and NUL inside)");
    CHECK(f && pn_mp_span_is(f->filename, "x.wav") && pn_mp_span_is(f->content_type, "audio/wav"),
          "B: filename and content type");
    const pn_mp_part *m = pn_mp_find(&form, "model");
    CHECK(m && pn_mp_span_is(m->data, "qwen3-asr") && !m->filename.ptr, "B: text field");
    const pn_mp_part *p = pn_mp_find(&form, "prompt");
    CHECK(p && p->data.len == 0, "B: empty field");
    free(b.buf);
}

static void test_refusals(void)
{
    body_buf b = {0};
    add_part(&b, "zz", "file", "a.wav", "abc", 3);
    pn_mp_form form;
    CHECK(pn_mp_parse(b.buf, b.len, "zz", &form) == PN_MP_TRUNCATED, "C: no closing boundary");
    CHECK(pn_mp_parse(b.buf, b.len - 6, "zz", &form) == PN_MP_TRUNCATED, "C: cut mid-data");
    CHECK(pn_mp_parse("garbage", 7, "zz", &form) == PN_MP_TRUNCATED, "C: no delimiter at all");
    free(b.buf);

    body_buf h = {0};
    puts_(&h, "--zz\r\nContent-Disposition: form-data; name=\"a\"\r\nX-Pad: ");
    for (int i = 0; i < PN_MP_MAX_HEADER; i++)
        puts_(&h, "y");
    puts_(&h, "\r\n\r\nv\r\n--zz--\r\n");
    CHECK(pn_mp_parse(h.buf, h.len, "zz", &form) == PN_MP_BAD_HEADERS, "C: oversized headers");
    free(h.buf);

    const char *noname = "--zz\r\nContent-Disposition: form-data\r\n\r\nv\r\n--zz--\r\n";
    CHECK(pn_mp_parse(noname, strlen(noname), "zz", &form) == PN_MP_NO_NAME, "C: part without name");

    body_buf many = {0};
    for (int i = 0; i <= PN_MP_MAX_PARTS; i++)
        add_part(&many, "zz", "f", NULL, "v", 1);
    close_body(&many, "zz");
    CHECK(pn_mp_parse(many.buf, many.len, "zz", &form) == PN_MP_TOO_MANY_PARTS, "C: too many parts");
    free(many.buf);
    CHECK(pn_mp_parse("--zz--\r\n", 8, "zz", &form) == PN_MP_TRUNCATED, "C: no parts");
}

/* A form with a file and the given extra (name, value) fields. */
static int parse_tx(const char **fields, int n_fields, size_t max_bytes, pn_tx_request *req,
                    pn_tx_refusal *why)
{
    body_buf b = {0};
    add_part(&b, "q", "file", "a.wav", "RIFFdata", 8);
    for (int i = 0; i < n_fields; i++)
        add_part(&b, "q", fields[2 * i], NULL, fields[2 * i + 1], strlen(fields[2 * i + 1]));
    close_body(&b, "q");
    pn_mp_form form;
    int rc = pn_mp_parse(b.buf, b.len, "q", &form);
    if (rc == 0)
        rc = pn_tx_request_parse(&form, max_bytes, req, why);
    free(b.buf);   /* the request's file span is not read after this */
    return rc;
}

static void test_transcription_fields(void)
{
    pn_tx_request req;
    pn_tx_refusal why;
    CHECK(parse_tx(NULL, 0, 1000, &req, &why) == 0 && req.format == PN_TX_FORMAT_JSON &&
          !req.stream && !req.language && req.model[0] == '\0', "D: defaults");
    const char *f1[] = { "model", "m1", "language", "EN", "prompt", "Kubernetes, Argus",
                         "response_format", "verbose_json", "stream", "true", "temperature", "0.0" };
    CHECK(parse_tx(f1, 6, 1000, &req, &why) == 0 && strcmp(req.model, "m1") == 0 &&
          req.language && strcmp(req.language, "English") == 0 &&
          strcmp(req.prompt, "Kubernetes, Argus") == 0 && req.format == PN_TX_FORMAT_VERBOSE_JSON &&
          req.stream, "D: every field read");
    const char *f2[] = { "response_format", "text" };
    CHECK(parse_tx(f2, 1, 1000, &req, &why) == 0 && req.format == PN_TX_FORMAT_TEXT, "D: text");
    const char *srt[] = { "response_format", "srt" };
    CHECK(parse_tx(srt, 1, 1000, &req, &why) != 0 && why.status == 400 &&
          strcmp(why.param, "response_format") == 0, "D: srt refused");
    const char *ts[] = { "timestamp_granularities[]", "word" };
    CHECK(parse_tx(ts, 1, 1000, &req, &why) != 0 && strcmp(why.code, "unsupported_parameter") == 0,
          "D: timestamps refused");
    const char *temp[] = { "temperature", "0.7" };
    CHECK(parse_tx(temp, 1, 1000, &req, &why) != 0 && strcmp(why.param, "temperature") == 0,
          "D: temperature > 0 refused");
    const char *lang[] = { "language", "xx" };
    CHECK(parse_tx(lang, 1, 1000, &req, &why) != 0 && strcmp(why.param, "language") == 0,
          "D: unsupported language refused");
    CHECK(parse_tx(NULL, 0, 4, &req, &why) != 0 && why.status == 413, "D: file over the cap -> 413");
    CHECK(pn_tx_language_name("yue") && strcmp(pn_tx_language_name("yue"), "Cantonese") == 0 &&
          strcmp(pn_tx_language_name("fil"), "Filipino") == 0 &&
          strcmp(pn_tx_language_name("japanese"), "Japanese") == 0 && !pn_tx_language_name(""),
          "D: language names");
    pn_mp_form empty = { .n_parts = 0 };
    CHECK(pn_tx_request_parse(&empty, 1000, &req, &why) != 0 && strcmp(why.param, "file") == 0,
          "D: missing file refused");
}

static void test_response_bodies(void)
{
    pn_tx_request req = { .format = PN_TX_FORMAT_JSON };
    pn_tx_output out = { "He said \"hi\"\n", "English", 2.5, 7 };
    const char *ct = NULL;
    char *j = pn_tx_response_body(&req, &out, &ct);
    CHECK(j && strcmp(ct, "application/json") == 0 &&
          strcmp(j, "{\"text\":\"He said \\\"hi\\\"\\n\",\"usage\":{\"type\":\"duration\","
                    "\"seconds\":2.500,\"output_tokens\":7}}") == 0, "E: json");
    free(j);
    req.format = PN_TX_FORMAT_TEXT;
    char *t = pn_tx_response_body(&req, &out, &ct);
    CHECK(t && strncmp(ct, "text/plain", 10) == 0 && strcmp(t, "He said \"hi\"\n\n") == 0, "E: text");
    free(t);
    req.format = PN_TX_FORMAT_VERBOSE_JSON;
    char *v = pn_tx_response_body(&req, &out, &ct);
    CHECK(v && strstr(v, "\"task\":\"transcribe\",\"language\":\"english\",\"duration\":2.500,") == v + 1,
          "E: verbose_json");
    free(v);
    char *d = pn_tx_delta_event("Hel");
    CHECK(d && strcmp(d, "{\"type\":\"transcript.text.delta\",\"delta\":\"Hel\"}") == 0, "E: delta");
    free(d);
    char *done = pn_tx_done_event(&out);
    CHECK(done && strncmp(done, "{\"type\":\"transcript.text.done\",\"text\":", 38) == 0 &&
          strstr(done, "\"output_tokens\":7"), "E: done");
    free(done);
}

int main(void)
{
    printf("test_multipart\n");
    test_boundary();
    test_well_formed();
    test_refusals();
    test_transcription_fields();
    test_response_bodies();
    if (g_failed) {
        printf("test_multipart: %d FAILED\n", g_failed);
        return 1;
    }
    printf("test_multipart: all passed\n");
    return 0;
}
