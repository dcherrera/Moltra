/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_music_request.c — the POST /v1/audio/generations wire half (src/serve/music_request.c)
 *
 *   A. defaults: prompt only -> n 1, plan on, flac, json, no stream, everything else auto;
 *   B. every field read back; JSON null reads as absent;
 *   C. refusals, each naming its field: missing / empty / long prompt, duration, bpm,
 *      time_signature (5), seed (negative, fractional, above 2^53), n, steps, shift, key,
 *      language, response_format, output, binary with n > 1 or with stream, wrong types;
 *   D. key vocabulary: "F# minor", "Bb major", the Unicode sharp / flat; "H major" and
 *      "C dorian" refused;
 *   E. the json body parses back with the songs' base64, seeds, durations, plan and usage;
 *      progress and error events are JSON objects with their fields.
 *
 * Red proof (by hand): drop the time_sig == 5 check and C fails; skip the b64 in the body and
 * E fails.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/serve/base64.h"
#include "../src/serve/json_reader.h"
#include "../src/serve/music_request.h"

static int g_failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_failed++; \
    } else { \
        printf("  ok: %s\n", (msg)); \
    } \
} while (0)

/* Parse body; 1 when it parsed. The request is freed unless keep. */
static int parses(const char *body, pn_mu_request *req, pn_mu_refusal *why)
{
    return pn_mu_request_parse(body, req, why) == 0;
}

/* 1 when body is refused with this status and param. */
static int refused(const char *body, int status, const char *param)
{
    pn_mu_request req;
    pn_mu_refusal why;
    if (parses(body, &req, &why)) {
        pn_mu_request_free(&req);
        return 0;
    }
    if (why.status != status)
        return 0;
    if (!param)
        return why.param == NULL;
    return why.param && strcmp(why.param, param) == 0;
}

static void test_defaults(void)
{
    pn_mu_request r;
    pn_mu_refusal why;
    int ok = parses("{\"prompt\":\"lofi piano\"}", &r, &why);
    CHECK(ok, "A: prompt alone parses");
    if (!ok)
        return;
    CHECK(strcmp(r.prompt, "lofi piano") == 0 && strcmp(r.lyrics, "") == 0 && !r.model,
          "A: prompt kept, lyrics empty, no model");
    CHECK(r.n == 1 && r.plan && r.format == PN_MU_FMT_FLAC && !r.binary && !r.stream,
          "A: n 1, plan on, flac, json, no stream");
    CHECK(r.duration_s == 0 && r.bpm == 0 && r.time_sig == 0 && !r.key && !r.language &&
          !r.has_seed && r.steps == 0 && r.shift == 0, "A: everything else auto");
    pn_mu_request_free(&r);
}

static void test_all_fields(void)
{
    pn_mu_request r;
    pn_mu_refusal why;
    int ok = parses("{\"model\":\"acestep\",\"prompt\":\"synthwave\",\"lyrics\":\"[Verse]\\nla\","
                    "\"duration\":95.5,\"bpm\":128,\"key\":\"F# minor\",\"time_signature\":4,"
                    "\"language\":\"ja\",\"seed\":9007199254740991,\"n\":3,\"plan\":false,"
                    "\"steps\":12,\"shift\":2,\"response_format\":\"mp3\",\"output\":\"json\","
                    "\"stream\":true,\"user\":\"ignored\"}", &r, &why);
    CHECK(ok, "B: every field parses (unknown ignored)");
    if (ok) {
        CHECK(strcmp(r.model, "acestep") == 0 && strcmp(r.lyrics, "[Verse]\nla") == 0 &&
              r.duration_s == 95.5 && r.bpm == 128 && strcmp(r.key, "F# minor") == 0 &&
              r.time_sig == 4 && strcmp(r.language, "ja") == 0, "B: text and numbers");
        CHECK(r.has_seed && r.seed == 9007199254740991ull && r.n == 3 && !r.plan &&
              r.steps == 12 && r.shift == 2.0 && r.format == PN_MU_FMT_MP3 && r.stream,
              "B: seed, n, plan, steps, shift, format, stream");
        pn_mu_request_free(&r);
    }
    ok = parses("{\"prompt\":\"x\",\"lyrics\":null,\"bpm\":null,\"seed\":null,\"output\":\"binary\","
                "\"response_format\":\"wav\"}", &r, &why);
    CHECK(ok && strcmp(r.lyrics, "") == 0 && r.bpm == 0 && !r.has_seed && r.binary &&
          r.format == PN_MU_FMT_WAV, "B: null reads as absent; binary wav");
    if (ok)
        pn_mu_request_free(&r);
}

static void test_refusals(void)
{
    CHECK(refused("not json", 400, NULL), "C: not JSON");
    CHECK(refused("[1]", 400, NULL), "C: not an object");
    CHECK(refused("{\"lyrics\":\"x\"}", 400, "prompt"), "C: missing prompt");
    CHECK(refused("{\"prompt\":\"\"}", 400, "prompt"), "C: empty prompt");
    CHECK(refused("{\"prompt\":3}", 400, "prompt"), "C: prompt not a string");
    char *big = malloc(PN_MU_PROMPT_MAX_BYTES + 64);
    strcpy(big, "{\"prompt\":\"");
    memset(big + 11, 'a', PN_MU_PROMPT_MAX_BYTES + 1);
    strcpy(big + 11 + PN_MU_PROMPT_MAX_BYTES + 1, "\"}");
    CHECK(refused(big, 400, "prompt"), "C: prompt over 8192 bytes");
    free(big);
    CHECK(refused("{\"prompt\":\"x\",\"duration\":9.9}", 400, "duration"), "C: duration < 10");
    CHECK(refused("{\"prompt\":\"x\",\"duration\":600.5}", 400, "duration"), "C: duration > 600");
    CHECK(refused("{\"prompt\":\"x\",\"duration\":\"30\"}", 400, "duration"), "C: duration string");
    CHECK(refused("{\"prompt\":\"x\",\"bpm\":29}", 400, "bpm"), "C: bpm < 30");
    CHECK(refused("{\"prompt\":\"x\",\"bpm\":120.5}", 400, "bpm"), "C: bpm fractional");
    CHECK(refused("{\"prompt\":\"x\",\"time_signature\":5}", 400, "time_signature"), "C: 5/4");
    CHECK(refused("{\"prompt\":\"x\",\"time_signature\":7}", 400, "time_signature"), "C: 7/4");
    CHECK(refused("{\"prompt\":\"x\",\"seed\":-1}", 400, "seed"), "C: negative seed");
    CHECK(refused("{\"prompt\":\"x\",\"seed\":1.5}", 400, "seed"), "C: fractional seed");
    CHECK(refused("{\"prompt\":\"x\",\"seed\":1e17}", 400, "seed"), "C: seed above 2^53 - 1");
    CHECK(refused("{\"prompt\":\"x\",\"n\":5}", 400, "n"), "C: n > 4");
    CHECK(refused("{\"prompt\":\"x\",\"n\":0}", 400, "n"), "C: n 0");
    CHECK(refused("{\"prompt\":\"x\",\"steps\":21}", 400, "steps"), "C: steps > 20");
    CHECK(refused("{\"prompt\":\"x\",\"shift\":2.5}", 400, "shift"), "C: shift 2.5");
    CHECK(refused("{\"prompt\":\"x\",\"language\":\"xx\"}", 400, "language"), "C: language xx");
    CHECK(refused("{\"prompt\":\"x\",\"response_format\":\"ogg\"}", 400, "response_format"),
          "C: ogg");
    CHECK(refused("{\"prompt\":\"x\",\"output\":\"url\"}", 400, "output"), "C: output url");
    CHECK(refused("{\"prompt\":\"x\",\"output\":\"binary\",\"n\":2}", 400, "output"),
          "C: binary with n 2");
    CHECK(refused("{\"prompt\":\"x\",\"output\":\"binary\",\"stream\":true}", 400, "output"),
          "C: binary with stream");
    CHECK(refused("{\"prompt\":\"x\",\"stream\":\"yes\"}", 400, "stream"), "C: stream string");
    CHECK(refused("{\"prompt\":\"x\",\"plan\":1}", 400, "plan"), "C: plan number");
    CHECK(refused("{\"prompt\":\"x\",\"model\":5}", 400, "model"), "C: model number");
}

static void test_keys(void)
{
    const char *good[] = { "F# minor", "Bb major", "C major", "A\xE2\x99\xAF minor",
                           "E\xE2\x99\xAD major", NULL };
    const char *bad[] = { "H major", "C dorian", "c major", "C  major", "C#", "Cb# minor", NULL };
    char body[128];
    int ok = 1;
    for (int i = 0; good[i]; i++) {
        pn_mu_request r;
        pn_mu_refusal why;
        snprintf(body, sizeof body, "{\"prompt\":\"x\",\"key\":\"%s\"}", good[i]);
        if (parses(body, &r, &why))
            pn_mu_request_free(&r);
        else
            ok = 0;
    }
    CHECK(ok, "D: valid keys parse");
    ok = 1;
    for (int i = 0; bad[i]; i++) {
        snprintf(body, sizeof body, "{\"prompt\":\"x\",\"key\":\"%s\"}", bad[i]);
        ok &= refused(body, 400, "key");
    }
    CHECK(ok, "D: invalid keys refused");
}

static void test_bodies(void)
{
    const unsigned char a[] = "fLaCsong-a", b[] = "fLaCsong-b";
    pn_mu_song songs[2] = {
        { a, sizeof a - 1, 42, 30.0, 120, 4, "G major", "en" },
        { b, sizeof b - 1, 43, 31.5, 0, 0, "", "" },
    };
    char *body = pn_mu_response_body(songs, 2, PN_MU_FMT_FLAC, 777, 1700000000);
    jr_value *root = body ? jr_parse(body) : NULL;
    const jr_value *data = root ? jr_object_get(root, "data") : NULL;
    CHECK(root && jr_as_number(jr_object_get(root, "created"), 0) == 1700000000 &&
          jr_array_len(data) == 2, "E: created + two songs");
    const jr_value *s0 = jr_array_get(data, 0), *s1 = jr_array_get(data, 1);
    size_t n = 0;
    unsigned char *dec = s0 ? pn_base64_decode(jr_as_string(jr_object_get(s0, "b64_json")), &n) : NULL;
    CHECK(dec && n == sizeof a - 1 && memcmp(dec, a, n) == 0, "E: b64_json decodes to the file");
    free(dec);
    const jr_value *plan = s0 ? jr_object_get(s0, "plan") : NULL;
    CHECK(jr_as_number(jr_object_get(s0, "seed"), 0) == 42 &&
          jr_as_number(jr_object_get(s0, "duration"), 0) == 30.0 &&
          strcmp(jr_as_string(jr_object_get(s0, "format")), "flac") == 0 &&
          jr_as_number(jr_object_get(plan, "bpm"), 0) == 120 &&
          jr_as_number(jr_object_get(plan, "time_signature"), 0) == 4 &&
          strcmp(jr_as_string(jr_object_get(plan, "key")), "G major") == 0 &&
          strcmp(jr_as_string(jr_object_get(plan, "language")), "en") == 0,
          "E: seed, duration, format and plan of song 0");
    const jr_value *plan1 = s1 ? jr_object_get(s1, "plan") : NULL;
    CHECK(plan1 && jr_object_member_count(plan1) == 0 &&
          jr_as_number(jr_object_get(s1, "seed"), 0) == 43, "E: unknown plan fields omitted");
    const jr_value *usage = root ? jr_object_get(root, "usage") : NULL;
    CHECK(fabs(jr_as_number(jr_object_get(usage, "audio_seconds"), 0) - 61.5) < 1e-9 &&
          jr_as_number(jr_object_get(usage, "lm_tokens"), 0) == 777, "E: usage");
    jr_free(root);
    free(body);

    char *ev = pn_mu_progress_event("diffuse", 3, 8, 1);
    root = ev ? jr_parse(ev) : NULL;
    CHECK(root && jr_as_number(jr_object_get(root, "step"), 0) == 3 &&
          jr_as_number(jr_object_get(root, "of"), 0) == 8 &&
          strcmp(jr_as_string(jr_object_get(root, "stage")), "diffuse") == 0 &&
          jr_as_number(jr_object_get(root, "index"), -1) == 1, "E: progress event");
    jr_free(root);
    free(ev);
    ev = pn_mu_error_event("server_error", "server_error", "the \"die\" fell over");
    root = ev ? jr_parse(ev) : NULL;
    const jr_value *err = root ? jr_object_get(root, "error") : NULL;
    CHECK(err && strcmp(jr_as_string(jr_object_get(err, "message")), "the \"die\" fell over") == 0,
          "E: error event escapes its message");
    jr_free(root);
    free(ev);
    CHECK(strcmp(pn_mu_format_mime(PN_MU_FMT_MP3), "audio/mpeg") == 0 &&
          strcmp(pn_mu_format_mime(PN_MU_FMT_WAV), "audio/wav") == 0 &&
          strcmp(pn_mu_format_mime(PN_MU_FMT_FLAC), "audio/flac") == 0, "E: content types");
}

int main(void)
{
    printf("test_music_request\n");
    test_defaults();
    test_all_fields();
    test_refusals();
    test_keys();
    test_bodies();
    if (g_failed) {
        printf("test_music_request: %d FAILED\n", g_failed);
        return 1;
    }
    printf("test_music_request: all passed\n");
    return 0;
}
