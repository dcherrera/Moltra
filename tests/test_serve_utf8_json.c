/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_serve_utf8_json.c
 * @brief The serve never puts invalid UTF-8 in a JSON response, whatever bytes
 *        the sampled tokens decode to.
 *
 * A byte-fallback token (<0x94>) can be part of a character or never become
 * one.  Raw, it makes the response invalid JSON and strict clients reject it.
 * Covered here, through the real serve pieces (emitter, JSON writer, canonical
 * tool-argument stream), with synthetic byte sequences:
 *   (a) a character split across two or more stream chunks comes out whole and
 *       byte-identical, never as two broken deltas;
 *   (b) one that never completes (lone 0x94, truncated 3- and 4-byte
 *       sequences, cut by </think>, a stop string or a tool call) becomes
 *       U+FFFD;
 *   (c) overlong, surrogate and above-U+10FFFF encodings become U+FFFD per
 *       maximal subpart (the bytes Python's errors="replace" gives).
 * Every streamed delta is wrapped in an OpenAI chunk and every final text in a
 * response body; each must be strict UTF-8 (an oracle written apart from the
 * code under test) and parse as JSON.
 *
 * @status Complete.
 * @issues None
 * @todo None
 */

#include "lib/test.h"
#include "../src/serve/json_canonical_stream.h"
#include "../src/serve/json_reader.h"
#include "../src/serve/json_writer.h"
#include "../src/serve/serve_emitter.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FFFD "\xEF\xBF\xBD"

/* Strict UTF-8 by decoding each code point and range-checking it (the code
 * under test classifies by lead-byte tables instead). */
static bool utf8_strict(const char *text, size_t n)
{
    const unsigned char *s = (const unsigned char *)text;
    size_t i = 0;
    while (i < n) {
        unsigned c = s[i];
        if (c < 0x80) { i++; continue; }
        int extra;
        uint32_t cp, min;
        if ((c & 0xE0) == 0xC0)      { extra = 1; cp = c & 0x1F; min = 0x80; }
        else if ((c & 0xF0) == 0xE0) { extra = 2; cp = c & 0x0F; min = 0x800; }
        else if ((c & 0xF8) == 0xF0) { extra = 3; cp = c & 0x07; min = 0x10000; }
        else return false;
        if (i + (size_t)extra >= n) return false;
        for (int j = 1; j <= extra; j++) {
            if ((s[i + j] & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (s[i + j] & 0x3F);
        }
        if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
        i += (size_t)extra + 1;
    }
    return true;
}

/* Wrap `text` the way the serve does (jw_string inside an object), and check
 * the JSON is strict UTF-8, parses, and round-trips to `want` when given. */
static bool wire_ok(const char *field, const char *text, const char *want)
{
    json_writer jw;
    if (!jw_init(&jw)) return false;
    jw_raw(&jw, "{\"");
    jw_raw(&jw, field);
    jw_raw(&jw, "\":");
    jw_string(&jw, text);
    jw_raw(&jw, "}");
    bool ok = !jw.oom && utf8_strict(jw.data, jw.len);
    jr_value *root = ok ? jr_parse(jw.data) : NULL;
    ok = root != NULL;
    if (ok && want) ok = strcmp(jr_as_string(jr_object_get(root, field)), want) == 0;
    if (!ok) fprintf(stderr, "    bad JSON for %s: %s\n", field, jw.data);
    jr_free(root);
    jw_free(&jw);
    return ok;
}

/* ---------- (1) JSON writer: every string it writes is valid UTF-8 ---------- */

typedef struct { const char *in; const char *want; } repair_case;

static const repair_case REPAIR_CASES[] = {
    { "\x94",                     FFFD },
    { "a\x94" "b",                "a" FFFD "b" },
    { "\xE2\x82",                 FFFD },              /* truncated 3-byte */
    { "\xE2\x82" "A",             FFFD "A" },
    { "\xF0\x9F\x98",             FFFD },              /* truncated 4-byte */
    { "\xC3",                     FFFD },
    { "\xE2\xC3\xA9",             FFFD "\xC3\xA9" },   /* lead cut by a lead */
    { "\xC0\xAF",                 FFFD FFFD },         /* overlong '/' */
    { "\xE0\x80\x80",             FFFD FFFD FFFD },    /* overlong NUL */
    { "\xED\xA0\x80",             FFFD FFFD FFFD },    /* surrogate U+D800 */
    { "\xF4\x90\x80\x80",         FFFD FFFD FFFD FFFD },   /* > U+10FFFF */
    { "\xF8\x88\x80\x80\x80",     FFFD FFFD FFFD FFFD FFFD },
    /* well-formed: byte-identical */
    { "a\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80", "a\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80" },
    { "\xF4\x8F\xBF\xBF\xEF\xBF\xBF", "\xF4\x8F\xBF\xBF\xEF\xBF\xBF" },
};

static void test_json_writer_repairs_strings(void)
{
    for (size_t i = 0; i < sizeof(REPAIR_CASES) / sizeof(REPAIR_CASES[0]); i++) {
        const repair_case *c = &REPAIR_CASES[i];
        json_writer jw;
        ASSERT_TRUE(jw_init(&jw));
        jw_string(&jw, c->in);
        char want[64];
        snprintf(want, sizeof(want), "\"%s\"", c->want);
        if (strcmp(jw.data, want) != 0) fprintf(stderr, "    case %zu wrong\n", i);
        ASSERT_STR_EQ(jw.data, want);
        jw_free(&jw);
        ASSERT_TRUE(wire_ok("content", c->in, c->want));
    }
}

/* ---------- (2) the stream emitter ---------- */

/* Collects every delta per channel and checks each one on the wire. */
typedef struct {
    char reasoning[512];
    char content[512];
    int  n_bad_deltas;
    bool content_seen;
    int  n_reasoning_after_content;   /* reasoning must all precede the answer */
    bool tool_seen;
    int  n_text_after_tool;           /* ...and the answer, a tool call */
} delta_log;

static void log_tool_bytes(const char *bytes, size_t n, void *ud)
{
    (void)bytes; (void)n;
    ((delta_log *)ud)->tool_seen = true;
}

static void log_delta(const char *text, int is_reasoning,
                      const sg_token_logprob *const *lps, int n_lps, void *ud)
{
    (void)lps; (void)n_lps;
    delta_log *log = ud;
    char *dst = is_reasoning ? log->reasoning : log->content;
    if (log->tool_seen) log->n_text_after_tool++;
    if (!is_reasoning) log->content_seen = true;
    else if (log->content_seen) log->n_reasoning_after_content++;
    if (strlen(dst) + strlen(text) < sizeof(log->content)) strcat(dst, text);
    if (!wire_ok(is_reasoning ? "reasoning_content" : "content", text, text))
        log->n_bad_deltas++;
}

/* Feed `pieces` (NULL-terminated) into a fresh emitter, flush, and check the
 * deltas and the final channels (the non-streaming message). */
static void run_emitter(const char *const *pieces, char **stops, int n_stop,
                        bool think_token, const char *want_reasoning,
                        const char *want_content)
{
    delta_log log = { {0}, {0}, 0, false, 0, false, 0 };
    emitter em;
    em_init(&em, log_delta, &log, stops, n_stop, false, TC_DIALECT_QWEN_XML);
    em_set_tool_tap(&em, log_tool_bytes, &log);
    if (think_token) em_set_think_close_token(&em);
    for (int i = 0; pieces[i]; i++) em_feed(&em, pieces[i]);
    em_flush(&em);
    ASSERT_INT_EQ(log.n_bad_deltas, 0);
    ASSERT_INT_EQ(log.n_reasoning_after_content, 0);
    ASSERT_INT_EQ(log.n_text_after_tool, 0);
    ASSERT_STR_EQ(log.reasoning, want_reasoning);
    ASSERT_STR_EQ(log.content, want_content);
    ASSERT_STR_EQ(em.reasoning.data ? em.reasoning.data : "", want_reasoning);
    ASSERT_STR_EQ(em.content.data ? em.content.data : "", want_content);
    ASSERT_TRUE(wire_ok("reasoning_content", em.reasoning.data ? em.reasoning.data : "",
                        want_reasoning));
    ASSERT_TRUE(wire_ok("content", em.content.data ? em.content.data : "", want_content));
    em_free(&em);
}

static const char MIXED[] = "a\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80z";   /* a é € 😀 z */

/* (a) Every character split at every byte, in both channels and both think
 * modes, comes out whole: no broken delta, byte-identical text. */
static void test_split_characters_come_through_whole(void)
{
    size_t n = strlen(MIXED);
    char bytes[sizeof(MIXED)][2];
    const char *pieces[sizeof(MIXED) + 3];
    for (int mode = 0; mode < 2; mode++) {
        /* reasoning: one byte per piece, then the close */
        for (size_t i = 0; i < n; i++) {
            bytes[i][0] = MIXED[i];
            bytes[i][1] = '\0';
            pieces[i] = bytes[i];
        }
        pieces[n] = "</think>";
        pieces[n + 1] = NULL;
        run_emitter(pieces, NULL, 0, mode == 1, MIXED, "");
        /* content: the close first, then one byte per piece */
        pieces[0] = "</think>";
        for (size_t i = 0; i < n; i++) pieces[i + 1] = bytes[i];
        pieces[n + 1] = NULL;
        run_emitter(pieces, NULL, 0, mode == 1, "", MIXED);
    }
    /* every two-way split point of the content */
    for (size_t cut = 1; cut < n; cut++) {
        char head[sizeof(MIXED)], tail[sizeof(MIXED)];
        memcpy(head, MIXED, cut);
        head[cut] = '\0';
        strcpy(tail, MIXED + cut);
        const char *two[] = { "</think>", head, tail, NULL };
        run_emitter(two, NULL, 0, false, "", MIXED);
    }
}

/* (b) Sequences that never complete become U+FFFD, wherever the stream ends
 * them: end of turn, </think>, a stop string, a tool call, a following byte. */
static void test_incomplete_sequences_become_replacement(void)
{
    const char *lone[] = { "</think>", "x", "\x94", "y", NULL };
    run_emitter(lone, NULL, 0, false, "", "x" FFFD "y");

    const char *end3[] = { "</think>", "ab", "\xE2\x82", NULL };
    run_emitter(end3, NULL, 0, false, "", "ab" FFFD);

    const char *end4[] = { "</think>", "\xF0\x9F", "\x98", NULL };
    run_emitter(end4, NULL, 0, false, "", FFFD);

    const char *cut_by_ascii[] = { "</think>", "\xE2\x82", "A", NULL };
    run_emitter(cut_by_ascii, NULL, 0, false, "", FFFD "A");

    for (int mode = 0; mode < 2; mode++) {
        const char *cut_by_close[] = { "x\xF0\x9F\x98", "</think>", "ok", NULL };
        run_emitter(cut_by_close, NULL, 0, mode == 1, "x" FFFD, "ok");
        const char *end_in_think[] = { "x", "\xE2", NULL };
        run_emitter(end_in_think, NULL, 0, mode == 1, "x" FFFD, "");
    }

    char *stops[] = { "STOP" };
    const char *cut_by_stop[] = { "</think>", "a\xE2\x82", "STOP", "more", NULL };
    run_emitter(cut_by_stop, stops, 1, false, "", "a" FFFD);

    const char *cut_by_tool[] = { "</think>", "a\xE2\x82", "<tool_call>{}", NULL };
    run_emitter(cut_by_tool, NULL, 0, false, "", "a" FFFD);
}

/* (c) Overlong, surrogate and out-of-range encodings, whole or split. */
static void test_ill_formed_encodings_become_replacement(void)
{
    const char *overlong[] = { "</think>", "\xC0", "\xAF", NULL };
    run_emitter(overlong, NULL, 0, false, "", FFFD FFFD);

    const char *overlong3[] = { "</think>", "\xE0\x80\x80", NULL };
    run_emitter(overlong3, NULL, 0, false, "", FFFD FFFD FFFD);

    const char *surrogate[] = { "</think>", "\xED", "\xA0", "\x80", NULL };
    run_emitter(surrogate, NULL, 0, false, "", FFFD FFFD FFFD);

    const char *too_big[] = { "</think>", "\xF4\x90", "\x80\x80", NULL };
    run_emitter(too_big, NULL, 0, false, "", FFFD FFFD FFFD FFFD);

    const char *max_ok[] = { "</think>", "\xF4\x8F", "\xBF\xBF", NULL };
    run_emitter(max_ok, NULL, 0, false, "", "\xF4\x8F\xBF\xBF");
}

/* ---------- (3) the canonical tool-argument stream ---------- */

/* Feed `json` one byte at a time; the canonical bytes must equal jr_to_json of
 * the whole text (the streamed arguments contract) and be strict UTF-8. */
static void check_canonical_bytewise(const char *json, const char *want_value)
{
    jcs_parser p;
    ASSERT_TRUE(jcs_init(&p, NULL));
    for (size_t i = 0; json[i]; i++) jcs_feed(&p, json + i, 1);
    ASSERT_INT_EQ(p.status, JCS_DONE);

    jr_value *root = jr_parse(json);
    ASSERT_NOT_NULL(root);
    json_writer whole;
    ASSERT_TRUE(jw_init(&whole));
    jr_to_json(root, &whole);
    ASSERT_STR_EQ(p.out.data, whole.data);
    ASSERT_TRUE(utf8_strict(p.out.data, p.out.len));

    char want[128];
    snprintf(want, sizeof(want), "{\"a\":\"%s\"}", want_value);
    ASSERT_STR_EQ(p.out.data, want);
    /* the arguments ride inside another JSON string on the wire */
    ASSERT_TRUE(wire_ok("arguments", p.out.data, p.out.data));
    jw_free(&whole);
    jr_free(root);
    jcs_free(&p);
}

static void test_tool_arguments_stream_valid_utf8(void)
{
    check_canonical_bytewise("{\"a\":\"\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80\"}",
                             "\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80");
    check_canonical_bytewise("{\"a\":\"x\x94y\"}", "x" FFFD "y");
    check_canonical_bytewise("{\"a\":\"x\xE2\x82\"}", "x" FFFD);
    check_canonical_bytewise("{\"a\":\"\xF0\x9F\x98\\n\"}", FFFD "\\n");
    check_canonical_bytewise("{\"a\":\"\xED\xA0\x80\"}", FFFD FFFD FFFD);
    check_canonical_bytewise("{\"a\":\"\xE2\x82\\u0041\"}", FFFD "A");
}

int main(void)
{
    printf("\n=== serve: valid UTF-8 in every JSON string ===\n\n");
    RUN_TEST(json_writer_repairs_strings);
    RUN_TEST(split_characters_come_through_whole);
    RUN_TEST(incomplete_sequences_become_replacement);
    RUN_TEST(ill_formed_encodings_become_replacement);
    RUN_TEST(tool_arguments_stream_valid_utf8);
    TEST_REPORT();
    return __ft_failed == 0 ? 0 : 1;
}
