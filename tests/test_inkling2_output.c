/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_inkling2_output.c
 * @brief Inkling 2's output through the serve: the stream emitter's reasoning / content / tool split
 *   (TC_DIALECT_INKLING2_JSON, token mode) and the call parser (tc_parse_tool_calls_diagnosed).
 *
 * Fixture streams are decoded pieces as the serve feeds them (a control token is one piece): thinking then
 * text; text with a stop string and a UTF-8 character split across pieces; one call split across pieces;
 * parallel calls after thinking; a call whose JSON is cut off (CALL_INCOMPLETE, no call); a run-on into the
 * user's turn and a turn ending inside a call's header. No control token may reach reasoning or content.
 * Red: the first stream through the default dialect's emitter leaks them (the leak check can fail).
 * @status New 2026-12-18.
 * @issues None
 * @todo None
 */
#include "lib/test.h"
#include "../src/serve/json_reader.h"
#include "../src/serve/serve_emitter.h"
#include "../src/serve/tool_calling.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MM "<|message_model|>"
#define TH "<|content_thinking|>"
#define TX "<|content_text|>"
#define IV "<|content_invoke_tool_json|>"
#define EM "<|end_message|>"

static const char *TOOLS_JSON =
    "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\","
    "\"properties\":{\"location\":{\"type\":\"string\"}}}}},"
    "{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{\"type\":\"object\","
    "\"properties\":{\"zone\":{\"type\":\"string\"}}}}}]";

typedef struct {
    char reasoning[1024], content[1024];
} sink;

static void cat(char *dst, size_t cap, const char *s)
{
    size_t n = strlen(dst);

    snprintf(dst + n, cap - n, "%s", s);
}

static void sink_cb(const char *text, int is_reasoning, const sg_token_logprob *const *lps, int n_lps, void *ud)
{
    sink *s = ud;

    (void)lps, (void)n_lps;
    if (is_reasoning)
        cat(s->reasoning, sizeof(s->reasoning), text);
    else
        cat(s->content, sizeof(s->content), text);
}

/* Feed every piece (NULL-terminated) and flush. */
static void run(emitter *em, sink *s, tc_dialect dialect, char **stops, int n_stop, const char *const *pieces)
{
    memset(s, 0, sizeof(*s));
    em_init(em, sink_cb, s, stops, n_stop, true, dialect);
    for (int i = 0; pieces[i]; i++)
        em_feed(em, pieces[i]);
    em_flush(em);
}

static int leaks(const sink *s)
{
    return strstr(s->reasoning, "<|") != NULL || strstr(s->content, "<|") != NULL;
}

/* Parse the emitter's raw tool channel; returns the call count, *kind the failure (TC_PARSE_OK if none). */
static int parse(const emitter *em, tc_tool_call **calls, tc_parse_failure *kind, char **fname)
{
    jr_value *tools = jr_parse(TOOLS_JSON);
    tc_parse_error err;
    int n = 0;

    *calls = NULL;
    if (tc_parse_tool_calls_diagnosed(em->tool.data ? em->tool.data : "", tools, TC_DIALECT_INKLING2_JSON, calls,
                                      &n, &err, NULL) != 0)
        n = -1;
    *kind = err.kind;
    *fname = err.function_name ? strdup(err.function_name) : NULL;
    tc_parse_error_free(&err);
    jr_free(tools);
    return n;
}

static const char *const THINK_THEN_TEXT[] = { MM, TH, "Add the ", "numbers.", EM, MM, TX, "2 + 2 ", "= 4.", EM, NULL };

static void test_think_then_text(void)
{
    emitter em;
    sink s;

    run(&em, &s, TC_DIALECT_INKLING2_JSON, NULL, 0, THINK_THEN_TEXT);
    ASSERT_STR_EQ(s.reasoning, "Add the numbers.");
    ASSERT_STR_EQ(s.content, "2 + 2 = 4.");
    ASSERT_TRUE(!leaks(&s));
    ASSERT_TRUE(em.tool.len == 0);
    em_free(&em);
}

static void test_stop_and_utf8_across_pieces(void)
{
    static const char *const pieces[] = { MM, TX, "caf\xc3", "\xa9 is op", "en. ST", "OP and more", EM, NULL };
    char *stops[] = { "STOP" };
    emitter em;
    sink s;

    run(&em, &s, TC_DIALECT_INKLING2_JSON, stops, 1, pieces);
    ASSERT_STR_EQ(s.content, "caf\xc3\xa9 is open. ");
    ASSERT_TRUE(em.stopped);
    ASSERT_TRUE(!leaks(&s));
    em_free(&em);
}

static void test_one_call_split(void)
{
    static const char *const pieces[] = { MM, "get_", "weather", IV, "{\"na", "me\":\"get_weather\",\"args\":{\"loca",
                                          "tion\":\"Paris\"}}", EM, NULL };
    emitter em;
    sink s;
    tc_tool_call *calls;
    tc_parse_failure kind;
    char *fname;

    run(&em, &s, TC_DIALECT_INKLING2_JSON, NULL, 0, pieces);
    ASSERT_STR_EQ(s.content, "");
    ASSERT_INT_EQ(parse(&em, &calls, &kind, &fname), 1);
    ASSERT_INT_EQ((int)kind, (int)TC_PARSE_OK);
    ASSERT_STR_EQ(calls[0].name, "get_weather");
    ASSERT_STR_EQ(calls[0].arguments, "{\"location\":\"Paris\"}");
    tc_tool_calls_free(calls, 1);
    free(fname);
    em_free(&em);
}

static void test_parallel_calls_after_thinking(void)
{
    static const char *const pieces[] = { MM, TH, "Two lookups.", EM,
                                          MM, "get_weather", IV, "{\"name\":\"get_weather\",\"args\":{\"location\":\"Oslo\"}}", EM,
                                          MM, "get_time", IV, "{\"name\":\"get_time\",\"args\":{\"zone\":\"CET\"}}", EM, NULL };
    emitter em;
    sink s;
    tc_tool_call *calls;
    tc_parse_failure kind;
    char *fname;

    run(&em, &s, TC_DIALECT_INKLING2_JSON, NULL, 0, pieces);
    ASSERT_STR_EQ(s.reasoning, "Two lookups.");
    ASSERT_STR_EQ(s.content, "");
    ASSERT_TRUE(!leaks(&s));
    ASSERT_INT_EQ(parse(&em, &calls, &kind, &fname), 2);
    ASSERT_INT_EQ((int)kind, (int)TC_PARSE_OK);
    ASSERT_STR_EQ(calls[0].name, "get_weather");
    ASSERT_STR_EQ(calls[0].arguments, "{\"location\":\"Oslo\"}");
    ASSERT_STR_EQ(calls[1].name, "get_time");
    ASSERT_STR_EQ(calls[1].arguments, "{\"zone\":\"CET\"}");
    tc_tool_calls_free(calls, 2);
    free(fname);
    em_free(&em);
}

static void test_truncated_json_is_an_error(void)
{
    static const char *const pieces[] = { MM, "get_weather", IV, "{\"name\":\"get_weather\",\"args\":{\"loc", NULL };
    emitter em;
    sink s;
    tc_tool_call *calls;
    tc_parse_failure kind;
    char *fname;

    run(&em, &s, TC_DIALECT_INKLING2_JSON, NULL, 0, pieces);
    ASSERT_INT_EQ(parse(&em, &calls, &kind, &fname), 0);
    ASSERT_INT_EQ((int)kind, (int)TC_PARSE_CALL_INCOMPLETE);
    ASSERT_STR_EQ(fname ? fname : "", "get_weather");
    tc_tool_calls_free(calls, 0);
    free(fname);
    em_free(&em);
}

static void test_run_on_and_cut_header(void)
{
    static const char *const run_on[] = { MM, TX, "Done.", EM, "<|message_user|>", TX, "thanks", EM, NULL };
    static const char *const cut[] = { MM, TX, "Checking.", EM, MM, "get_time", NULL };
    emitter em;
    sink s;
    tc_tool_call *calls;
    tc_parse_failure kind;
    char *fname;

    run(&em, &s, TC_DIALECT_INKLING2_JSON, NULL, 0, run_on);
    ASSERT_STR_EQ(s.content, "Done.");
    ASSERT_TRUE(em.stopped);
    em_free(&em);
    run(&em, &s, TC_DIALECT_INKLING2_JSON, NULL, 0, cut);
    ASSERT_STR_EQ(s.content, "Checking.");
    ASSERT_TRUE(!leaks(&s));
    ASSERT_INT_EQ(parse(&em, &calls, &kind, &fname), 0);
    ASSERT_INT_EQ((int)kind, (int)TC_PARSE_CALL_INCOMPLETE);
    ASSERT_STR_EQ(fname ? fname : "", "get_time");
    tc_tool_calls_free(calls, 0);
    free(fname);
    em_free(&em);
}

static void test_red_default_dialect_leaks(void)
{
    emitter em;
    sink s;

    run(&em, &s, TC_DIALECT_QWEN_XML, NULL, 0, THINK_THEN_TEXT);
    ASSERT_TRUE(leaks(&s));
    em_free(&em);
}

int main(void)
{
    printf("\n=== Inkling 2 output: emitter split + call parser ===\n\n");
    RUN_TEST(think_then_text);
    RUN_TEST(stop_and_utf8_across_pieces);
    RUN_TEST(one_call_split);
    RUN_TEST(parallel_calls_after_thinking);
    RUN_TEST(truncated_json_is_an_error);
    RUN_TEST(run_on_and_cut_header);
    RUN_TEST(red_default_dialect_leaks);
    TEST_REPORT();
    return __ft_failed == 0 ? 0 : 1;
}
