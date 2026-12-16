/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_template_parity_qwen4.c
 * @brief Pantheon's Qwen4 prompt ids vs the ids Qwen's own encoder gives.
 *
 * Each fixture under tests/data/template_parity_qwen4/fixtures/ is an OpenAI wire
 * request body (tests/host/render_qwen4_encoder_goldens.py wrote it, and the
 * ids/<name>.ids beside it from encoding_qwen4.py + the model's tiktoken vocab).
 * The test runs it through the serve's own request parse, the Qwen4 message
 * shaping and effort resolution a routed request gets, and sg_build_prompt_tokens_ex,
 * then compares the ids one for one.
 *
 * Two parts:
 *   - always (make test): the effort table, the Qwen4 call dialect, the chat style.
 *   - with a vocabulary (argument 1 = a Qwen4 GGUF, header only is enough, see
 *     tests/host/qwen4_template_gate.sh): every fixture, token ids identical.
 *
 * @status Complete.
 * @issues Control strings the model itself writes inside assistant content or
 *         tool-call arguments become control ids (the serve cannot tell them from
 *         its own call markers); the official encoder keeps them as text.  Not
 *         covered by a fixture.
 * @todo None
 */

#include "lib/test.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define main oai_chat_main_unused
#include "../src/serve/openai_chat.c"
#undef main
#include "openai_chat_link_stubs.h"

#include "../src/core/bpe_pretokenize.h"
#include "../src/core/chat.h"
#include "../src/formats/gguf.h"
#include "../src/serve/serve_prompt_tokens.h"
#include "tokenizer/tokenizer.h"

#define FIXTURE_DIR "tests/data/template_parity_qwen4/fixtures/"
#define IDS_DIR "tests/data/template_parity_qwen4/ids/"

static const char *vocab_gguf_path;

static char *read_whole_file(const char *path);

/* ============================================================
 * Always: effort table, dialect, style
 * ============================================================ */

typedef struct {
    sg_thinking_mode enable_thinking;
    const char *effort;
    int ok;                       /* 1 = resolves, 0 = refused */
    sg_thinking_mode resolved;
} effort_case;

static void test_effort_resolution_follows_the_encoder_table(void)
{
    static const effort_case cases[] = {
        { SG_THINKING_DEFAULT, NULL,    1, SG_THINKING_DEFAULT },
        { SG_THINKING_DEFAULT, "high",  1, SG_THINKING_EFFORT_HIGH },
        { SG_THINKING_DEFAULT, "xhigh", 1, SG_THINKING_EFFORT_XHIGH },
        { SG_THINKING_DEFAULT, "low",   1, SG_THINKING_EFFORT_LOW },
        { SG_THINKING_DEFAULT, "off",   1, SG_THINKING_OFF },
        { SG_THINKING_DEFAULT, "none",  1, SG_THINKING_OFF },
        { SG_THINKING_OFF,     NULL,    1, SG_THINKING_OFF },
        { SG_THINKING_OFF,     "off",   1, SG_THINKING_OFF },
        { SG_THINKING_OFF,     "low",   0, 0 },
        { SG_THINKING_OFF,     "xhigh", 0, 0 },
        { SG_THINKING_ON,      NULL,    1, SG_THINKING_EFFORT_HIGH },
        { SG_THINKING_ON,      "low",   1, SG_THINKING_EFFORT_LOW },
        { SG_THINKING_ON,      "off",   0, 0 },
        { SG_THINKING_DEFAULT, "medium", 0, 0 },
        { SG_THINKING_DEFAULT, "",      0, 0 },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        sg_thinking_mode resolved = SG_THINKING_DEFAULT;
        const char *error = NULL;
        int rc = sg_resolve_qwen4_effort(cases[i].enable_thinking, cases[i].effort,
                                         &resolved, &error);
        ASSERT_INT_EQ(rc == 0, cases[i].ok);
        if (rc == 0) ASSERT_INT_EQ(resolved, cases[i].resolved);
        else ASSERT_NOT_NULL(error);
    }
}

/* /v1/models lists these words and Argus sends one of them: each must be a
 * word the resolver accepts, or a listed level would come back as a 400. */
static void test_every_listed_effort_resolves(void)
{
    char words[64];
    snprintf(words, sizeof(words), "%s", SG_QWEN4_EFFORTS_JSON);
    int n = 0;
    for (char *w = strtok(words, "[\",]"); w; w = strtok(NULL, "[\",]")) {
        sg_thinking_mode resolved = SG_THINKING_DEFAULT;
        const char *error = NULL;
        ASSERT_INT_EQ(sg_resolve_qwen4_effort(SG_THINKING_DEFAULT, w, &resolved, &error), 0);
        n++;
    }
    ASSERT_INT_EQ(n, 4);
}

/* /v1/models lists `reasoning_efforts` for a Qwen4 model and for no other. */
static void test_models_lists_efforts_only_for_qwen4(void)
{
    mr_info info;
    memset(&info, 0, sizeof(info));
    json_writer jw;
    ASSERT_TRUE(jw_init(&jw));
    write_reasoning_efforts_props(&jw, &info);
    ASSERT_STR_EQ(jw.data, "");
    jw_free(&jw);
    info.reasoning_efforts = true;
    ASSERT_TRUE(jw_init(&jw));
    write_reasoning_efforts_props(&jw, &info);
    ASSERT_STR_EQ(jw.data, ",\"reasoning_efforts\":[\"xhigh\",\"high\",\"low\",\"off\"]");
    jw_free(&jw);
}

static void test_explicit_effort_is_never_suppressed_by_the_env(void)
{
    ASSERT_TRUE(sg_thinking_suppressed(SG_THINKING_OFF));
    ASSERT_TRUE(!sg_thinking_suppressed(SG_THINKING_EFFORT_LOW));
    ASSERT_TRUE(!sg_thinking_suppressed(SG_THINKING_EFFORT_HIGH));
    ASSERT_TRUE(!sg_thinking_suppressed(SG_THINKING_EFFORT_XHIGH));
    ASSERT_TRUE(sg_chat_style_is_think(PN_CHAT_QWEN4));
}

static void test_qwen4_template_is_detected_by_its_effort_sentence(void)
{
    ASSERT_INT_EQ(pn_chat_detect_style("<|im_start|>system\nReasoning effort is set to {{ e }}."
                                       "<|im_start|>tool\n<think>"), PN_CHAT_QWEN4);
    ASSERT_INT_EQ(pn_chat_detect_style("<|im_start|><think>"), PN_CHAT_CHATML_THINK);
    ASSERT_INT_EQ(pn_chat_style_from_arch(PN_ARCH_QWEN4EXP), PN_CHAT_QWEN4);
}

/* Qwen3.8 says "Reasoning effort is set to" too; it must stay on its own style. */
static void test_qwen38_template_is_not_mistaken_for_qwen4(void)
{
    char *template_text = read_whole_file("tests/data/template_parity_qwen/qwen38_chat_template.jinja");
    ASSERT_NOT_NULL(template_text);
    if (!template_text) return;
    ASSERT_TRUE(strstr(template_text, "Reasoning effort is set to") != NULL);
    ASSERT_TRUE(pn_chat_detect_style(template_text) != PN_CHAT_QWEN4);
    free(template_text);
}

static void test_qwen4_calls_follow_the_content_with_no_separator(void)
{
    jr_value *calls = jr_parse(
        "[{\"id\":\"a\",\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"x\\\":1}\"}},"
        "{\"id\":\"b\",\"function\":{\"name\":\"g\",\"arguments\":\"{}\"}}]");
    ASSERT_NOT_NULL(calls);
    char *qwen4 = tc_join_assistant_history("  hi \n", calls, TC_DIALECT_QWEN4_XML);
    char *qwen36 = tc_join_assistant_history("  hi \n", calls, TC_DIALECT_QWEN_XML);
    ASSERT_NOT_NULL(qwen4);
    ASSERT_NOT_NULL(qwen36);
    ASSERT_STR_EQ(qwen4,
                  "hi<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n"
                  "</tool_call><tool_call>\n<function=g>\n</function>\n</tool_call>");
    ASSERT_TRUE(strstr(qwen36, "hi\n\n<tool_call>") != NULL);
    free(qwen4);
    free(qwen36);
    jr_free(calls);
}

/* ============================================================
 * With a vocabulary: ids identical to the official encoder
 * ============================================================ */

static char *read_whole_file(const char *path)
{
    FILE *file = fopen(path, "rb");
    if (!file) return NULL;
    fseek(file, 0, SEEK_END);
    long size = ftell(file);
    fseek(file, 0, SEEK_SET);
    char *data = malloc((size_t)size + 1);
    if (data && fread(data, 1, (size_t)size, file) != (size_t)size) {
        free(data);
        data = NULL;
    }
    if (data) data[size] = '\0';
    fclose(file);
    return data;
}

/* Parse "[1, 2, 3]" into ids; returns the count (-1 on a malformed line). */
static int parse_id_line(const char *line, uint32_t **ids_out)
{
    int cap = 64, n = 0;
    uint32_t *ids = malloc((size_t)cap * sizeof(uint32_t));
    const char *p = strchr(line, '[');
    if (!p) { free(ids); return -1; }
    p++;
    while (*p && *p != ']') {
        char *end;
        long value = strtol(p, &end, 10);
        if (end == p) { free(ids); return -1; }
        if (n == cap) {
            cap *= 2;
            ids = realloc(ids, (size_t)cap * sizeof(uint32_t));
        }
        ids[n++] = (uint32_t)value;
        p = end;
        while (*p == ',' || *p == ' ') p++;
    }
    *ids_out = ids;
    return n;
}

/* The ids the serve builds for one fixture request, as a routed Qwen4 request. */
static uint32_t *pantheon_ids(pn_model *model, const char *fixture_json, int *n_out,
                              sg_prompt_bounds *bounds)
{
    jr_value *root = jr_parse(fixture_json);
    chat_request request;
    const char *error = NULL;
    uint32_t *tokens = NULL;
    if (!root || parse_chat_request(root, &request, &error) != 0) {
        fprintf(stderr, "parse_chat_request: %s\n", error ? error : "?");
        jr_free(root);
        return NULL;
    }
    if (chat_apply_qwen4_style(&request, model, &error) != 0) {
        fprintf(stderr, "chat_apply_qwen4_style: %s\n", error ? error : "?");
    } else {
        sg_prompt_opts opts = { .thinking = request.gen.thinking, .tools = request.gen.tools };
        tokens = sg_build_prompt_tokens_ex(model, request.messages, request.n_messages, &opts,
                                           n_out, bounds);
    }
    chat_request_free(&request);
    jr_free(root);
    return tokens;
}

/* Report the first differing position with a few ids around it. */
static void report_first_difference(const char *name, const uint32_t *got, int n_got,
                                    const uint32_t *want, int n_want)
{
    int at = 0;
    while (at < n_got && at < n_want && got[at] == want[at]) at++;
    printf("    %s: %d ids vs encoder %d, first difference at %d\n", name, n_got, n_want, at);
    printf("      pantheon:");
    for (int i = at > 3 ? at - 3 : 0; i < at + 6 && i < n_got; i++) printf(" %u", got[i]);
    printf("\n      encoder: ");
    for (int i = at > 3 ? at - 3 : 0; i < at + 6 && i < n_want; i++) printf(" %u", want[i]);
    printf("\n");
}

/* One fixture; returns true when the ids are identical. */
static bool fixture_matches_encoder(pn_model *model, const char *name)
{
    char path[512];
    snprintf(path, sizeof(path), FIXTURE_DIR "%s.json", name);
    char *json = read_whole_file(path);
    snprintf(path, sizeof(path), IDS_DIR "%s.ids", name);
    char *ids_text = read_whole_file(path);
    uint32_t *want = NULL;
    int n_want = ids_text ? parse_id_line(ids_text, &want) : -1;
    int n_got = 0;
    sg_prompt_bounds bounds;
    uint32_t *got = json ? pantheon_ids(model, json, &n_got, &bounds) : NULL;
    bool same = got && n_want >= 0 && n_got == n_want &&
                memcmp(got, want, (size_t)n_got * sizeof(uint32_t)) == 0;
    if (!same) {
        if (got && want) report_first_difference(name, got, n_got, want, n_want);
        else printf("    %s: could not build or read the fixture\n", name);
    }
    free(json);
    free(ids_text);
    free(want);
    free(got);
    return same;
}

static void test_ids_equal_the_official_encoder_on_every_fixture(void)
{
    if (!vocab_gguf_path) {
        printf("    (no vocabulary given: id gate skipped)\n");
        return;
    }
    pn_gguf_file *gguf = pn_gguf_open(vocab_gguf_path);
    ASSERT_NOT_NULL(gguf);
    ft_tokenizer *tokenizer = gguf ? pn_tokenizer_from_gguf(gguf) : NULL;
    ASSERT_NOT_NULL(tokenizer);
    if (!tokenizer) return;
    const char *template_text = pn_gguf_get_str(gguf, "tokenizer.chat_template");
    ASSERT_NOT_NULL(template_text);
    pn_model model;
    memset(&model, 0, sizeof(model));
    model.tokenizer = tokenizer;
    model.chat_style = template_text ? pn_chat_detect_style(template_text) : PN_CHAT_NONE;
    ASSERT_INT_EQ(model.chat_style, PN_CHAT_QWEN4);
    model.chat_trim_content = template_text && pn_chat_template_trims_content(template_text);

    DIR *dir = opendir(FIXTURE_DIR);
    ASSERT_NOT_NULL(dir);
    int checked = 0, failed = 0;
    for (struct dirent *entry; dir && (entry = readdir(dir));) {
        size_t len = strlen(entry->d_name);
        if (len < 6 || strcmp(entry->d_name + len - 5, ".json") != 0) continue;
        char name[256];
        snprintf(name, sizeof(name), "%.*s", (int)(len - 5), entry->d_name);
        checked++;
        if (!fixture_matches_encoder(&model, name)) failed++;
    }
    if (dir) closedir(dir);
    printf("    %d fixtures, %d differ\n", checked, failed);
    ASSERT_TRUE(checked >= 12);
    ASSERT_INT_EQ(failed, 0);
    ft_free(tokenizer);
    pn_gguf_close(gguf);
}

int main(int argc, char **argv)
{
    unsetenv("PANTHEON_NO_THINK");   /* SG_THINKING_DEFAULT must mean effort high */
    vocab_gguf_path = argc > 1 ? argv[1] : NULL;
    printf("=== Qwen4 prompt parity vs the official encoder ===\n");
    RUN_TEST(effort_resolution_follows_the_encoder_table);
    RUN_TEST(every_listed_effort_resolves);
    RUN_TEST(models_lists_efforts_only_for_qwen4);
    RUN_TEST(explicit_effort_is_never_suppressed_by_the_env);
    RUN_TEST(qwen4_template_is_detected_by_its_effort_sentence);
    RUN_TEST(qwen38_template_is_not_mistaken_for_qwen4);
    RUN_TEST(qwen4_calls_follow_the_content_with_no_separator);
    RUN_TEST(ids_equal_the_official_encoder_on_every_fixture);
    TEST_REPORT();
    return __ft_failed != 0;
}
