/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_template_parity_inkling2.c
 * @brief Pantheon's Inkling 2 prompts vs the model's chat_template.jinja.
 *
 * Two parts:
 *   - always (make test): OpenAI requests through the serve's own request parse, the Inkling 2 message shaping
 *     and sg_build_prompt_tokens_ex, over a tokenizer of byte tokens plus the Inkling control tokens; the ids
 *     decoded back to text must equal what the template renders for the same request (tools block with sorted
 *     keys, effort line, thinking / text / call blocks, named tool results, the end-of-turn token);
 *   - with a vocabulary (argument 1 = the Inkling 2 GGUF, header only is enough): every fixture under
 *     tests/data/template_parity_inkling2/fixtures/, token ids identical to ids/<name>.ids (the reference
 *     renderer's prompt tokenized with specials on).
 *
 * @status New 2026-12-17.
 * @issues None
 * @todo None
 */
#include "lib/test.h"
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define main oai_chat_main_unused
#include "../src/serve/openai_chat.c"
#include "openai_chat_link_stubs.h"
#include "../src/core/bpe_pretokenize.h"
#include "../src/core/chat.h"
#include "../src/formats/gguf.h"
#include "../src/serve/serve_prompt_tokens.h"
#include "tokenizer/tokenizer.h"
#define FIXTURE_DIR "tests/data/template_parity_inkling2/fixtures/"
#define IDS_DIR "tests/data/template_parity_inkling2/ids/"
#undef main
static const char *vocab_gguf_path;

static const char *const k_controls[] = {
    "<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>",
    "<|content_text|>", "<|content_thinking|>", "<|content_xml|>", "<|content_invoke_tool_json|>",
    "<|end_message|>", "<|content_model_end_sampling|>",
};

/* GPT-2 byte -> printable code point, UTF-8 (as the vocab spells byte tokens). */
static void byte_token(int b, char *out)
{
    int cp = b;
    if (!((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174)) {
        int n = 0;
        for (int i = 0; i < b; i++)
            n += !((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174);
        cp = 256 + n;
    }
    if (cp < 0x80) {
        out[0] = (char)cp, out[1] = 0;
    } else {
        out[0] = (char)(0xC0 | (cp >> 6)), out[1] = (char)(0x80 | (cp & 0x3F)), out[2] = 0;
    }
}

static ft_tokenizer *control_tokenizer(void)
{
    ft_tokenizer *tok = ft_new();
    char buf[4];
    for (int b = 0; b < 256; b++) {
        byte_token(b, buf);
        ft_add_token(tok, buf);
    }
    for (size_t i = 0; i < sizeof(k_controls) / sizeof(k_controls[0]); i++)
        ft_add_token(tok, k_controls[i]);
    ft_set_model_type(tok, 0);
    return tok;
}

/* The serve's prompt ids for one request, as a routed Inkling 2 request. */
static uint32_t *pantheon_ids(pn_model *model, const char *json, int *n_out)
{
    jr_value *root = jr_parse(json);
    chat_request request;
    const char *error = NULL;
    uint32_t *tokens = NULL;
    sg_prompt_bounds bounds;
    if (!root || parse_chat_request(root, &request, &error) != 0) {
        fprintf(stderr, "parse_chat_request: %s\n", error ? error : "?");
        jr_free(root);
        return NULL;
    }
    if (chat_apply_qwen4_style(&request, model, &error) != 0) {
        fprintf(stderr, "style: %s\n", error ? error : "?");
    } else {
        sg_prompt_opts opts = { .thinking = request.gen.thinking, .tools = request.gen.tools };
        tokens = sg_build_prompt_tokens_ex(model, request.messages, request.n_messages, &opts, n_out, &bounds);
    }
    chat_request_free(&request);
    jr_free(root);
    return tokens;
}

static char *render(pn_model *model, const char *json)
{
    int n = 0;
    uint32_t *ids = pantheon_ids(model, json, &n);
    int *as_int = ids ? malloc((size_t)(n ? n : 1) * sizeof(int)) : NULL;
    char *raw, *text;
    for (int i = 0; as_int && i < n; i++) as_int[i] = (int)ids[i];
    raw = as_int ? ft_decode(model->tokenizer, as_int, n) : NULL;
    text = raw ? gpt2_bytes_decode(raw) : NULL;
    free(raw), free(as_int), free(ids);
    return text;
}

static const struct {
    const char *name, *request, *want;
} k_cases[] = {
    { "system + user, default effort",
      "{\"messages\":[{\"role\":\"system\",\"content\":\"Be brief.\"},{\"role\":\"user\",\"content\":\"Hi\"}]}",
      "<|message_system|><|content_text|>Be brief.<|end_message|>"
      "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
      "<|message_user|><|content_text|>Hi<|end_message|>" },
    { "tools, a call (string arguments, keys sorted), a named result, effort low",
      "{\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Weather\","
      "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}],"
      "\"reasoning_effort\":\"low\",\"messages\":[{\"role\":\"user\",\"content\":\"Paris?\"},"
      "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\","
      "\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Paris\\\",\\\"a\\\":1}\"}}]},"
      "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"sunny\"},{\"role\":\"user\",\"content\":\"Thanks\"}]}",
      "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Weather\",\"name\":\"get_weather\","
      "\"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"],\"type\":\"object\"},"
      "\"type\":\"function\"}]<|end_message|>"
      "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
      "<|message_user|><|content_text|>Paris?<|end_message|>"
      "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"a\":1,"
      "\"city\":\"Paris\"}}<|end_message|><|content_model_end_sampling|>"
      "<|message_tool|>get_weather<|content_text|>sunny<|end_message|>"
      "<|message_user|><|content_text|>Thanks<|end_message|>" },
    { "reasoning replayed, effort off",
      "{\"reasoning_effort\":\"off\",\"messages\":[{\"role\":\"user\",\"content\":\"2+2\"},"
      "{\"role\":\"assistant\",\"reasoning_content\":\"add\",\"content\":\"4\"},{\"role\":\"user\",\"content\":\"x\"}]}",
      "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
      "<|message_user|><|content_text|>2+2<|end_message|>"
      "<|message_model|><|content_thinking|>add<|end_message|>"
      "<|message_model|><|content_text|>4<|end_message|><|content_model_end_sampling|>"
      "<|message_user|><|content_text|>x<|end_message|>" },
    { "system only: the effort line last",
      "{\"messages\":[{\"role\":\"system\",\"content\":\"S\"}]}",
      "<|message_system|><|content_text|>S<|end_message|>"
      "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>" },
};

static void test_style_detected_from_the_template(void)
{
    ASSERT_INT_EQ(pn_chat_detect_style("{%- set role_token = {\"user\": \"<|message_user|>\"} -%}"
                                       "{{- rtok ~ \"<|content_text|>\" -}}"),
                  PN_CHAT_INKLING2);
    ASSERT_STR_EQ(pn_chat_style_name(PN_CHAT_INKLING2), "Inkling2");
}

static void test_prompts_render_as_the_template(void)
{
    pn_model model;
    memset(&model, 0, sizeof(model));
    model.tokenizer = control_tokenizer();
    model.chat_style = PN_CHAT_INKLING2;
    for (size_t i = 0; i < sizeof(k_cases) / sizeof(k_cases[0]); i++) {
        char *got = render(&model, k_cases[i].request);
        if (!got || strcmp(got, k_cases[i].want) != 0)
            printf("    %s:\n      got  %s\n      want %s\n", k_cases[i].name, got ? got : "(null)", k_cases[i].want);
        ASSERT_TRUE(got && strcmp(got, k_cases[i].want) == 0);
        free(got);
    }
    ft_free(model.tokenizer);
}

static char *read_whole_file(const char *path)
{
    FILE *file = fopen(path, "rb");
    long size;
    char *data;
    if (!file) return NULL;
    fseek(file, 0, SEEK_END);
    size = ftell(file);
    fseek(file, 0, SEEK_SET);
    data = malloc((size_t)size + 1);
    if (data && fread(data, 1, (size_t)size, file) != (size_t)size) {
        free(data);
        data = NULL;
    }
    if (data) data[size] = 0;
    fclose(file);
    return data;
}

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

static void test_ids_equal_the_reference_on_every_fixture(void)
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
    pn_model model;
    memset(&model, 0, sizeof(model));
    model.tokenizer = tokenizer;
    model.chat_style = template_text ? pn_chat_detect_style(template_text) : PN_CHAT_NONE;
    ASSERT_INT_EQ(model.chat_style, PN_CHAT_INKLING2);
    DIR *dir = opendir(FIXTURE_DIR);
    ASSERT_NOT_NULL(dir);
    int checked = 0, failed = 0;
    for (struct dirent *entry; dir && (entry = readdir(dir));) {
        size_t len = strlen(entry->d_name);
        char path[512];
        if (len < 6 || strcmp(entry->d_name + len - 5, ".json") != 0) continue;
        snprintf(path, sizeof(path), FIXTURE_DIR "%s", entry->d_name);
        char *json = read_whole_file(path);
        snprintf(path, sizeof(path), IDS_DIR "%.*s.ids", (int)(len - 5), entry->d_name);
        char *ids_text = read_whole_file(path);
        uint32_t *want = NULL, *got = NULL;
        int n_want = ids_text ? parse_id_line(ids_text, &want) : -1, n_got = 0, at = 0;
        got = json ? pantheon_ids(&model, json, &n_got) : NULL;
        checked++;
        if (!got || n_got != n_want || memcmp(got, want, (size_t)n_got * sizeof(uint32_t)) != 0) {
            failed++;
            while (got && want && at < n_got && at < n_want && got[at] == want[at]) at++;
            printf("    %s: %d ids vs reference %d, first difference at %d\n", entry->d_name, n_got, n_want, at);
        }
        free(json), free(ids_text), free(want), free(got);
    }
    if (dir) closedir(dir);
    printf("    %d fixtures, %d differ\n", checked, failed);
    ASSERT_TRUE(checked >= 4);
    ASSERT_INT_EQ(failed, 0);
    ft_free(tokenizer);
    pn_gguf_close(gguf);
}

int main(int argc, char **argv)
{
    unsetenv("PANTHEON_NO_THINK");   /* SG_THINKING_DEFAULT must mean effort 0.9 */
    vocab_gguf_path = argc > 1 ? argv[1] : NULL;
    printf("=== Inkling 2 prompt parity vs chat_template.jinja ===\n");
    RUN_TEST(style_detected_from_the_template);
    RUN_TEST(prompts_render_as_the_template);
    RUN_TEST(ids_equal_the_reference_on_every_fixture);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
