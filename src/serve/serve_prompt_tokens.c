/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file serve_prompt_tokens.c
 * @brief Implementation of the ChatML prompt tokenizer and the client-re-render
 *        projection (see serve_prompt_tokens.h).
 *
 * @status Complete.
 * @issues None
 * @todo None
 */

#include "serve_prompt_tokens.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/bpe_pretokenize.h"
#include "../core/chat.h"
#include "../core/engine.h"
#include "json_reader.h"
#include "tokenizer/tokenizer.h"
#include "../core/pn_env.h"

/* ============================================================
 * Token builder — mirrors src/core/chat.c's ChatML(+think) layout, but over a
 * full OpenAI messages[] array (multi-turn history), reusing the same
 * tokenization primitives (special-token lookup + qwen35 BPE text encode).
 * ============================================================ */

typedef struct {
    uint32_t *tokens;
    int len;
    int cap;
} token_builder;

static bool tb_init(token_builder *tb)
{
    tb->cap = 256;
    tb->len = 0;
    tb->tokens = malloc((size_t)tb->cap * sizeof(uint32_t));
    return tb->tokens != NULL;
}

static void tb_push(token_builder *tb, uint32_t id)
{
    if (tb->len >= tb->cap) {
        tb->cap *= 2;
        uint32_t *grown = realloc(tb->tokens, (size_t)tb->cap * sizeof(uint32_t));
        if (!grown) return;
        tb->tokens = grown;
    }
    tb->tokens[tb->len++] = id;
}

static void tb_push_special(token_builder *tb, ft_tokenizer *tok, const char *s)
{
    int id = ft_token_to_id(tok, s);
    if (id >= 0) tb_push(tb, (uint32_t)id);
}

/* Encode plain text with the model's tokenizer (qwen35 BPE for the mini, else
 * the SentencePiece path) and append the ids. */
static void tb_push_text(token_builder *tb, ft_tokenizer *tok, const char *text)
{
    if (!text || !*text) return;
    int n = 0;
    int *ids = (ft_get_model_type(tok) == 0)
                   ? pn_bpe_encode(tok, text, &n)
                   : ft_encode(tok, text, &n);
    if (!ids) return;
    for (int i = 0; i < n; i++)
        if (ids[i] >= 0) tb_push(tb, (uint32_t)ids[i]);
    free(ids);
}

/* The tool-call wrapper.  The vocab holds these as SINGLE special ids
 * (nex-n2-mini: "<tool_call>" is id 248058), and tb_push_text would byte-encode
 * the rendered STRING into the four ordinary ids "<","tool","_call",">".  Both
 * are legal tokenizations of the same characters, so the ONLY thing that matters
 * is that the prompt builder and the re-render projection pick the same one —
 * which they do by both going through sg_encode_assistant_content.  Assistant
 * and system turns only: the system turn carries the tools preamble, whose
 * format instructions spell <tool_call> out, and the chat template tokenizes
 * those as the special ids.  A user/tool message that happens to contain the
 * literal text stays ordinary text. */
static const char *const TOOL_WRAPPER_MARKERS[] = { "<tool_call>", "</tool_call>" };
#define TOOL_WRAPPER_MARKER_COUNT \
    (sizeof(TOOL_WRAPPER_MARKERS) / sizeof(TOOL_WRAPPER_MARKERS[0]))

/* Encode assistant-turn content, emitting any tool-call wrapper marker as its
 * special id.  A marker the vocab does not know (id < 0) is left alone and
 * encodes as ordinary text, so a model without these tokens tokenizes
 * byte-identically to a plain tb_push_text. */
static void tb_push_assistant_content(token_builder *tb, ft_tokenizer *tok,
                                      const char *content)
{
    if (!content || !*content) return;
    const char *pos = content;
    while (*pos) {
        const char *best = NULL;
        size_t best_len = 0;
        int best_id = -1;
        for (size_t i = 0; i < TOOL_WRAPPER_MARKER_COUNT; i++) {
            int id = ft_token_to_id(tok, TOOL_WRAPPER_MARKERS[i]);
            if (id < 0) continue;
            const char *at = strstr(pos, TOOL_WRAPPER_MARKERS[i]);
            if (at && (!best || at < best)) {
                best = at;
                best_len = strlen(TOOL_WRAPPER_MARKERS[i]);
                best_id = id;
            }
        }
        if (!best) {
            tb_push_text(tb, tok, pos);
            return;
        }
        if (best > pos) {
            size_t head_len = (size_t)(best - pos);
            char *head = malloc(head_len + 1);
            if (head) {
                memcpy(head, pos, head_len);
                head[head_len] = '\0';
                tb_push_text(tb, tok, head);
                free(head);
            }
        }
        tb_push(tb, (uint32_t)best_id);
        pos = best + best_len;
    }
}

/* Emit one "<|im_start|>{role}\n{content}<|im_end|>\n" block.  An assistant
 * turn's content goes through tb_push_assistant_content so a rendered tool call
 * reproduces the ids the projection recorded; a system turn does too, so the
 * tools preamble's <tool_call> example is the special id the template gives
 * (see TOOL_WRAPPER_MARKERS). */
static void tb_push_turn(token_builder *tb, ft_tokenizer *tok,
                         const char *role, const char *content)
{
    char header[64];
    snprintf(header, sizeof(header), "%s\n", role);
    tb_push_special(tb, tok, "<|im_start|>");
    tb_push_text(tb, tok, header);
    if (strcmp(role, "assistant") == 0 || strcmp(role, "system") == 0)
        tb_push_assistant_content(tb, tok, content);
    else
        tb_push_text(tb, tok, content);
    tb_push_special(tb, tok, "<|im_end|>");
    tb_push_text(tb, tok, "\n");
}

/* The separator after "</think>" in a history think block, as the chat
 * template writes it. */
static const char THINK_TAIL_WS[] = "\n\n";

/* Whitespace Jinja's |trim strips from both ends of a string. */
static int is_jinja_trim_whitespace(char c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' ||
           c == '\f';
}

/* Emit the think block of a HISTORY assistant turn for a client that resent
 * the reasoning: "<think>\n" + trim(reasoning) + "\n</think>\n\n", as the
 * template writes it, so a client that echoes reasoning_content verbatim and
 * one that strips it render the same bytes.  <think> and </think> go in as
 * SPECIAL ids: tb_push_text would byte-encode them as ordinary text and never
 * reach id 248068.  The middle is ONE text push: Qwen's pre-tokenizer joins
 * punctuation with a following newline, so pushing it in pieces can tokenize
 * differently.
 *
 * This is the ONE definition of that span.  Both the prompt builder (below) and
 * the reasoning-bearing resume projection (sg_encode_history_think_block) go
 * through it, for the same reason tb_push_assistant_content is shared — a
 * second implementation is free to drift, and a one-token drift costs a full
 * re-prefill. */
static void tb_push_history_think_block(token_builder *tb, ft_tokenizer *tok,
                                        const char *reasoning)
{
    size_t begin = 0, end = strlen(reasoning);
    while (begin < end && is_jinja_trim_whitespace(reasoning[begin])) begin++;
    while (end > begin && is_jinja_trim_whitespace(reasoning[end - 1])) end--;

    size_t trimmed_len = end - begin;
    char *middle = malloc(trimmed_len + 3); /* "\n" + trimmed + "\n" + NUL */
    tb_push_special(tb, tok, "<think>");
    if (!middle) {
        fprintf(stderr, "serve: think block alloc failed; reasoning sent untrimmed\n");
        tb_push_text(tb, tok, "\n");
        tb_push_text(tb, tok, reasoning);
    } else {
        middle[0] = '\n';
        memcpy(middle + 1, reasoning + begin, trimmed_len);
        middle[trimmed_len + 1] = '\n';
        middle[trimmed_len + 2] = '\0';
        tb_push_text(tb, tok, middle);
        free(middle);
    }
    tb_push_special(tb, tok, "</think>");
    tb_push_text(tb, tok, THINK_TAIL_WS);
}

/* Emit one assistant turn whose reasoning the client resent verbatim:
 * "<|im_start|>assistant\n<think>{reasoning}</think>{content}<|im_end|>\n". */
static void tb_push_assistant_think_turn(token_builder *tb, ft_tokenizer *tok,
                                         const char *reasoning,
                                         const char *content)
{
    tb_push_special(tb, tok, "<|im_start|>");
    tb_push_text(tb, tok, "assistant\n");
    tb_push_history_think_block(tb, tok, reasoning);
    tb_push_assistant_content(tb, tok, content);
    tb_push_special(tb, tok, "<|im_end|>");
    tb_push_text(tb, tok, "\n");
}

/* Encode head + body + tail as ONE text push.  Qwen's pre-tokenizer joins
 * punctuation with a following newline, so pushing the pieces separately can
 * tokenize differently from the template's single string. */
static void tb_push_text_joined(token_builder *tb, ft_tokenizer *tok,
                                const char *head, const char *body,
                                const char *tail)
{
    size_t head_len = strlen(head), body_len = strlen(body), tail_len = strlen(tail);
    char *joined = malloc(head_len + body_len + tail_len + 1);
    if (!joined) {
        fprintf(stderr, "serve: prompt text alloc failed; pushed in pieces\n");
        tb_push_text(tb, tok, head);
        tb_push_text(tb, tok, body);
        tb_push_text(tb, tok, tail);
        return;
    }
    memcpy(joined, head, head_len);
    memcpy(joined + head_len, body, body_len);
    memcpy(joined + head_len + body_len, tail, tail_len + 1);
    tb_push_text(tb, tok, joined);
    free(joined);
}

/* Emit one tool result per the model's chat_template: a tool message is fed
 * back inside a <tool_response> wrapper on a user turn, and CONSECUTIVE tool
 * messages share that one turn:
 *   "<|im_start|>user" + ("\n<tool_response>\n" + content + "\n</tool_response>")...
 *   + "<|im_end|>\n"
 * `opens_turn` / `closes_turn` say whether this result is the first / last of
 * its run.  <tool_response> and </tool_response> are added tokens in the Qwen
 * vocabs (248066 / 248067) that an HF tokenizer splits out of any text, so they
 * go in as their ids when the vocab has both; a vocab without them gets the
 * same characters as one text run. */
static void tb_push_tool_response(token_builder *tb, ft_tokenizer *tok,
                                  const char *content, bool opens_turn,
                                  bool closes_turn)
{
    int open_id = ft_token_to_id(tok, "<tool_response>");
    int close_id = ft_token_to_id(tok, "</tool_response>");
    const char *lead = opens_turn ? "user\n" : "\n";
    if (opens_turn) tb_push_special(tb, tok, "<|im_start|>");
    if (open_id >= 0 && close_id >= 0) {
        tb_push_text(tb, tok, lead);
        tb_push(tb, (uint32_t)open_id);
        tb_push_text_joined(tb, tok, "\n", content, "\n");
        tb_push(tb, (uint32_t)close_id);
    } else {
        char head[32];
        snprintf(head, sizeof(head), "%s<tool_response>\n", lead);
        tb_push_text_joined(tb, tok, head, content, "\n</tool_response>");
    }
    if (closes_turn) {
        tb_push_special(tb, tok, "<|im_end|>");
        tb_push_text(tb, tok, "\n");
    }
}

/* A copy of `text` with Jinja |trim applied (the whitespace
 * is_jinja_trim_whitespace names, from both ends).  Owned; NULL on OOM. */
static char *dup_jinja_trimmed(const char *text)
{
    size_t begin = 0, end = strlen(text);
    while (begin < end && is_jinja_trim_whitespace(text[begin])) begin++;
    while (end > begin && is_jinja_trim_whitespace(text[end - 1])) end--;
    char *trimmed = malloc(end - begin + 1);
    if (!trimmed) return NULL;
    memcpy(trimmed, text + begin, end - begin);
    trimmed[end - begin] = '\0';
    return trimmed;
}

/* A message's content as the model's template renders it: |trim'd when the
 * template trims (model->chat_trim_content), else as sent.  Returns an owned
 * copy in *owned (free it) when it trimmed, NULL otherwise. */
static const char *template_content(const struct pn_model *model,
                                    const char *content, char **owned)
{
    *owned = NULL;
    /* Qwen4 trims only an assistant body, and does it where the body is encoded
     * (q4_push_assistant_body); user, system and tool text go in as sent. */
    if (model->chat_style == PN_CHAT_QWEN4) return content;
    if (!model->chat_trim_content || !content) return content;
    *owned = dup_jinja_trimmed(content);
    if (!*owned) {
        fprintf(stderr, "serve: content trim alloc failed; sent untrimmed\n");
        return content;
    }
    return *owned;
}

bool sg_no_think_enabled(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *e = pn_env("NO_THINK");
        cached = (e && e[0] == '1') ? 1 : 0;
    }
    return cached != 0;
}

bool sg_chat_style_is_think(int chat_style)
{
    return chat_style == PN_CHAT_CHATML_THINK ||
           chat_style == PN_CHAT_CHATML_THINK_NL ||
           chat_style == PN_CHAT_QWEN4;
}

bool sg_thinking_suppressed(sg_thinking_mode mode)
{
    if (mode == SG_THINKING_OFF) return true;
    if (mode != SG_THINKING_DEFAULT) return false;   /* ON or a graded effort */
    return sg_no_think_enabled();      /* SG_THINKING_DEFAULT → the env decides */
}

/* Push the forced generation prefill for the assistant turn about to be
 * generated — the tokens the model did not choose.  Returns how many. */
static int tb_push_generation_prefill(token_builder *tb, ft_tokenizer *tok,
                                      int chat_style, sg_thinking_mode thinking)
{
    int before = tb->len;
    if (chat_style == PN_CHAT_QWEN4) {
        /* "<think>", and for effort off the closed block "<think></think>" with
         * no newline anywhere: the official encoder's generation prompt. */
        tb_push_special(tb, tok, "<think>");
        if (sg_thinking_suppressed(thinking))
            tb_push_special(tb, tok, "</think>");
    } else if (sg_chat_style_is_think(chat_style) && sg_thinking_suppressed(thinking)) {
        /* No-Think: prefill a CLOSED empty think block so a hybrid
         * Think/No-Think model (MiniCPM5, saber-orch) skips reasoning and acts
         * DIRECTLY.  These four pushes are byte-for-byte the Qwen3.x template's
         * enable_thinking=false serialization ("<think>\n\n</think>\n\n"), which
         * is the only reasoning control that family's template exposes — hence a
         * BINARY switch and not a graded effort level.  Requested per-request via
         * `enable_thinking`, or process-wide via MOLTRA_NO_THINK. */
        tb_push_special(tb, tok, "<think>");
        tb_push_text(tb, tok, "\n\n");
        tb_push_special(tb, tok, "</think>");
        tb_push_text(tb, tok, "\n\n");
    } else if (chat_style == PN_CHAT_CHATML_THINK) {
        tb_push_special(tb, tok, "<think>");
    } else if (chat_style == PN_CHAT_CHATML_THINK_NL) {
        /* Bonsai-27B: the model's own template prefills '<think>\n' — the
         * newline is part of the trained prefill.  Prefilling bare <think>
         * leaves "\n\n</think>\n\n" (the template's NON-thinking serialization)
         * as the natural greedy continuation, so the model deterministically
         * closes the think block empty (bug). */
        tb_push_special(tb, tok, "<think>");
        tb_push_text(tb, tok, "\n");
    }
    return tb->len - before;
}

/* ============================================================
 * Qwen4 prompt builder
 *
 * Mirrors the official encoder (encoding_qwen4.py) segment for segment.  Each
 * segment is encoded ON ITS OWN: Qwen's pre-tokenizer joins punctuation with a
 * following newline, so "}}" and "\n" pushed apart are not the ids of "}}\n".
 * Protocol words go in as ids, message data as plain text (never a control id).
 * ============================================================ */

/* Code points Python's str.strip() removes. */
static bool is_python_space(uint32_t cp)
{
    if (cp <= 0x20) return cp == 0x20 || (cp >= 0x09 && cp <= 0x0d) ||
                           (cp >= 0x1c && cp <= 0x1f);
    return cp == 0x85 || cp == 0xa0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200a) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202f || cp == 0x205f || cp == 0x3000;
}

/* Decode the UTF-8 code point at `at` (bytes left: `left`); *len gets its size.
 * A malformed or 4-byte sequence yields a value that is never a space. */
static uint32_t utf8_code_point(const unsigned char *at, size_t left, size_t *len)
{
    *len = 1;
    if (at[0] < 0x80) return at[0];
    if ((at[0] & 0xe0) == 0xc0 && left >= 2) {
        *len = 2;
        return ((uint32_t)(at[0] & 0x1f) << 6) | (at[1] & 0x3f);
    }
    if ((at[0] & 0xf0) == 0xe0 && left >= 3) {
        *len = 3;
        return ((uint32_t)(at[0] & 0x0f) << 12) | ((uint32_t)(at[1] & 0x3f) << 6) |
               (at[2] & 0x3f);
    }
    if ((at[0] & 0xf8) == 0xf0 && left >= 4) *len = 4;
    return 0x110000;
}

/* Narrow [*begin, *end) of `text` the way Python's str.strip() does. */
static void python_strip_range(const char *text, size_t *begin, size_t *end)
{
    const unsigned char *bytes = (const unsigned char *)text;
    while (*begin < *end) {
        size_t len;
        if (!is_python_space(utf8_code_point(bytes + *begin, *end - *begin, &len)))
            break;
        *begin += len;
    }
    while (*end > *begin) {
        size_t start = *end - 1;
        while (start > *begin && (bytes[start] & 0xc0) == 0x80) start--;
        size_t len;
        if (!is_python_space(utf8_code_point(bytes + start, *end - start, &len)) ||
            start + len != *end)
            break;
        *end = start;
    }
}

/* Push text.strip() as ONE data segment. */
static void tb_push_stripped_text(token_builder *tb, ft_tokenizer *tok,
                                  const char *text)
{
    size_t begin = 0, end = strlen(text);
    python_strip_range(text, &begin, &end);
    if (end == begin) return;
    char *piece = malloc(end - begin + 1);
    if (!piece) {
        fprintf(stderr, "serve: qwen4 text alloc failed; pushed unstripped\n");
        tb_push_text(tb, tok, text);
        return;
    }
    memcpy(piece, text + begin, end - begin);
    piece[end - begin] = '\0';
    tb_push_text(tb, tok, piece);
    free(piece);
}

static const char Q4_TOOL_CALL_OPEN[] = "<tool_call>";
static const char Q4_TOOL_CALL_CLOSE[] = "</tool_call>";
static const char Q4_CALL_START[] = "<tool_call>\n<function=";

/* The tool-call part of an assistant body: each call is "<tool_call>" + "\n" as
 * protocol, the body up to the closing marker as ONE data segment, then
 * "</tool_call>".  Text that is not a well-formed call is pushed as data. */
static void q4_push_tool_calls(token_builder *tb, ft_tokenizer *tok, const char *calls)
{
    const int open_id = ft_token_to_id(tok, Q4_TOOL_CALL_OPEN);
    const int close_id = ft_token_to_id(tok, Q4_TOOL_CALL_CLOSE);
    const size_t open_len = strlen(Q4_TOOL_CALL_OPEN) + 1;   /* + the "\n" */
    const char *pos = calls;
    while (*pos) {
        const char *close = strstr(pos, Q4_TOOL_CALL_CLOSE);
        if (open_id < 0 || close_id < 0 || !close ||
            strncmp(pos, "<tool_call>\n", open_len) != 0) {
            tb_push_text(tb, tok, pos);
            return;
        }
        tb_push(tb, (uint32_t)open_id);
        tb_push_text(tb, tok, "\n");
        size_t body_len = (size_t)(close - (pos + open_len));
        char *body = malloc(body_len + 1);
        if (!body) return;
        memcpy(body, pos + open_len, body_len);
        body[body_len] = '\0';
        tb_push_text(tb, tok, body);
        free(body);
        tb_push(tb, (uint32_t)close_id);
        pos = close + strlen(Q4_TOOL_CALL_CLOSE);
    }
}

/* An assistant body = content (stripped at both ends) + calls straight after. */
static void q4_push_assistant_body(token_builder *tb, ft_tokenizer *tok,
                                   const char *body)
{
    const char *calls = strstr(body, Q4_CALL_START);
    size_t content_len = calls ? (size_t)(calls - body) : strlen(body);
    char *content = malloc(content_len + 1);
    if (!content) return;
    memcpy(content, body, content_len);
    content[content_len] = '\0';
    tb_push_stripped_text(tb, tok, content);
    free(content);
    if (calls) q4_push_tool_calls(tb, tok, calls);
}

/* One tool as the encoder normalises it, written as Python json.dumps does. */
static void q4_write_tool_json(const jr_value *tool, json_writer *jw)
{
    const jr_value *function = jr_object_get(tool, "function");
    const char *type = jr_as_string(jr_object_get(tool, "type"));
    if (function && type && strcmp(type, "function") == 0) {
        jr_to_json_tojson(tool, jw);
        return;
    }
    jw_raw(jw, "{\"type\": \"function\", \"function\": ");
    jr_to_json_tojson(function ? function : tool, jw);
    jw_raw(jw, "}");
}

/* The "# Tools" block: prose, one schema per line, the call format. */
static void q4_push_tools_block(token_builder *tb, ft_tokenizer *tok,
                                const jr_value *tools)
{
    tb_push_text(tb, tok,
                 "# Tools\n\n"
                 "You may call one or more functions to assist with the user query.\n\n"
                 "You are provided with function signatures within <tools></tools> XML tags:\n"
                 "<tools>\n");
    for (int i = 0; i < jr_array_len(tools); i++) {
        json_writer jw;
        if (!jw_init(&jw)) return;
        q4_write_tool_json(jr_array_get(tools, i), &jw);
        if (!jw.oom) tb_push_text(tb, tok, jw.data);
        jw_free(&jw);
        tb_push_text(tb, tok, "\n");
    }
    tb_push_text(tb, tok,
                 "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    tb_push_special(tb, tok, Q4_TOOL_CALL_OPEN);
    tb_push_text(tb, tok, "\n");
    tb_push_text(tb, tok,
                 "<function={function-name}>\n<parameter={parameter-name}>\n"
                 "{parameter-value}\n</parameter>\n</function>\n");
    tb_push_special(tb, tok, Q4_TOOL_CALL_CLOSE);
}

/* The effort word a request resolves to. */
static const char *q4_effort_word(sg_thinking_mode mode)
{
    switch (mode) {
    case SG_THINKING_OFF:          return "off";
    case SG_THINKING_EFFORT_LOW:   return "low";
    case SG_THINKING_EFFORT_XHIGH: return "xhigh";
    case SG_THINKING_DEFAULT:      return sg_no_think_enabled() ? "off" : "high";
    default:                       return "high";
    }
}

/* "<|im_start|>{role}\n" */
static void q4_push_role_open(token_builder *tb, ft_tokenizer *tok, const char *role)
{
    char header[32];
    snprintf(header, sizeof(header), "%s\n", role);
    tb_push_special(tb, tok, "<|im_start|>");
    tb_push_text(tb, tok, header);
}

/* "<|im_end|>\n" */
static void q4_push_role_close(token_builder *tb, ft_tokenizer *tok)
{
    tb_push_special(tb, tok, "<|im_end|>");
    tb_push_text(tb, tok, "\n");
}

/* The first system block: the effort sentence, then the tools block when the
 * request has tools. */
static void q4_push_first_system_block(token_builder *tb, ft_tokenizer *tok,
                                       sg_thinking_mode thinking, const jr_value *tools)
{
    char sentence[64];
    snprintf(sentence, sizeof(sentence), "Reasoning effort is set to %s.",
             q4_effort_word(thinking));
    q4_push_role_open(tb, tok, "system");
    tb_push_text(tb, tok, sentence);
    if (jr_kind(tools) == JR_ARRAY && jr_array_len(tools) > 0) {
        tb_push_text(tb, tok, "\n\n");
        q4_push_tools_block(tb, tok, tools);
    }
    q4_push_role_close(tb, tok);
}

/* "<think>" + reasoning.strip() + "</think>" */
static void q4_push_think_block(token_builder *tb, ft_tokenizer *tok,
                                const char *reasoning)
{
    tb_push_special(tb, tok, "<think>");
    tb_push_stripped_text(tb, tok, reasoning ? reasoning : "");
    tb_push_special(tb, tok, "</think>");
}

/* One message after the first block. */
static void q4_push_message(token_builder *tb, ft_tokenizer *tok, const sg_message *m)
{
    const char *role = m->role ? m->role : "user";
    const char *content = m->content ? m->content : "";
    q4_push_role_open(tb, tok, role);
    if (strcmp(role, "assistant") == 0) {
        q4_push_think_block(tb, tok, m->reasoning);
        q4_push_assistant_body(tb, tok, content);
        q4_push_role_close(tb, tok);
        return;
    }
    tb_push_text(tb, tok, content);
    if (strcmp(role, "tool") == 0) tb_push_text(tb, tok, "\n");
    q4_push_role_close(tb, tok);
}

static uint32_t *build_prompt_qwen4(struct pn_model *model, const sg_message *messages,
                                    int n_messages, const sg_prompt_opts *opts,
                                    int *n_out, sg_prompt_bounds *bounds)
{
    ft_tokenizer *tok = model->tokenizer;
    token_builder tb;
    if (!tb_init(&tb)) return NULL;
    q4_push_first_system_block(&tb, tok, opts->thinking, (const jr_value *)opts->tools);
    bounds->sys_len = tb.len;
    for (int i = 0; i < n_messages; i++)
        q4_push_message(&tb, tok, &messages[i]);
    bounds->turn_start = tb.len;
    tb_push_special(&tb, tok, "<|im_start|>");
    tb_push_text(&tb, tok, "assistant\n");
    bounds->think_prefill = tb_push_generation_prefill(&tb, tok, PN_CHAT_QWEN4,
                                                       opts->thinking);
    *n_out = tb.len;
    return tb.tokens;
}

/* ============================================================
 * Inkling 2 (the model's chat_template.jinja, in order): the tool_declare system message when there are
 * tools; each message as role token [+ name] + content blocks; the effort system message before the first
 * non-system message (or last); an assistant message's blocks are thinking, text, then its calls, and it ends
 * with <|content_model_end_sampling|>. No generation prompt.
 * ============================================================ */

/* Text that may hold control strings: each "<|...|>" the vocab spells exactly is its id, the rest is text
 * (the reference tokenizer splits a rendered prompt on its special tokens the same way). */
static void ik_push_mixed(token_builder *tb, ft_tokenizer *tok, const char *text)
{
    const char *at = text ? text : "", *open;

    while ((open = strstr(at, "<|")) != NULL) {
        const char *close = strstr(open + 2, "|>");
        int id = -1;
        char piece[64];

        if (close && (size_t)(close + 2 - open) < sizeof(piece)) {
            memcpy(piece, open, (size_t)(close + 2 - open));
            piece[close + 2 - open] = 0;
            id = ft_token_to_id(tok, piece);
            if (id >= 0 && (!ft_id_to_token(tok, id) || strcmp(ft_id_to_token(tok, id), piece) != 0))
                id = -1;
        }
        if (id < 0) {
            open += 2; /* not a control token: keep scanning past "<|" */
            continue;
        }
        if (open > at) {
            char *before = strndup(at, (size_t)(open - at));
            if (!before) return;
            tb_push_text(tb, tok, before);
            free(before);
        }
        tb_push(tb, (uint32_t)id);
        at = close + 2;
    }
    tb_push_text(tb, tok, at);
}

static const char *ik_role_token(const char *role)
{
    if (strcmp(role, "assistant") == 0) return "<|message_model|>";
    if (strcmp(role, "system") == 0) return "<|message_system|>";
    if (strcmp(role, "tool") == 0) return "<|message_tool|>";
    return "<|message_user|>";
}

/* "Thinking effort level: N" (the template's effort_map: off 0, low 0.2, high 0.9 = the default, xhigh 0.99). */
static void ik_push_effort(token_builder *tb, ft_tokenizer *tok, sg_thinking_mode mode)
{
    const char *level = "0.9";

    if (mode == SG_THINKING_OFF || (mode == SG_THINKING_DEFAULT && sg_no_think_enabled())) level = "0";
    else if (mode == SG_THINKING_EFFORT_LOW) level = "0.2";
    else if (mode == SG_THINKING_EFFORT_XHIGH) level = "0.99";
    tb_push_special(tb, tok, "<|message_system|>");
    tb_push_special(tb, tok, "<|content_text|>");
    tb_push_text(tb, tok, "Thinking effort level: ");
    tb_push_text(tb, tok, level);
    tb_push_special(tb, tok, "<|end_message|>");
}

/* The tool_declare block: [{"description","name","parameters","type"}] with every key sorted, compact. */
static void ik_push_tools(token_builder *tb, ft_tokenizer *tok, const jr_value *tools)
{
    json_writer jw;

    if (!jw_init(&jw)) return;
    jw_raw(&jw, "[");
    for (int i = 0; i < jr_array_len(tools); i++) {
        const jr_value *tool = jr_array_get(tools, i);
        const jr_value *fn = jr_object_get(tool, "function") ? jr_object_get(tool, "function") : tool;
        const char *description = jr_as_string(jr_object_get(fn, "description"));
        const char *name = jr_as_string(jr_object_get(fn, "name"));
        const char *type = jr_as_string(jr_object_get(tool, "type"));
        const jr_value *parameters = jr_object_get(fn, "parameters");

        jw_raw(&jw, i ? ",{\"description\":" : "{\"description\":");
        jw_string(&jw, description ? description : "");
        jw_raw(&jw, ",\"name\":");
        jw_string(&jw, name ? name : "");
        jw_raw(&jw, ",\"parameters\":");
        if (jr_kind(parameters) == JR_OBJECT && jr_object_member_count(parameters) > 0)
            jr_to_json_sorted(parameters, &jw);
        else
            jw_raw(&jw, "{}");
        jw_raw(&jw, ",\"type\":");
        jw_string(&jw, type && *type ? type : "function");
        jw_raw(&jw, "}");
    }
    jw_raw(&jw, "]");
    tb_push_special(tb, tok, "<|message_system|>");
    tb_push_text(tb, tok, "tool_declare");
    tb_push_special(tb, tok, "<|content_xml|>");
    if (!jw.oom) ik_push_mixed(tb, tok, jw.data);
    tb_push_special(tb, tok, "<|end_message|>");
    jw_free(&jw);
}

static void ik_push_message(token_builder *tb, ft_tokenizer *tok, const sg_message *m)
{
    const char *role = m->role ? m->role : "user";
    const bool assistant = strcmp(role, "assistant") == 0;
    const char *content = m->content ? m->content : "";
    /* An assistant message's calls (tc_join_assistant_history, Inkling dialect) start at its first call block. */
    const char *calls = assistant ? strstr(content, "<|message_model|>") : NULL;
    const size_t text_len = calls ? (size_t)(calls - content) : strlen(content);
    const bool reasoning = assistant && m->reasoning && m->reasoning[0];

    if (reasoning) {
        tb_push_special(tb, tok, "<|message_model|>");
        tb_push_special(tb, tok, "<|content_thinking|>");
        ik_push_mixed(tb, tok, m->reasoning);
        tb_push_special(tb, tok, "<|end_message|>");
    }
    if (text_len > 0 || !(assistant && (calls || reasoning))) {
        char *text = strndup(content, text_len);
        if (!text) return;
        tb_push_special(tb, tok, ik_role_token(role));
        if (strcmp(role, "tool") == 0 && m->name && m->name[0])
            tb_push_text(tb, tok, m->name);
        tb_push_special(tb, tok, "<|content_text|>");
        ik_push_mixed(tb, tok, text);
        tb_push_special(tb, tok, "<|end_message|>");
        free(text);
    }
    if (calls)
        ik_push_mixed(tb, tok, calls);
    if (assistant)
        tb_push_special(tb, tok, "<|content_model_end_sampling|>");
}

static uint32_t *build_prompt_inkling2(struct pn_model *model, const sg_message *messages,
                                       int n_messages, const sg_prompt_opts *opts,
                                       int *n_out, sg_prompt_bounds *bounds)
{
    ft_tokenizer *tok = model->tokenizer;
    const jr_value *tools = (const jr_value *)opts->tools;
    token_builder tb;
    bool effort = false;

    if (!tb_init(&tb)) return NULL;
    if (jr_array_len(tools) > 0)
        ik_push_tools(&tb, tok, tools);
    for (int i = 0; i < n_messages; i++) {
        const char *role = messages[i].role ? messages[i].role : "user";
        if (!effort && strcmp(role, "system") != 0) {
            bounds->sys_len = tb.len;
            ik_push_effort(&tb, tok, opts->thinking);
            effort = true;
        }
        ik_push_message(&tb, tok, &messages[i]);
    }
    if (!effort) {
        bounds->sys_len = tb.len;
        ik_push_effort(&tb, tok, opts->thinking);
    }
    bounds->turn_start = tb.len;
    bounds->think_prefill = 0;
    *n_out = tb.len;
    return tb.tokens;
}

int sg_resolve_qwen4_effort(sg_thinking_mode enable_thinking, const char *effort,
                            sg_thinking_mode *resolved, const char **error)
{
    static const struct { const char *word; sg_thinking_mode mode; } known[] = {
        { "xhigh", SG_THINKING_EFFORT_XHIGH }, { "high", SG_THINKING_EFFORT_HIGH },
        { "low", SG_THINKING_EFFORT_LOW },     { "off", SG_THINKING_OFF },
    };
    sg_thinking_mode level = SG_THINKING_DEFAULT;   /* DEFAULT = no effort named */
    if (effort && strcmp(effort, "none") == 0) effort = "off";
    if (effort) {
        level = (sg_thinking_mode)-1;
        for (size_t i = 0; i < sizeof(known) / sizeof(known[0]); i++)
            if (strcmp(effort, known[i].word) == 0) level = known[i].mode;
        if ((int)level < 0) {
            *error = "unsupported reasoning_effort; supported efforts are xhigh, high, low, "
                     "off and none";
            return -1;
        }
    }
    if (enable_thinking == SG_THINKING_OFF && level != SG_THINKING_DEFAULT &&
        level != SG_THINKING_OFF) {
        *error = "conflicting thinking settings: enable_thinking=false with a reasoning_effort "
                 "other than off";
        return -1;
    }
    if (enable_thinking == SG_THINKING_ON && level == SG_THINKING_OFF) {
        *error = "conflicting thinking settings: enable_thinking=true with reasoning_effort=off";
        return -1;
    }
    if (level != SG_THINKING_DEFAULT)           *resolved = level;
    else if (enable_thinking == SG_THINKING_OFF) *resolved = SG_THINKING_OFF;
    else if (enable_thinking == SG_THINKING_ON)  *resolved = SG_THINKING_EFFORT_HIGH;
    else                                         *resolved = SG_THINKING_DEFAULT;
    return 0;
}

uint32_t *sg_build_prompt_tokens(struct pn_model *model,
                                 const sg_message *messages, int n_messages,
                                 sg_thinking_mode thinking,
                                 int *n_out, int *sys_len_out,
                                 int *think_prefill_out)
{
    sg_prompt_bounds bounds;
    uint32_t *tokens = sg_build_prompt_tokens_bounded(model, messages,
                                                      n_messages, thinking,
                                                      n_out, &bounds);
    if (sys_len_out) *sys_len_out = tokens ? bounds.sys_len : 0;
    if (think_prefill_out) *think_prefill_out = tokens ? bounds.think_prefill : 0;
    return tokens;
}

/* Is messages[index] a tool result?  False outside [0, n_messages). */
static bool message_is_tool(const sg_message *messages, int n_messages, int index)
{
    if (index < 0 || index >= n_messages) return false;
    return messages[index].role && strcmp(messages[index].role, "tool") == 0;
}

uint32_t *sg_build_prompt_tokens_bounded(struct pn_model *model,
                                         const sg_message *messages,
                                         int n_messages,
                                         sg_thinking_mode thinking, int *n_out,
                                         sg_prompt_bounds *bounds)
{
    sg_prompt_opts opts = { .thinking = thinking, .tools = NULL };
    return sg_build_prompt_tokens_ex(model, messages, n_messages, &opts, n_out,
                                     bounds);
}

uint32_t *sg_build_prompt_tokens_ex(struct pn_model *model,
                                    const sg_message *messages, int n_messages,
                                    const sg_prompt_opts *opts, int *n_out,
                                    sg_prompt_bounds *bounds)
{
    ft_tokenizer *tok = model->tokenizer;
    const sg_thinking_mode thinking = opts->thinking;
    token_builder tb;
    memset(bounds, 0, sizeof(*bounds));
    if (model->chat_style == PN_CHAT_QWEN4)
        return build_prompt_qwen4(model, messages, n_messages, opts, n_out, bounds);
    if (model->chat_style == PN_CHAT_INKLING2)
        return build_prompt_inkling2(model, messages, n_messages, opts, n_out, bounds);
    if (!tb_init(&tb)) return NULL;

    /* Templates that lead with {{ bos_token }} (e.g. MiniCPM5) need BOS at
     * position 0 — the model was trained with it and degenerates to whitespace
     * without it.  Detected at load (model->chat_add_bos). */
    if (model->chat_add_bos) {
        int bid = ft_bos_id(tok);
        if (bid >= 0) tb_push(&tb, (uint32_t)bid);
    }

    for (int i = 0; i < n_messages; i++) {
        const char *role = messages[i].role ? messages[i].role : "user";
        char *trimmed = NULL;
        const char *content = template_content(
            model, messages[i].content ? messages[i].content : "", &trimmed);
        const char *reasoning = messages[i].reasoning;
        if (strcmp(role, "tool") == 0)
            tb_push_tool_response(&tb, tok, content,
                                  !message_is_tool(messages, n_messages, i - 1),
                                  !message_is_tool(messages, n_messages, i + 1));
        else if (reasoning && *reasoning && strcmp(role, "assistant") == 0 &&
                 sg_chat_style_is_think(model->chat_style))
            tb_push_assistant_think_turn(&tb, tok, reasoning, content);
        else
            tb_push_turn(&tb, tok, role, content);
        free(trimmed);
        if (i == 0 && strcmp(role, "system") == 0)
            bounds->sys_len = tb.len;
    }

    bounds->turn_start = tb.len;
    tb_push_special(&tb, tok, "<|im_start|>");
    tb_push_text(&tb, tok, "assistant\n");
    bounds->think_prefill = tb_push_generation_prefill(&tb, tok,
                                                       model->chat_style,
                                                       thinking);
    *n_out = tb.len;
    return tb.tokens;
}

uint32_t *sg_encode_history_think_block(struct pn_model *model,
                                        const char *reasoning, int *n_out)
{
    *n_out = 0;
    if (!model || !reasoning || !reasoning[0]) return NULL;
    /* Match sg_build_prompt_tokens exactly: a non-think chat style renders an
     * assistant history turn WITHOUT a think block whatever `reasoning` says, so
     * projecting one here would predict a prompt the builder never produces. */
    if (!sg_chat_style_is_think(model->chat_style)) return NULL;
    token_builder tb;
    if (!tb_init(&tb)) return NULL;
    if (model->chat_style == PN_CHAT_QWEN4)
        q4_push_think_block(&tb, model->tokenizer, reasoning);
    else
        tb_push_history_think_block(&tb, model->tokenizer, reasoning);
    if (tb.len <= 0) {
        free(tb.tokens);
        return NULL;
    }
    *n_out = tb.len;
    return tb.tokens;
}

uint32_t *sg_encode_assistant_content(struct pn_model *model, const char *text,
                                      int *n_out)
{
    *n_out = 0;
    if (!model || !text || !text[0]) return NULL;
    token_builder tb;
    if (!tb_init(&tb)) return NULL;
    if (model->chat_style == PN_CHAT_QWEN4)
        q4_push_assistant_body(&tb, model->tokenizer, text);
    else
        tb_push_assistant_content(&tb, model->tokenizer, text);
    if (tb.len <= 0) {
        free(tb.tokens);
        return NULL;
    }
    *n_out = tb.len;
    return tb.tokens;
}

/* ============================================================
 * Client-re-render projection
 * ============================================================ */

/* Re-render the serve's OWN parsed calls, with this turn's content, into
 * assistant-history syntax through the very function the next request's
 * `tool_calls` array will go through (tc_join_assistant_history, reached from
 * combine_assistant_tool_calls in openai_chat.c).
 *
 * The detour via JSON is deliberate and is the whole point: the calls are put
 * back into the exact OpenAI wire shape the reply is about to carry, then handed
 * to the shared join.  Rendering them any other way would be a SECOND
 * implementation of the history syntax, free to drift from the one that
 * actually runs next turn — and a one-token drift costs a full re-prefill.
 * Returns an owned string, or NULL on OOM / no calls. */
static char *render_own_turn_as_history(const char *content,
                                        const tc_tool_call *calls, int n,
                                        tc_dialect dialect)
{
    if (!calls || n <= 0) return NULL;
    json_writer jw;
    if (!jw_init(&jw)) return NULL;
    jw_raw(&jw, "[");
    for (int i = 0; i < n; i++) {
        if (i) jw_raw(&jw, ",");
        jw_raw(&jw, "{\"id\":");
        jw_string(&jw, calls[i].id ? calls[i].id : "");
        jw_raw(&jw, ",\"type\":\"function\",\"function\":{\"name\":");
        jw_string(&jw, calls[i].name ? calls[i].name : "");
        jw_raw(&jw, ",\"arguments\":");
        jw_string(&jw, calls[i].arguments ? calls[i].arguments : "{}");
        jw_raw(&jw, "}}");
    }
    jw_raw(&jw, "]");
    char *rendered = NULL;
    if (!jw.oom) {
        jr_value *dom = jr_parse(jw.data);
        rendered = tc_join_assistant_history(content, dom, dialect);
        jr_free(dom);
    }
    jw_free(&jw);
    return rendered;
}

uint32_t *sg_project_client_rerender(struct pn_model *model,
                                     const char *content, const char *tool_raw,
                                     const void *tools, tc_dialect dialect,
                                     int *n_out)
{
    *n_out = 0;
    if (!model) return NULL;
    if (!content) content = "";

    char *joined = NULL;
    if (tool_raw && tool_raw[0]) {
        tc_tool_call *calls = NULL;
        int n_calls = 0;
        if (tc_parse_tool_calls(tool_raw, (const jr_value *)tools, dialect,
                                &calls, &n_calls) == 0 && n_calls > 0)
            joined = render_own_turn_as_history(content, calls, n_calls, dialect);
        tc_tool_calls_free(calls, n_calls);
        /* A diverted block that will not parse back is a turn whose re-render we
         * cannot predict — disable the rung rather than record a guess. */
        if (!joined) return NULL;
    }

    /* The prompt builder then applies the template's content |trim to the
     * whole message (template_content); do the same here. */
    char *trimmed = NULL;
    const char *text = template_content(model, joined ? joined : content, &trimmed);
    uint32_t *ids = sg_encode_assistant_content(model, text, n_out);
    free(trimmed);
    free(joined);
    return ids;
}
