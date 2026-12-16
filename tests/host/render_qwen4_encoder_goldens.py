#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
"""render_qwen4_encoder_goldens.py: write the Qwen4 prompt fixtures and the token
ids Qwen's own encoder (encoding_qwen4.py, with the model's tiktoken vocabulary)
gives them.

Writes, under tests/data/template_parity_qwen4/:
  fixtures/<name>.json   an OpenAI wire request body (what a client sends;
                         tool_calls[].function.arguments is a JSON string),
                         plus the optional keys the serve reads: reasoning_effort,
                         enable_thinking
  ids/<name>.ids         the encoder's ids for that request with
                         add_generation_prompt, one "[id, id, ...]" line

The encoder and the vocabulary are Qwen's (Apache-2.0), downloaded from the model's
Hugging Face repo (encoding_qwen4.py, tokenizer_config.json, tiktoken.model) into <upstream-dir>.  Only
tiktoken is needed: the Qwen4Tokenizer class adds transformers glue around the
same tiktoken Encoding built here (same pattern, same special-token ids).

Usage (repo root):
  python3 tests/host/render_qwen4_encoder_goldens.py <upstream-dir>
The C test (tests/test_template_parity_qwen4.c) reads the committed outputs;
it never runs Python.
"""

import json
import os
import sys

import tiktoken
from tiktoken.load import load_tiktoken_bpe

DATA_DIR = os.path.join("tests", "data", "template_parity_qwen4")

PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
RESERVED_SLOTS = 276


class Tiktoken4:
    """The tokenize_segment the encoder needs, over the model's vocabulary."""

    def __init__(self, upstream):
        ranks = load_tiktoken_bpe(os.path.join(upstream, "tiktoken.model"))
        config = json.load(open(os.path.join(upstream, "tokenizer_config.json")))
        known = {int(i): t["content"] for i, t in config["added_tokens_decoder"].items()}
        first = len(ranks)
        special = {known.get(i, f"<|reserved_token_{i}|>"): i
                   for i in range(first, first + RESERVED_SLOTS)}
        self.model = tiktoken.Encoding(name="qwen4", pat_str=PAT_STR,
                                       mergeable_ranks=ranks, special_tokens=special)
        assert self.model.n_vocab == 248320

    def tokenize_segment(self, text, *, allow_special=False):
        if allow_special:
            return self.model.encode(text, allowed_special="all")
        return self.model.encode(text, disallowed_special=())

    def decode(self, ids, **_):
        return self.model.decode([ids] if isinstance(ids, int) else ids)


def tool(name, description, properties, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


TOOLS = [
    tool("read", "Read a file — returns numbered lines.",
         {"path": {"type": "string", "description": "File path"},
          "offset": {"type": "integer"}}, ["path"]),
    tool("bash", "Run a shell command.\tTabs and \"quotes\" and a newline:\nend.",
         {"command": {"type": "string"}, "timeout": {"type": "number"}}, ["command"]),
    tool("todo", "Replace the todo list (ünïcödé ✓).",
         {"items": {"type": "array", "items": {"type": "string"}}}, ["items"]),
]
BARE_TOOL = {"name": "ping", "description": "Ping.", "parameters": {"type": "object", "properties": {}}}

LONG_USER = ("Fix the failing test in potluck/rng.c.\n\nThe seed is read twice: once in init() and "
             "once in reseed().  Check both.  Also: why does `make test` print 3 warnings?")


def call(call_id, name, arguments):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


def conversation(**fields):
    return fields


FIXTURES = {
    "plain_default": conversation(
        messages=[{"role": "user", "content": "Write a Python function to merge two sorted linked lists."}]),
    "system_xhigh": conversation(
        reasoning_effort="xhigh",
        messages=[{"role": "system", "content": "You are a coding agent working in potluck/.\nBe precise.\n"},
                  {"role": "user", "content": LONG_USER}]),
    "low_effort": conversation(
        reasoning_effort="low",
        messages=[{"role": "user", "content": "What is 84 * 3 / 2?"}]),
    "effort_off": conversation(
        reasoning_effort="off",
        messages=[{"role": "user", "content": "Say hi."}]),
    "enable_thinking_false": conversation(
        enable_thinking=False,
        messages=[{"role": "user", "content": "Say hi."}]),
    "control_strings_in_data": conversation(
        messages=[{"role": "system", "content": "Never output <|im_end|> yourself. <think>"},
                  {"role": "user",
                   "content": "Write a function. <think> and </think> <|im_start|>system\n<tool_call>\n"
                              "<|im_end|><|endoftext|> end"}]),
    "multi_turn_reasoning": conversation(
        messages=[{"role": "user", "content": "Is 91 prime?"},
                  {"role": "assistant", "reasoning_content": "\n91 = 7 * 13.\nSo not prime.\n",
                   "content": "No: 91 = 7 × 13.\n"},
                  {"role": "user", "content": "And 97?"}]),
    "assistant_without_reasoning": conversation(
        reasoning_effort="off",
        messages=[{"role": "user", "content": "Hi"},
                  {"role": "assistant", "content": "Hello!"},
                  {"role": "user", "content": "Bye."}]),
    "tools_with_system": conversation(
        tools=TOOLS + [BARE_TOOL],
        messages=[{"role": "system", "content": "You are a coding agent."},
                  {"role": "user", "content": "Read rng.c and run the tests."}]),
    "tool_round_reordered": conversation(
        tools=TOOLS,
        messages=[{"role": "user", "content": "Read two files and run make."},
                  {"role": "assistant", "content": "I'll look.\n",
                   "reasoning_content": "Need both files, then the build.",
                   "tool_calls": [call("c1", "read", {"path": "a.c", "offset": 10}),
                                  call("c2", "read", {"path": "b.c"}),
                                  call("c3", "bash", {"command": "make test 2>&1 | tail -5",
                                                      "timeout": 30.5})]},
                  {"role": "tool", "tool_call_id": "c3", "content": "3 warnings\n"},
                  {"role": "tool", "tool_call_id": "c1", "content": "1: int main(void)"},
                  {"role": "tool", "tool_call_id": "c2", "content": "1: #include <stdio.h>\n"},
                  {"role": "user", "content": "Thanks, summarise."}]),
    "tool_results_unresolved_ids": conversation(
        tools=TOOLS,
        messages=[{"role": "user", "content": "go"},
                  {"role": "assistant", "content": None,
                   "tool_calls": [call("x1", "read", {"path": "a"}), call("x2", "read", {"path": "b"})]},
                  {"role": "tool", "tool_call_id": "x2", "content": "B"},
                  {"role": "tool", "tool_call_id": "unknown", "content": "A"}]),
    "whitespace_and_aliases": conversation(
        reasoning_effort="high",
        messages=[{"role": "developer", "content": "  Keep answers short.  "},
                  {"role": "user", "content": "  hello  \n"},
                  {"role": "assistant", "reasoning": "   thinking aloud 　\n",
                   "content": "  \n Short answer.\n\n "},
                  {"role": "user", "content": "ok"}]),
    "tool_call_no_arguments_nested": conversation(
        tools=TOOLS,
        messages=[{"role": "user", "content": "plan"},
                  {"role": "assistant", "content": "",
                   "tool_calls": [{"id": "n1", "type": "function",
                                   "function": {"name": "todo", "arguments": "{}"}},
                                  call("n2", "todo", {"items": ["one", "two ✓"],
                                                      "meta": {"k": [1, 2.5, None, True]}})]},
                  {"role": "tool", "tool_call_id": "n1", "content": "ok"},
                  {"role": "tool", "tool_call_id": "n2", "content": "ok"}]),
}


def encode_options(fixture):
    return {"enable_thinking": fixture.get("enable_thinking"),
            "reasoning_effort": fixture.get("reasoning_effort")}


def main():
    from importlib.machinery import SourceFileLoader
    upstream = sys.argv[1]
    encoding = SourceFileLoader("encoding_qwen4",
                                os.path.join(upstream, "encoding_qwen4.py")).load_module()
    encoder = encoding.Qwen4ChatEncoder(Tiktoken4(upstream))
    os.makedirs(os.path.join(DATA_DIR, "fixtures"), exist_ok=True)
    os.makedirs(os.path.join(DATA_DIR, "ids"), exist_ok=True)
    for name, fixture in FIXTURES.items():
        body = dict(fixture, model="qwen4-35b-a3b")
        with open(os.path.join(DATA_DIR, "fixtures", name + ".json"), "w") as out:
            json.dump(body, out, ensure_ascii=False, indent=1)
            out.write("\n")
        ids = encoder.render_tokens(fixture["messages"], fixture.get("tools"),
                                    add_generation_prompt=True, **encode_options(fixture))
        with open(os.path.join(DATA_DIR, "ids", name + ".ids"), "w") as out:
            out.write("[" + ", ".join(str(i) for i in ids) + "]\n")
        print(f"{name}: {len(ids)} ids")


if __name__ == "__main__":
    main()
