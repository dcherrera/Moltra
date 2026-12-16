#!/bin/sh
# Red proof for tests/host/qwen4_template_gate.sh: each mutation of the Qwen4 prompt code must make
# the id gate FAIL.  A mutation that leaves it green would mean the gate measures nothing.
# Mutates the sources in place and restores them on exit; deletes the test binary before every
# build (make 3.81 skips an edit made in the same second as the last build).
# Usage: sh tests/host/qwen4_template_red.sh <vocab.gguf> [make vars...]
set -eu
VOCAB=$1
shift
MAKEVARS="$*"
PROMPT=src/serve/serve_prompt_tokens.c
CHAT=src/serve/openai_chat.c
BACKUP=build/qwen4_red
mkdir -p "$BACKUP"
cp -p "$PROMPT" "$BACKUP/prompt.c"
cp -p "$CHAT" "$BACKUP/chat.c"
restore() { cp -p "$BACKUP/prompt.c" "$PROMPT"; cp -p "$BACKUP/chat.c" "$CHAT"; rm -f tests/test_template_parity_qwen4; }
trap restore EXIT

fails=0
run_mutation() {   # name file perl-expression
    name=$1; file=$2; expr=$3
    restore
    perl -0pi -e "$expr" "$file"
    if cmp -s "$file" "$BACKUP/$( [ "$file" = "$PROMPT" ] && echo prompt.c || echo chat.c )"; then
        echo "red: $name: MUTATION DID NOT APPLY" >&2; exit 2
    fi
    rm -f tests/test_template_parity_qwen4
    make -s $MAKEVARS tests/test_template_parity_qwen4 >/dev/null 2>&1 || { echo "red: $name: build failed" >&2; exit 2; }
    if ./tests/test_template_parity_qwen4 "$VOCAB" >/dev/null 2>&1; then
        echo "red: $name: STILL GREEN (gate is blind to it)"; fails=$((fails + 1))
    else
        echo "red: $name: fails as it should"
    fi
}

run_mutation "no strip of reasoning/content" "$PROMPT" 's/python_strip_range\(text, &begin, &end\);/(void)python_strip_range;/'
run_mutation "tool results not reordered"    "$CHAT"   's/order_tool_result_run\(messages, sources, run_start, i, last_calls\);/(void)0;/'
run_mutation "effort off omits </think>"     "$PROMPT" 's/if \(sg_thinking_suppressed\(thinking\)\)\n            tb_push_special\(tb, tok, "<\/think>"\);/(void)0;/'
run_mutation "tools json without its newline" "$PROMPT" 's/jw_free\(&jw\);\n        tb_push_text\(tb, tok, "\\n"\);/jw_free(&jw);/'
run_mutation "calls separated by newline"    "$PROMPT" 's/tb_push_text\(tb, tok, body\);\n        free\(body\);/tb_push_text(tb, tok, body);\n        tb_push_text(tb, tok, "\\n");\n        free(body);/'
run_mutation "effort word wrong"             "$PROMPT" 's/case SG_THINKING_EFFORT_LOW:   return "low";/case SG_THINKING_EFFORT_LOW:   return "lo";/'
restore
trap - EXIT
rm -f tests/test_template_parity_qwen4
make -s $MAKEVARS tests/test_template_parity_qwen4 >/dev/null 2>&1
./tests/test_template_parity_qwen4 "$VOCAB" >/dev/null 2>&1 || { echo "red: restored tree is NOT green" >&2; exit 1; }
test "$fails" -eq 0 && echo "qwen4_template_red: PASS: every mutation fails the gate" || { echo "qwen4_template_red: FAIL: $fails mutations stayed green" >&2; exit 1; }
