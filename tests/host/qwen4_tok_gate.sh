#!/bin/sh
# Qwen4 port plan 1.5 gate: Pantheon's ids for every line of tests/data/qwen4_tok_corpus.txt
# (message text, specials off) must equal llama.cpp's (the oracle's tok_lines, same corpus,
# same vocab GGUF, one "[ids]" line per input line). Prints the first mismatches.
# The corpus is a fixed fixture: 1,400 lines of this repo's C sources (every 7th non-empty line
# of src/ at the commit that added it), 300 mixed-script / number / whitespace / punctuation
# lines and 300 lines carrying every Qwen4 control-token string inside ordinary text.
# Usage: sh tests/host/qwen4_tok_gate.sh <vocab.gguf> <llama_ids.txt> [make vars...]
set -eu
VOCAB=$1
LLAMA=$2
shift 2
make -s "$@" tests/qwen4_tokenize_lines
mkdir -p build/qwen4_tok
./tests/qwen4_tokenize_lines "$VOCAB" tests/data/qwen4_tok_corpus.txt > build/qwen4_tok/pantheon_ids.txt 2>/dev/null
n=$(wc -l < tests/data/qwen4_tok_corpus.txt)
test "$(wc -l < build/qwen4_tok/pantheon_ids.txt)" -eq "$n"
test "$(wc -l < "$LLAMA")" -eq "$n"
bad=$(paste -d '\t' build/qwen4_tok/pantheon_ids.txt "$LLAMA" | awk -F '\t' '$1 != $2' | wc -l)
if [ "$bad" -ne 0 ]; then
    echo "qwen4_tok_gate: FAIL: $bad of $n lines differ" >&2
    paste -d '\t' build/qwen4_tok/pantheon_ids.txt "$LLAMA" | awk -F '\t' '$1 != $2 {print NR": pantheon "$1"\n"NR":    llama "$2}' | head -12 >&2
    exit 1
fi
echo "qwen4_tok_gate: PASS: $n of $n lines identical"
