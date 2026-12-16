#!/bin/sh
# Qwen4 port plan 2.1 gate G0h: Pantheon's engram row ids == the reference hash (a separate C
# port of the HF model's batch hash, tests/qwen4_ple_hash_ref.c) on 10,000 real tokens with EOS resets: the gate corpus tokenized
# with the real vocab, an EOS after every line and a double EOS after every 10th.
# Usage: sh tests/host/qwen4_ple_gate.sh <real model or header-only .gguf> [make vars...]
set -eu
GGUF=$1
shift
make -s "$@" tests/qwen4_tokenize_lines tests/qwen4_ple_rows tests/qwen4_ple_hash_ref
D=build/qwen4_ple
mkdir -p "$D"
./tests/qwen4_tokenize_lines "$GGUF" tests/data/qwen4_tok_corpus.txt 2>/dev/null |
    awk '{gsub(/[][,]/, " "); for (i = 1; i <= NF; i++) print $i; print 248044; if (NR % 10 == 0) print 248044}' |
    head -10000 > "$D/ids.txt"
test "$(wc -l < "$D/ids.txt")" -eq 10000
n_eos=$(grep -cx 248044 "$D/ids.txt")
./tests/qwen4_ple_rows "$GGUF" "$D/ids.txt" > "$D/pantheon_rows.txt"
./tests/qwen4_ple_hash_ref "$GGUF" "$D/ids.txt" > "$D/ref_rows.txt"
if ! cmp -s "$D/pantheon_rows.txt" "$D/ref_rows.txt"; then
    echo "qwen4_ple_gate: FAIL ($(paste -d '|' "$D/pantheon_rows.txt" "$D/ref_rows.txt" | awk -F'|' '$1 != $2' | wc -l) of 10000 tokens differ)" >&2
    exit 1
fi
echo "qwen4_ple_gate: PASS: 10000 of 10000 tokens ($n_eos EOS) identical, $(head -1 "$D/ref_rows.txt" | wc -w) heads each"
