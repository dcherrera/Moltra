#!/bin/sh
# Qwen4 port plan 6.3 gate: the token ids Pantheon builds for 13 conversations (tools, all four
# efforts, reordered tool results, control strings inside data) must equal the ids Qwen's own
# encoder (encoding_qwen4.py + the model's tiktoken vocab) gives them.  The expected ids are
# committed (tests/data/template_parity_qwen4/ids, written by render_qwen4_encoder_goldens.py);
# only the vocabulary is needed here (a header-only Qwen4 GGUF is enough).
# Usage: sh tests/host/qwen4_template_gate.sh <vocab.gguf> [make vars...]
set -eu
VOCAB=$1
shift
make -s "$@" tests/test_template_parity_qwen4
./tests/test_template_parity_qwen4 "$VOCAB"
