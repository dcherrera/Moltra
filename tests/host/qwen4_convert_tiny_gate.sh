#!/bin/sh
# Qwen4 converter plan 0.3 gate on a tiny checkpoint (tests/qwen4_tiny_hf): our C converter vs
# llama.cpp's own convert_hf_to_gguf.py (the oracle; BF16 and Q8_0, trunk and MTP), tensor by
# tensor and key by key (tests/qwen4exp_gguf_diff); determinism (two runs, same sha256); the
# engram shard form; Pantheon binds every output. The oracle needs a Python with torch,
# safetensors and transformers, and a llama.cpp checkout at the pinned commit.
# Usage: sh tests/host/qwen4_convert_tiny_gate.sh <oracle python> <llama.cpp dir> <real hf_meta dir> [make vars]
set -eu
PY=$1; LC=$2; META=$3; shift 3
D=build/q4conv
make -s "$@" tools/qwen4exp_convert tests/qwen4exp_load_check tests/qwen4exp_gguf_diff tests/qwen4_tiny_hf
rm -rf "$D/tiny_hf"; mkdir -p "$D"
./tests/qwen4_tiny_hf "$META" "$D/tiny_hf" >/dev/null
for t in bf16 q8_0; do
    KMP_DUPLICATE_LIB_OK=TRUE "$PY" "$LC/convert_hf_to_gguf.py" "$D/tiny_hf" --outtype $t --no-mtp --outfile "$D/ref_trunk_$t.gguf" >/dev/null 2>&1
    KMP_DUPLICATE_LIB_OK=TRUE "$PY" "$LC/convert_hf_to_gguf.py" "$D/tiny_hf" --outtype $t --mtp --outfile "$D/ref_mtp_$t.gguf" >/dev/null 2>&1
done
./tools/qwen4exp_convert --model "$D/tiny_hf" --out "$D/our_trunk_bf16.gguf" --mtp "$D/our_mtp_bf16.gguf" --bf16 >/dev/null
./tools/qwen4exp_convert --model "$D/tiny_hf" --out "$D/our_trunk_q8.gguf" --mtp "$D/our_mtp_q8.gguf" > "$D/sha_1.txt"
./tools/qwen4exp_convert --model "$D/tiny_hf" --out "$D/our_trunk_q8.gguf" --mtp "$D/our_mtp_q8.gguf" > "$D/sha_2.txt"
cmp -s "$D/sha_1.txt" "$D/sha_2.txt" || { echo "qwen4_convert_tiny_gate: FAIL: not deterministic" >&2; exit 1; }
./tools/qwen4exp_convert --model "$D/tiny_hf" --out "$D/our_split-00001-of-00002.gguf" --engram "$D/our_split-00002-of-00002.gguf" >/dev/null
fail=0
for p in "trunk_bf16 trunk_bf16" "mtp_bf16 mtp_bf16" "trunk_q8 trunk_q8_0" "mtp_q8 mtp_q8_0"; do
    set -- $p
    ./tests/qwen4exp_gguf_diff tensors "$D/ref_$2.gguf" "$D/our_$1.gguf" > "$D/check.txt" || fail=1
    tail -1 "$D/check.txt"
    ./tests/qwen4exp_gguf_diff meta "$D/ref_$2.gguf" "$D/our_$1.gguf" > "$D/check.txt" || fail=1
    tail -1 "$D/check.txt"
done
./tests/qwen4exp_gguf_diff windows "$D/ref_trunk_q8_0.gguf" "$D/our_split-00001-of-00002.gguf" "$D/our_split-00002-of-00002.gguf" > "$D/check.txt" || fail=1
tail -1 "$D/check.txt"
# our pure Q8_0 = the oracle's BF16 re-quantized, every tensor (incl. those its Q8_0 keeps BF16)
./tests/qwen4exp_gguf_diff bf16 "$D/ref_trunk_bf16.gguf" "$D/our_split-00001-of-00002.gguf" "$D/our_split-00002-of-00002.gguf" > "$D/check.txt" || fail=1
tail -1 "$D/check.txt"
./tests/qwen4exp_gguf_diff bf16 "$D/ref_mtp_bf16.gguf" "$D/our_mtp_q8.gguf" > "$D/check.txt" || fail=1
tail -1 "$D/check.txt"
./tests/qwen4exp_load_check "$D/our_trunk_q8.gguf" - "$D/our_mtp_q8.gguf" > "$D/check.txt" || fail=1
tail -1 "$D/check.txt"
./tests/qwen4exp_load_check "$D/our_split-00001-of-00002.gguf" "$D/our_split-00002-of-00002.gguf" > "$D/check.txt" || fail=1
tail -1 "$D/check.txt"
[ $fail -eq 0 ] && echo "qwen4_convert_tiny_gate: PASS" || { echo "qwen4_convert_tiny_gate: FAIL" >&2; exit 1; }
