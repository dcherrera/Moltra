#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_llama_cuda_dense_gate.sh — the single-die CUDA dense forward against the CPU forward
# on ONE die (CUDA_VISIBLE_DEVICES from the caller), with a Qwen3 dense GGUF.
#
#   1. builds tests/test_llama_cuda_dense (USE_CUDA=1);
#   2. fp32 weights, --strict: on-die arm, on-die without the decode graph, host arm — every
#      GPU run's greedy tokens equal the CPU's;
#   3. reports (no pass bar) native weights (BF16 kernels), f16 and q8_0, and the second
#      model if given (e.g. a Q8_0 GGUF of the same model);
#   4. with GATE_EXISTING=<gguf> and GATE_BASE_BIN=<moltra built from the base>: an existing
#      dense model (host arm) greedy through the CLI, the branch build and the base build on
#      this die; the two outputs must be equal;
#   5. red proof: rebuilt with -DPN_LLAMA_CUDA_RED=1 (decode scale) and 2 (prefill RoPE), the
#      strict fp32 run must FAIL; then the clean build again.
#
#   [GATE_REF=ref1 GATE_REF2=ref2 GATE_EXISTING=m.gguf GATE_BASE_BIN=bin] bash tests/run_llama_cuda_dense_gate.sh <out dir> <model.gguf> [second.gguf] [build]
# Writes <out>/DONE (BUILT for "build", no GPU) or <out>/FAILED; <out>/summary.txt.
set -uo pipefail
OUT=$(mkdir -p "${1:?out dir}" && cd "$1" && pwd)
MODEL=${2:?model.gguf}
SECOND=${3:-}
MODE=${4:-run}
[ "$SECOND" = build ] && { SECOND=; MODE=build; }
ROOT=$(cd "$(dirname "$0")/.." && pwd)
GEN=${GATE_GEN:-48}
EXISTING_PROMPT="The capital of France is Paris. The capital of Japan is Tokyo. The capital of Italy is"
# CPU references made on a CPU box (test_llama_cuda_dense --cpu-ref FILE): without one the
# test runs the CPU forward in process, which needs the host RAM for both.
R1=${GATE_REF:+--ref $GATE_REF}
R2=${GATE_REF2:+--ref $GATE_REF2}
rm -f "$OUT/DONE" "$OUT/BUILT" "$OUT/FAILED" "$OUT/summary.txt"
fail() { echo "FAILED: $1" > "$OUT/FAILED"; echo "FAILED: $1" >> "$OUT/summary.txt"; exit 1; }
note() { echo "$*" | tee -a "$OUT/summary.txt"; }
cd "$ROOT" || fail cd

build() {   # extra CFLAGS in $1
    rm -f tests/test_llama_cuda_dense
    make USE_CUDA=1 CC="cc $1" tests/test_llama_cuda_dense > "$OUT/make.txt" 2>&1
}
# One run: name, then env assignments, then test args. Records the outcome line.
run() {
    local name=$1; shift
    local envs=()
    while [ $# -gt 0 ] && [[ $1 == *=* ]]; do envs+=("$1"); shift; done
    env "${envs[@]}" ./tests/test_llama_cuda_dense "$@" > "$OUT/$name.txt" 2>&1
    local rc=$?
    note "$name rc=$rc: $(grep -E 'attention arm|step-0|identical|differ|graph captured|FAIL|passed' "$OUT/$name.txt" | tr -s ' ' | tr '\n' ';')"
    return $rc
}

note "moltra $(git rev-parse --short HEAD 2>/dev/null) model $(basename "$MODEL")"
build "" || { tail -30 "$OUT/make.txt" >> "$OUT/summary.txt"; fail "build"; }
if grep -q 'warning:' "$OUT/make.txt"; then note "compiler warnings: $(grep -c 'warning:' "$OUT/make.txt")"; fi
grep -E '(llama_cuda_|llama_forward_cuda|test_llama_cuda_dense)[a-z_]*\.c:[0-9]+:[0-9]+: warning' "$OUT/make.txt" | sort -u >> "$OUT/summary.txt"
if [ "$MODE" = build ]; then echo BUILT > "$OUT/BUILT"; exit 0; fi
note "die CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

run f32-ondie PN_LLAMA_GPU_WEIGHTS=f32 "$MODEL" --strict --gen "$GEN" $R1 || fail "f32 on-die strict"
run f32-nograph PN_LLAMA_GPU_WEIGHTS=f32 PN_LLAMA_CUDA_GRAPH=0 "$MODEL" --strict --gen "$GEN" $R1 || fail "f32 no-graph strict"
run f32-hostarm PN_LLAMA_GPU_WEIGHTS=f32 PN_LLAMA_CUDA_HOST_ATTN=1 "$MODEL" --strict --gen "$GEN" $R1 || fail "f32 host-arm strict"
run native PN_LLAMA_GPU_WEIGHTS=native "$MODEL" --gen "$GEN" $R1
run f16 PN_LLAMA_GPU_WEIGHTS=f16 "$MODEL" --gen "$GEN" $R1
run q8_0 PN_LLAMA_GPU_WEIGHTS=q8_0 "$MODEL" --gen "$GEN" $R1
[ -n "$SECOND" ] && run second-native PN_LLAMA_GPU_WEIGHTS=native "$SECOND" --gen "$GEN" $R2

if [ -n "${GATE_EXISTING:-}" ]; then
    [ -x "${GATE_BASE_BIN:-}" ] || fail "GATE_BASE_BIN is not a binary"
    rm -f moltra-cuda && make USE_CUDA=1 moltra-cuda > "$OUT/make_cli.txt" 2>&1 || fail "cli build"
    for b in branch base; do
        bin=./moltra-cuda; [ $b = base ] && bin=$GATE_BASE_BIN
        "$bin" --model "$GATE_EXISTING" --raw --prompt "$EXISTING_PROMPT" \
            --max-tokens "$GEN" --temperature 0 > "$OUT/existing-$b.txt" 2> "$OUT/existing-$b.err" ||
            fail "existing model on the $b build"
    done
    if ! cmp -s "$OUT/existing-branch.txt" "$OUT/existing-base.txt"; then
        diff "$OUT/existing-base.txt" "$OUT/existing-branch.txt" | head -20 >> "$OUT/summary.txt"
        fail "existing model output differs from the base build"
    fi
    # The comparison can fail: one token fewer on the base build must differ.
    "$GATE_BASE_BIN" --model "$GATE_EXISTING" --raw --prompt "$EXISTING_PROMPT" --max-tokens $((GEN - 1)) \
        --temperature 0 > "$OUT/existing-red.txt" 2>/dev/null
    ! cmp -s "$OUT/existing-red.txt" "$OUT/existing-base.txt" || fail "existing-model red did not differ"
    note "existing $(basename "$GATE_EXISTING"): branch == base ($(wc -c < "$OUT/existing-base.txt") bytes)"
fi

for red in 1 2; do
    build "-DPN_LLAMA_CUDA_RED=$red" || fail "red build $red"
    if run "red$red" PN_LLAMA_GPU_WEIGHTS=f32 "$MODEL" --strict --gen "$GEN" $R1; then
        fail "red $red did not fail"
    fi
done
build "" || fail "restore build"
echo DONE > "$OUT/DONE"
