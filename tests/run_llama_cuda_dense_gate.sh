#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_llama_cuda_dense_gate.sh — the single-die CUDA dense forward against the CPU forward
# on ONE die (CUDA_VISIBLE_DEVICES from the caller), with a Qwen3 dense GGUF.
#
#   1. binaries: tests/test_llama_cuda_dense (USE_CUDA=1), its red builds and moltra-cuda.
#      "bins" mode builds them all on a CPU box (no GPU, no nvcc: PN_PTX_REGEN=0 uses the
#      foundry's committed PTX header) into <out>/bin; with GATE_BIN_DIR=<that dir> the run
#      uses them and builds nothing. Build on a box whose glibc is not newer than the GPU box's
#      (or on the GPU box itself): a binary built against a newer glibc does not start there;
#   2. fp32 weights, --strict: on-die arm, on-die without the decode graph, host arm — every
#      GPU run's greedy tokens equal the CPU's;
#   3. reports (no pass bar) native weights (BF16 kernels), f16 and q8_0, and the second
#      model if given (e.g. a Q8_0 GGUF of the same model);
#   4. with GATE_EXISTING=<gguf> and GATE_BASE_BIN=<moltra-cuda built from the base>: an
#      existing dense model (host arm) greedy through the CLI, the branch build and the base
#      build on this die; the two outputs must be equal;
#   5. red proof: the builds with -DPN_LLAMA_CUDA_RED=1 (decode scale) and 2 (prefill RoPE)
#      must FAIL the strict fp32 run.
#
#   bash tests/run_llama_cuda_dense_gate.sh <out dir> bins
#   [GATE_BIN_DIR=dir GATE_REF=ref1 GATE_REF2=ref2 GATE_EXISTING=m.gguf GATE_BASE_BIN=bin] \
#       bash tests/run_llama_cuda_dense_gate.sh <out dir> <model.gguf> [second.gguf]
# Writes <out>/DONE (BUILT for "bins") or <out>/FAILED; <out>/summary.txt.
set -uo pipefail
OUT=$(mkdir -p "${1:?out dir}" && cd "$1" && pwd)
MODEL=${2:?model.gguf or bins}
SECOND=${3:-}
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
note "moltra $(git rev-parse --short HEAD 2>/dev/null)"

if [ "$MODEL" = bins ]; then
    mkdir -p "$OUT/bin"
    mk() {   # target, extra CFLAGS, installed name
        rm -f "$1"
        make USE_CUDA=1 PORTABLE=1 PN_PTX_REGEN=0 CC="cc $2" "$1" > "$OUT/make_$3.txt" 2>&1 &&
            cp "$1" "$OUT/bin/$3"
    }
    mk tests/test_llama_cuda_dense "" test_llama_cuda_dense || fail "build"
    grep -E '(llama_cuda_|llama_forward_cuda|test_llama_cuda_dense)[a-z_]*\.c:[0-9]+:[0-9]+: warning' \
        "$OUT/make_test_llama_cuda_dense.txt" | sort -u >> "$OUT/summary.txt"
    for red in 1 2; do
        mk tests/test_llama_cuda_dense "-DPN_LLAMA_CUDA_RED=$red" test_llama_cuda_dense.red$red ||
            fail "red build $red"
    done
    mk moltra-cuda "" moltra-cuda || fail "cli build"
    rm -f tests/test_llama_cuda_dense moltra-cuda
    note "bins: $(ls "$OUT/bin" | tr '\n' ' ')"
    echo BUILT > "$OUT/BUILT"
    exit 0
fi

BIN=${GATE_BIN_DIR:?GATE_BIN_DIR: the bins mode output (no builds on the GPU box)}
for b in test_llama_cuda_dense test_llama_cuda_dense.red1 test_llama_cuda_dense.red2 moltra-cuda; do
    [ -x "$BIN/$b" ] || fail "missing $BIN/$b"
done
# One run: name, binary, then env assignments, then test args. Records the outcome line.
run() {
    local name=$1 bin=$2; shift 2
    local envs=()
    while [ $# -gt 0 ] && [[ $1 == *=* ]]; do envs+=("$1"); shift; done
    env "${envs[@]}" "$bin" "$@" > "$OUT/$name.txt" 2>&1
    local rc=$?
    note "$name rc=$rc: $(grep -E 'attention arm|step-0|identical|differ|graph captured|FAIL|passed' "$OUT/$name.txt" | tr -s ' ' | tr '\n' ';')"
    return $rc
}
T=$BIN/test_llama_cuda_dense
note "model $(basename "$MODEL"), die CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

run f32-ondie "$T" PN_LLAMA_GPU_WEIGHTS=f32 "$MODEL" --strict --gen "$GEN" $R1 || fail "f32 on-die strict"
run f32-nograph "$T" PN_LLAMA_GPU_WEIGHTS=f32 PN_LLAMA_CUDA_GRAPH=0 "$MODEL" --strict --gen "$GEN" $R1 ||
    fail "f32 no-graph strict"
run f32-hostarm "$T" PN_LLAMA_GPU_WEIGHTS=f32 PN_LLAMA_CUDA_HOST_ATTN=1 "$MODEL" --strict --gen "$GEN" $R1 ||
    fail "f32 host-arm strict"
run native "$T" PN_LLAMA_GPU_WEIGHTS=native "$MODEL" --gen "$GEN" $R1
run f16 "$T" PN_LLAMA_GPU_WEIGHTS=f16 "$MODEL" --gen "$GEN" $R1
run q8_0 "$T" PN_LLAMA_GPU_WEIGHTS=q8_0 "$MODEL" --gen "$GEN" $R1
[ -n "$SECOND" ] && run second-native "$T" PN_LLAMA_GPU_WEIGHTS=native "$SECOND" --gen "$GEN" $R2

if [ -n "${GATE_EXISTING:-}" ]; then
    [ -x "${GATE_BASE_BIN:-}" ] || fail "GATE_BASE_BIN is not a binary"
    for b in branch base; do
        bin=$BIN/moltra-cuda; [ $b = base ] && bin=$GATE_BASE_BIN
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
    if run "red$red" "$BIN/test_llama_cuda_dense.red$red" PN_LLAMA_GPU_WEIGHTS=f32 "$MODEL" --strict \
        --gen "$GEN" $R1; then
        fail "red $red did not fail"
    fi
done
echo DONE > "$OUT/DONE"
