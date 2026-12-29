#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_vocoder_cuda_gate.sh — the CUDA vocoder table and Kokoro on ONE die (CUDA_VISIBLE_DEVICES
# from the caller) against the CPU table.
#
#   1. builds tests/test_vocoder_ops_cuda and tests/kokoro_cuda_check (USE_CUDA=1; FOUNDRY from
#      the environment or the Makefile's default);
#   2. test_vocoder_ops_cuda must pass; rebuilt with VC_RED=1 .. 8 it must fail; then the
#      clean build again;
#   3. with a model: kokoro_cuda_check <model> <voice> <ids> [seed] must pass (durations
#      identical, waveform SNR vs the CPU >= 35 dB, line by line); its @assay lines are kept;
#      then on 3 lines with a 200 dB bound it must fail. CPU_REF=<dir> compares against a CPU dump
#      (kokoro_cuda_check --cpu-dump, made on a CPU box) instead of running the CPU oracle here.
#
#   bash tests/run_vocoder_cuda_gate.sh <out dir> [<kokoro.gguf|.ingot> <voice> <ids.txt> [seed]] [build]
# Writes <out>/DONE (BUILT for "build", no GPU) or <out>/FAILED; <out>/summary.txt,
# <out>/metrics.txt.
set -uo pipefail
OUT=$(mkdir -p "${1:?out dir}" && cd "$1" && pwd) && [ -w "$OUT" ] || { echo "cannot write $1" >&2; exit 2; }
shift
MODE=run
[ "${!#:-}" = build ] && { MODE=build; set -- "${@:1:$(($# - 1))}"; }
MODEL=${1:-}
VOICE=${2:-af_heart}
IDS=${3:-}
SEED=${4:-1}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
rm -f "$OUT/DONE" "$OUT/BUILT" "$OUT/FAILED" "$OUT/summary.txt" "$OUT/metrics.txt"
fail() { echo "FAILED: $1" > "$OUT/FAILED"; echo "FAILED: $1" >> "$OUT/summary.txt"; echo "@assay done"; exit 1; }
note() { echo "$*" | tee -a "$OUT/summary.txt"; }
cd "$ROOT" || fail cd

build_ops() {   # VC_RED value in $1 (empty: clean)
    rm -f tests/test_vocoder_ops_cuda
    make USE_CUDA=1 ${1:+VC_RED=$1} tests/test_vocoder_ops_cuda > "$OUT/make_ops$1.txt" 2>&1
}

note "moltra $(git rev-parse --short HEAD 2>/dev/null)"
build_ops "" || { tail -30 "$OUT/make_ops.txt" >> "$OUT/summary.txt"; fail "build test_vocoder_ops_cuda"; }
grep -E 'vocoder_ops_cuda[a-z_]*\.c:[0-9]+:[0-9]+: warning|kokoro_cuda_check\.c:[0-9]+:[0-9]+: warning' \
    "$OUT/make_ops.txt" | sort -u >> "$OUT/summary.txt"
if [ -n "$MODEL" ]; then
    rm -f tests/kokoro_cuda_check
    make USE_CUDA=1 tests/kokoro_cuda_check > "$OUT/make_check.txt" 2>&1 ||
        { tail -30 "$OUT/make_check.txt" >> "$OUT/summary.txt"; fail "build kokoro_cuda_check"; }
fi
if [ "$MODE" = build ]; then echo BUILT > "$OUT/BUILT"; exit 0; fi

note "die CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
./tests/test_vocoder_ops_cuda > "$OUT/ops.txt" 2>&1
rc=$?
note "ops rc=$rc: $(grep -E 'FAIL|launches|within' "$OUT/ops.txt" | head -12 | tr -s ' ' | tr '\n' ';')"
[ "$rc" = 0 ] || fail "test_vocoder_ops_cuda"
for red in 1 2 3 4 5 6 7 8; do
    build_ops "$red" || fail "red build $red"
    ./tests/test_vocoder_ops_cuda > "$OUT/red$red.txt" 2>&1
    rrc=$?
    note "red $red rc=$rrc: $(grep -E 'FAIL' "$OUT/red$red.txt" | head -3 | tr -s ' ' | tr '\n' ';')"
    [ "$rrc" = 1 ] || fail "red $red did not fail (rc=$rrc)"
done
build_ops "" || fail "restore build"

if [ -n "$MODEL" ]; then
    mkdir -p "$OUT/wav"
    ./tests/kokoro_cuda_check "$MODEL" "$VOICE" "$IDS" "$SEED" "$OUT/wav" ${CPU_REF:+--cpu-ref "$CPU_REF"} > "$OUT/kokoro.txt" 2>&1
    rc=$?
    grep '^@assay metric' "$OUT/kokoro.txt" | tee -a "$OUT/metrics.txt"
    note "kokoro rc=$rc: $(grep -E '^load on|^kokoro_cuda_check' "$OUT/kokoro.txt" | tr -s ' ' | tr '\n' ';')"
    grep -E 'DIFFER|die:|CPU:' "$OUT/kokoro.txt" | head -20 >> "$OUT/summary.txt"
    [ "$rc" = 0 ] || fail "kokoro_cuda_check rc=$rc"
    # Red: the same check with an SNR bound no build can meet must fail.
    grep -P "\t" "$IDS" | head -3 > "$OUT/ids_red.txt"
    KOKORO_MIN_SNR_DB=200 ./tests/kokoro_cuda_check "$MODEL" "$VOICE" "$OUT/ids_red.txt" "$SEED" ${CPU_REF:+--cpu-ref "$CPU_REF"} > "$OUT/kokoro_red.txt" 2>&1
    rrc=$?
    note "kokoro red (200 dB bound) rc=$rrc: $(grep -E '^kokoro_cuda_check' "$OUT/kokoro_red.txt")"
    [ "$rrc" = 1 ] || fail "kokoro red did not fail (rc=$rrc)"
fi
echo DONE > "$OUT/DONE"
echo "@assay done"
