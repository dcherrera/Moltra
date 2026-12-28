#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_asr_g1c_gate.sh — the Qwen3-ASR K80 parity gate (G1c) with tests/asr_g1c, in three steps:
#
#   bins <out>                      a CPU box (no GPU, no nvcc: PN_PTX_REGEN=0 uses the foundry's committed
#                                   PTX header): asr_g1c and its red build (-DPN_LLAMA_CUDA_RED=1, decode
#                                   scale) into <out>/bin
#   oracle <out> <model> <wav dir>  a CPU box, GATE_BIN_DIR=<bins out>/bin: the CPU oracle on every
#                                   <wav dir>/<id>.wav into <out>/cpu
#   die <out> <model> <wav dir>     ONE die (CUDA_VISIBLE_DEVICES from the caller), GATE_BIN_DIR and
#                                   GATE_ORACLE=<oracle out>/cpu: each arm loads the model once, runs every
#                                   clip and is compared with the oracle:
#                                     k80-bf16, the default (decoder BF16 kernels, encoder SGEMM on
#                                       f32 copies) must PASS;
#                                     k80-f32 (decoder f32, encoder BF16 batched matvec: every
#                                       weight exact) must PASS;
#                                     bf16-nx (decoder BF16, encoder batched matvec): reported;
#                                     k80-f16 (decoder f16; a tensor f16 cannot hold exactly stays
#                                       f32, which on Qwen3-ASR is every matmul weight): reported;
#                                     red (the red build, the default) must FAIL.
#
# Writes <out>/DONE (BUILT for bins) or <out>/FAILED; <out>/summary.txt.
set -uo pipefail
MODE=${1:?bins, oracle or die}
OUT=$(mkdir -p "${2:?out dir}" && cd "$2" && pwd)
ROOT=$(cd "$(dirname "$0")/.." && pwd)
export PN_SESSION_MAX_CTX=${PN_SESSION_MAX_CTX:-4096}   # a 35 s clip is ~500 positions (default 40000 = ~9 GB)
rm -f "$OUT/DONE" "$OUT/BUILT" "$OUT/FAILED" "$OUT/summary.txt"
fail() { echo "FAILED: $1" > "$OUT/FAILED"; echo "FAILED: $1" >> "$OUT/summary.txt"; exit 1; }
note() { echo "$*" | tee -a "$OUT/summary.txt"; }

if [ "$MODE" = bins ]; then
    cd "$ROOT" || fail cd
    note "moltra $(git rev-parse --short HEAD 2>/dev/null)"
    mkdir -p "$OUT/bin"
    for red in "" 1; do
        name=asr_g1c${red:+.red$red}
        rm -f tests/asr_g1c
        make USE_CUDA=1 PORTABLE=1 PN_PTX_REGEN=0 CC="cc ${red:+-DPN_LLAMA_CUDA_RED=$red}" tests/asr_g1c \
            > "$OUT/make_$name.txt" 2>&1 && cp tests/asr_g1c "$OUT/bin/$name" || fail "build $name"
    done
    rm -f tests/asr_g1c
    note "bins: $(ls "$OUT/bin" | tr '\n' ' ')"
    echo BUILT > "$OUT/BUILT"
    exit 0
fi

MODEL=${3:?model}
WAVS=$(cd "${4:?wav dir}" && pwd) || fail "wav dir"
BIN=${GATE_BIN_DIR:?GATE_BIN_DIR: the bins step output}
for b in asr_g1c asr_g1c.red1; do [ -x "$BIN/$b" ] || fail "missing $BIN/$b"; done
for w in "$WAVS"/*.wav; do printf '%s\t%s\n' "$(basename "$w" .wav)" "$w"; done > "$OUT/list.tsv"
note "model $(basename "$MODEL"), $(wc -l < "$OUT/list.tsv" | tr -d ' ') clips"

# One arm: name, binary, then env assignments. Runs every clip into <out>/<name>; records load + RSS lines.
arm() {
    local name=$1 bin=$2; shift 2
    rm -rf "${OUT:?}/$name"
    env "$@" "$bin" run --model "$MODEL" --list "$OUT/list.tsv" --out "$OUT/$name" ${CPU_ARG:-} \
        > "$OUT/$name.txt" 2>"$OUT/$name.err"
    local rc=$?
    note "$name rc=$rc: $(grep -E '^load|clips' "$OUT/$name.txt" | tr '\n' ';')"
    return $rc
}

if [ "$MODE" = oracle ]; then
    # PN_ASR_REF=1: the reference op table, where a build also has a faster CPU one
    CPU_ARG=--cpu arm cpu "$BIN/asr_g1c" PN_ASR_REF=1 || fail "CPU oracle run"
    echo DONE > "$OUT/DONE"
    exit 0
fi

[ "$MODE" = die ] || fail "mode $MODE"
ORACLE=${GATE_ORACLE:?GATE_ORACLE: the cpu dir of the oracle step}
note "die CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
# arm, then compare: name, must (pass|fail|report), binary, env assignments. Every arm must run (the red one
# too: its decoder is wrong, not broken).
gate() {
    local name=$1 must=$2; shift 2
    arm "$name" "$@" || fail "$name run"
    "$BIN/asr_g1c" compare --ref "$ORACLE" --got "$OUT/$name" > "$OUT/$name.compare.txt" 2>&1
    local rc=$?
    note "$name compare rc=$rc: $(grep -E '^transcripts|^VERDICT' "$OUT/$name.compare.txt" | tr '\n' ';')"
    case $must in
        pass) [ $rc = 0 ] || fail "$name did not pass" ;;
        fail) [ $rc = 1 ] || fail "$name (red) did not fail" ;;
    esac
}
gate k80-bf16 pass "$BIN/asr_g1c"
gate k80-f32 pass "$BIN/asr_g1c" PN_LLAMA_GPU_WEIGHTS=f32 PN_ASR_CUDA_GEMM=nx
gate bf16-nx report "$BIN/asr_g1c" PN_ASR_CUDA_GEMM=nx
gate k80-f16 report "$BIN/asr_g1c" PN_LLAMA_GPU_WEIGHTS=f16
gate red fail "$BIN/asr_g1c.red1"
echo DONE > "$OUT/DONE"
