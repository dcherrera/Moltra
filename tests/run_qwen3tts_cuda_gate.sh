#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_qwen3tts_cuda_gate.sh — Qwen3-TTS's talker and code predictor on ONE die (CUDA_VISIBLE_DEVICES from the
# caller) against a CPU oracle dump (tests/qwen3tts_cuda_check --dump, made on a CPU box).
#
#   1. builds tests/qwen3tts_cuda_check (USE_CUDA=1) and its red builds: -DPN_Q3T_CP_CUDA_RED=1 (code predictor
#      attention scale), 2 (no projection bias), -DPN_LLAMA_CUDA_RED=6 (talker prefill attention scale: the prompt),
#      1 (talker decode attention scale: each step, a one-row prefill taking the decode graph), 5 (hidden_out before
#      the output norm). Red 2 (every prompt row one RoPE position off) keeps relative positions and cannot fail;
#   2. f32 weights (PN_LLAMA_GPU_WEIGHTS=f32) and f16 weights (f16; a tensor with a value f16 does not hold stays
#      f32) must PASS: greedy codes identical to the dump (or up to a near tie), teacher-forced agreement >= 99.9 %;
#   3. native weights (the talker's BF16 kernels): reported, no bar;
#   4. every red build must FAIL on the first RED_LINES lines (default 3), f32; so must the clean build with a
#      200 dB codec bound (Q3T_MIN_SNR_DB). With the codec on the die the tool also checks the codec waveform
#      (SNR >= 35 dB) and the speaker encoder's x-vector (cosine >= 0.9999) against the dump.
#
#   bash tests/run_qwen3tts_cuda_gate.sh <out dir> <model.gguf> <lines.txt> <cpu dump dir> [max_frames]
# Writes <out>/DONE or <out>/FAILED, <out>/summary.txt, <out>/metrics.txt (@assay lines).
set -uo pipefail
OUT=$(mkdir -p "${1:?out dir}" && cd "$1" && pwd) && [ -w "$OUT" ] || { echo "cannot write $1" >&2; exit 2; }
MODEL=${2:?model.gguf}
LINES=${3:?lines.txt}
DUMP=${4:?cpu dump dir}
MAXF=${5:-400}
RED_LINES=${RED_LINES:-3}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
rm -f "$OUT/DONE" "$OUT/FAILED" "$OUT/summary.txt" "$OUT/metrics.txt"
fail() { echo "FAILED: $1" > "$OUT/FAILED"; echo "FAILED: $1" >> "$OUT/summary.txt"; echo "@assay done"; exit 1; }
note() { echo "$*" | tee -a "$OUT/summary.txt"; }
cd "$ROOT" || fail cd
note "moltra $(git rev-parse --short HEAD 2>/dev/null), die CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

mkdir -p "$OUT/bin"
mk() {   # extra CFLAGS, installed name
    rm -f tests/qwen3tts_cuda_check
    make USE_CUDA=1 PN_PTX_REGEN=0 CC="cc $1" tests/qwen3tts_cuda_check > "$OUT/make_$2.txt" 2>&1 &&
        cp tests/qwen3tts_cuda_check "$OUT/bin/$2"
}
mk "" check || { tail -30 "$OUT/make_check.txt" >> "$OUT/summary.txt"; fail "build"; }
grep -E '(qwen3tts_cuda|llama_cuda_|llama_forward_cuda|qwen3tts_cuda_check)[a-z_]*\.c:[0-9]+:[0-9]+: warning' \
    "$OUT/make_check.txt" | sort -u >> "$OUT/summary.txt"
REDS="cp1:-DPN_Q3T_CP_CUDA_RED=1 cp2:-DPN_Q3T_CP_CUDA_RED=2 talker6:-DPN_LLAMA_CUDA_RED=6 talker1:-DPN_LLAMA_CUDA_RED=1 hidden5:-DPN_LLAMA_CUDA_RED=5"
for r in $REDS; do
    mk "${r#*:}" "red_${r%%:*}" || fail "red build ${r%%:*}"
done
rm -f tests/qwen3tts_cuda_check

run() {   # name, weights, binary, lines
    PN_LLAMA_GPU_WEIGHTS=$2 "$OUT/bin/$3" "$MODEL" "$4" --ref "$DUMP" "$MAXF" > "$OUT/$1.txt" 2> "$OUT/$1.err"
}
for w in f32 f16 native; do
    run "$w" "$w" check "$LINES"
    rc=$?
    note "$w rc=$rc: $(grep -E '^loaded|^CODEC|^TOTAL' "$OUT/$w.txt" | tr '\n' ';')"
    grep -E 'launches per|upload|f16|refus' "$OUT/$w.err" | sort -u | head -8 >> "$OUT/summary.txt"
    grep -E 'DIFFERS|near tie|failed' "$OUT/$w.txt" | head -10 >> "$OUT/summary.txt"
    tot=$(grep '^TOTAL' "$OUT/$w.txt")
    rtf=$(echo "$tot" | sed -n 's/.*RTF \([0-9.]*\).*/\1/p')
    fa=$(echo "$tot" | sed -n 's/.*forced \([0-9.]*\)%.*/\1/p')
    { echo "@assay metric step=0 ${w}_rtf=${rtf:-0}"; echo "@assay metric step=0 ${w}_forced_pct=${fa:-0}"; } |
        tee -a "$OUT/metrics.txt"
    if [ "$w" != native ] && [ "$rc" != 0 ]; then fail "$w did not pass (rc=$rc)"; fi
done

head -n "$RED_LINES" "$LINES" > "$OUT/lines_red.txt"
for r in $REDS; do
    n=${r%%:*}
    run "red_$n" f32 "red_$n" "$OUT/lines_red.txt"
    rrc=$?
    note "red $n rc=$rrc: $(grep '^TOTAL' "$OUT/red_$n.txt")"
    [ "$rrc" = 1 ] || fail "red $n did not fail (rc=$rrc)"
done
# the codec bound: no two builds meet 200 dB (the codec and speaker encoder run on the die in this build)
Q3T_MIN_SNR_DB=200 run red_snr f32 check "$OUT/lines_red.txt"
rrc=$?
note "red codec bound 200 dB rc=$rrc: $(grep '^CODEC' "$OUT/red_snr.txt")"
[ "$rrc" = 1 ] || fail "codec red did not fail (rc=$rrc)"
echo "@assay done"
echo DONE > "$OUT/DONE"
