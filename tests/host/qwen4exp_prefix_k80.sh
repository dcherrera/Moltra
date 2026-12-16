#!/bin/sh
# Qwen4 prefix reuse + session images on the K80 forward. One scheduler job on six dies of three whole boards
# (--k80 6 --whole-board; the lease seen as dies 0..5 unless DIES says otherwise). Builds this branch with CUDA and
# runs tests/qwen4exp_prefix_k80: per prefix length A, a checkpoint arm (A, checkpoint, divergent B, restore, C, D)
# and a FULL-image arm (A, image -> blob, another sequence B, blob -> restore, C, D) vs the reference A, C, D; every
# logits row bit-identical (same pass boundaries).
#   MODE=gate (default): the tiny model (written by tests/gen_qwen4exp_tiny, no model files), A = 23,57,130.
#   MODE=real: the real model, A = LENS (default 8191,32765: past the dense shortcut, a partial indexer block at
#     the cut). env MODEL ENGRAM (trunk and engram GGUFs); PROMPT (token-id file; default fixed pseudo-random ids).
#   MODE=red: tests/host/qwen4exp_prefix_red.sh (the CPU red proof; no dies needed, runs anywhere).
#   MODE=cudared: tests/host/qwen4exp_prefix_cuda_red.sh (the K80 red proof on the tiny model: greens + mutations).
# Optional env: B (default 500 real / 11 gate; 300 gate with a Q4 / Q8W KV, past the 256-slot window ring), C (300 / 9),
#   D (16 / 6), KV (K / V cache format: fp32 default, f16, q8, q4, q8w).
# Inputs: ROOT/Pantheon (this branch, git archive), ROOT/foundry (its PTX is regenerated first, except MODE=red).
# Results: ROOT/out_prefix/{build.log,<mode>.txt,PREFIX_DONE|PREFIX_FAILED}; gate.txt and real.txt end "RESULT
# PASS|FAIL" then "exit N". The runner's "@assay" lines go to stdout, then "@assay done status=ok|fail"; red and
# cudared print "@assay metric step=0 red_pass=0|1" and the same done line.
# Usage (scheduler job, cwd ROOT): [MODE=gate|real|red|cudared] sh qwen4exp_prefix_k80.sh [ROOT]
set -eu
ROOT=${1:-$(pwd)}
MODE=${MODE:-gate}
OUT=$ROOT/out_prefix
DIES=${DIES:-0,1,2,3,4,5}
KV=${KV:-fp32}
P=$ROOT/Pantheon
mkdir -p "$OUT"
rm -f "$OUT"/PREFIX_DONE "$OUT"/PREFIX_FAILED
trap 'rc=$?; [ -f "$OUT/PREFIX_DONE" ] || { touch "$OUT/PREFIX_FAILED"; echo "prefix_k80 $MODE FAILED (exit $rc)"; }' EXIT
rc=0
run() {   # run <model> <engram|-> <prompt|-> <lens> <b> <c> <d>
    make -C "$P" USE_CUDA=1 FOUNDRY="$ROOT/foundry" -j2 tests/qwen4exp_prefix_k80 >> "$OUT/build.log" 2>&1
    sha256sum "$P/tests/qwen4exp_prefix_k80" > "$OUT/binary.sha256"
    "$P/tests/qwen4exp_prefix_k80" "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$DIES" "$KV" > "$OUT/$MODE.txt" 2>&1 || rc=$?
    echo "exit $rc" >> "$OUT/$MODE.txt"
    grep '^@assay ' "$OUT/$MODE.txt" || true
    if [ $rc -eq 0 ] && grep -q '^RESULT PASS' "$OUT/$MODE.txt"; then echo "@assay done status=ok"
    else echo "@assay done status=fail reason=exit_${rc}"; fi
}
red_assay() {   # a red proof's verdict for Assay
    if [ $rc -eq 0 ]; then echo "@assay metric step=0 red_pass=1"; echo "@assay done status=ok"
    else echo "@assay metric step=0 red_pass=0"; echo "@assay done status=fail reason=exit_${rc}"; fi
}
: > "$OUT/build.log"
# Foundry's PTX regenerated (nvcc), as qwen4exp_slots_k80.sh does: the archived header lacks the Q8_0 HC /
# moe_q80h modules, and without them the HC mixers are widened to F32 (474 MiB more per trunk die).
if [ "$MODE" != red ]; then
    rm -f "$ROOT"/foundry/cuda_kernels/hyper_conn.ptx "$ROOT"/foundry/cuda_kernels/moe_expert_group.ptx \
        "$ROOT"/foundry/cuda_kernels/moe_q80h.ptx
    make -C "$ROOT/foundry/cuda_kernels" > "$OUT/ptx.log" 2>&1
    find "$P/build" -name 'fc_cuda*.o' -exec rm -f {} + 2>/dev/null || true
fi
case "$MODE" in
gate)
    gate_b=11
    case "$KV" in q4|q8w) gate_b=300 ;; esac
    make -C "$P" FOUNDRY="$ROOT/foundry" -j2 tests/gen_qwen4exp_tiny >> "$OUT/build.log" 2>&1
    (cd "$P" && ./tests/gen_qwen4exp_tiny "$OUT/tiny") >> "$OUT/build.log" 2>&1
    run "$OUT/tiny/qwen4exp-tiny-00001-of-00002.gguf" "$OUT/tiny/qwen4exp-tiny-00002-of-00002.gguf" - \
        "${LENS:-23,57,130}" "${B:-$gate_b}" "${C:-9}" "${D:-6}"
    ;;
real)
    run "$MODEL" "$ENGRAM" "${PROMPT:--}" "${LENS:-8191,32765}" "${B:-500}" "${C:-300}" "${D:-16}"
    ;;
red)
    bash "$P/tests/host/qwen4exp_prefix_red.sh" "$ROOT/foundry" > "$OUT/red.txt" 2>&1 || rc=$?
    echo "exit $rc" >> "$OUT/red.txt"
    red_assay
    ;;
cudared)
    DIES="$DIES" JOBS=2 bash "$P/tests/host/qwen4exp_prefix_cuda_red.sh" "$ROOT/foundry" > "$OUT/cudared.txt" 2>&1 || rc=$?
    echo "exit $rc" >> "$OUT/cudared.txt"
    red_assay
    ;;
*)
    echo "unknown MODE $MODE" >&2
    exit 2
    ;;
esac
touch "$OUT/PREFIX_DONE"
exit $rc
