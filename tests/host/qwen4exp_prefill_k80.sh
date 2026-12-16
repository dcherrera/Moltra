#!/bin/sh
# Qwen4 batched prefill on the K80. One scheduler job on six dies of three whole boards (--k80 6
# --whole-board; the lease seen as dies 0..5 unless DIES says otherwise). Builds this branch with CUDA.
#   MODE=real (default): the real model, 2 TP2 stages (dies 0,1 / 2,3) + 2 engram dies (4,5). Prefill
#     tok/s at each length of LENS (default 8192,32768,131072), chunked prefill ids and log-probs vs the
#     one-token path up to ONE_MAX tokens (default 8192), a call split at 2051 (the first position past
#     the dense shortcut), and a chunk sweep (SWEEP, default 64,128) at the first length. A sweep size
#     above CHUNK grows every pass buffer, which a 128k cap may not have room for.
#     env MODEL ENGRAM (trunk and engram GGUFs); PROMPT (token-id file, repeated to each length; default
#     $G1DIR/p8.prompt_ids when G1DIR is set); CHUNK (default 256), N_GEN (default 32).
#   MODE=gate: tests/test_qwen4exp_prefill_cuda on the tiny model (no model files): chunked vs one-token
#     steps and the CPU reference, layouts over the six dies.
#   MODE=red: tests/host/qwen4exp_prefill_cuda_red.sh (green + 10 mutations; one build each).
# Inputs: ROOT/Pantheon (this branch, git archive), ROOT/foundry.
# Results: ROOT/out_prefill/{build.log,<mode>.txt,PREFILL_DONE|PREFILL_FAILED}; real.txt and gate.txt end
# "RESULT PASS|FAIL", red.txt ends "qwen4exp_prefill_cuda_red: PASS|FAIL". MODE=real also prints the runner's
# "@assay" lines on stdout (Argus Assay: tag the job with --exp/--arm) and "@assay done status=ok|fail".
# Usage (scheduler job, cwd ROOT): [MODE=real|gate|red] sh qwen4exp_prefill_k80.sh [ROOT]
set -eu
ROOT=${1:-$(pwd)}
MODE=${MODE:-real}
OUT=$ROOT/out_prefill
DIES=${DIES:-0,1,2,3,4,5}
mkdir -p "$OUT"
rm -f "$OUT"/PREFILL_DONE "$OUT"/PREFILL_FAILED
trap 'rc=$?; [ -f "$OUT/PREFILL_DONE" ] || { touch "$OUT/PREFILL_FAILED"; echo "prefill_k80 $MODE FAILED (exit $rc)"; }' EXIT
P=$ROOT/Pantheon
rc=0
case "$MODE" in
gate)
    make -C "$P" USE_CUDA=1 FOUNDRY="$ROOT/foundry" -j2 tests/test_qwen4exp_prefill_cuda > "$OUT/build.log" 2>&1
    (cd "$P" && QWEN4EXP_G3_DEVICES="$DIES" ./tests/test_qwen4exp_prefill_cuda) > "$OUT/gate.txt" 2>&1 || rc=$?
    echo "exit $rc" >> "$OUT/gate.txt"
    ;;
red)
    QWEN4EXP_G3_DEVICES="$DIES" JOBS=2 bash "$P/tests/host/qwen4exp_prefill_cuda_red.sh" "$ROOT/foundry" \
        > "$OUT/red.txt" 2>&1 || rc=$?
    echo "exit $rc" >> "$OUT/red.txt"
    ;;
real)
    make -C "$P" USE_CUDA=1 FOUNDRY="$ROOT/foundry" -j2 tests/qwen4exp_prefill_k80 > "$OUT/build.log" 2>&1
    sha256sum "$P/tests/qwen4exp_prefill_k80" > "$OUT/binary.sha256"
    if [ -z "${PROMPT:-}" ]; then
        if [ -n "${G1DIR:-}" ] && [ -f "$G1DIR/p8.prompt_ids" ]; then
            PROMPT=$G1DIR/p8.prompt_ids
        else   # fallback: fixed pseudo-random ids below the specials
            PROMPT=$OUT/prompt_ids
            awk 'BEGIN { s = 12345; for (i = 0; i < 4096; i++) { s = (s * 1103515245 + 12345) % 2147483648; printf "%d ", s % 200000 } }' > "$PROMPT"
        fi
    fi
    echo "prompt: $PROMPT" > "$OUT/real.txt"
    "$P/tests/qwen4exp_prefill_k80" "$MODEL" "$ENGRAM" "$PROMPT" "${LENS:-8192,32768,131072}" "${CHUNK:-256}" \
        "${N_GEN:-32}" "${ONE_MAX:-8192}" "${SWEEP:-64,128}" "$DIES" >> "$OUT/real.txt" 2>&1 || rc=$?
    echo "exit $rc" >> "$OUT/real.txt"
    grep '^@assay ' "$OUT/real.txt" || true
    if [ $rc -eq 0 ]; then echo "@assay done status=ok"; else echo "@assay done status=fail reason=exit_$rc"; fi
    ;;
*)
    echo "unknown MODE $MODE" >&2
    exit 2
    ;;
esac
touch "$OUT/PREFILL_DONE"
exit $rc
