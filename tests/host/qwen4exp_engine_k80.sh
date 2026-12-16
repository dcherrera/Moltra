#!/bin/sh
# Qwen4 plan 6.4, the engine on the K80: builds this branch with CUDA, loads trunk + engram on SIX dies
# (3 whole boards: stage 0 = dies 0,1, stage 1 = dies 2,3, engram = dies 4,5 of the job's lease) through
# the engine path (pn_load_on, one state), runs the same prompt twice with pn_state_reset between, greedy.
# PASS = every step ran and both runs gave the same ids. Also records per-die memory and decode tok/s.
# One scheduler job: --k80 6 --whole-board. Inputs: ROOT/Pantheon (this branch, git archive), ROOT/foundry,
# env MODEL ENGRAM (trunk and engram shard GGUFs); optional PROMPT (token-id file; default a fixed 10 ids),
# N_GEN (default 64), CAP (default 512), DIES (default 0,1,2,3,4,5: the lease's own numbering).
# Results: ROOT/out_engine/{build.log,binary.sha256,run.txt,ENGINE_DONE|ENGINE_FAILED}; run.txt ends "RESULT PASS|FAIL".
# SELFTEST=1: the tiny model on the CPU reference (any machine, no CUDA), to check this script and the program.
# Usage (scheduler job, cwd ROOT): sh qwen4exp_engine_k80.sh [ROOT]
set -eu
ROOT=${1:-$(pwd)}
OUT=$ROOT/out_engine
N_GEN=${N_GEN:-64}
CAP=${CAP:-512}
DIES=${DIES:-0,1,2,3,4,5}
mkdir -p "$OUT"
rm -f "$OUT"/ENGINE_DONE "$OUT"/ENGINE_FAILED
trap 'rc=$?; [ -f "$OUT/ENGINE_DONE" ] || { touch "$OUT/ENGINE_FAILED"; echo "engine_k80 FAILED (exit $rc)"; }' EXIT
if [ "${SELFTEST:-0}" = 1 ]; then
    make -C "$ROOT/Pantheon" FOUNDRY="$ROOT/foundry" tests/gen_qwen4exp_tiny tests/qwen4exp_engine_k80 > "$OUT/build.log" 2>&1
    (cd "$ROOT/Pantheon" && ./tests/gen_qwen4exp_tiny "$OUT/tiny") >> "$OUT/build.log" 2>&1
    MODEL=$OUT/tiny/qwen4exp-tiny-00001-of-00002.gguf
    ENGRAM=$OUT/tiny/qwen4exp-tiny-00002-of-00002.gguf
    PROMPT=$OUT/prompt_ids
    echo "1 2 3 4 5 6 7 8" > "$PROMPT"
    N_GEN=12 CAP=64
else
    make -C "$ROOT/Pantheon" USE_CUDA=1 FOUNDRY="$ROOT/foundry" -j2 tests/qwen4exp_engine_k80 > "$OUT/build.log" 2>&1
    PROMPT=${PROMPT:-$OUT/prompt_ids}
    [ -f "$PROMPT" ] || echo "1 100 2000 30000 4 5 600 7000 80 9" > "$PROMPT"
fi
sha256sum "$ROOT/Pantheon/tests/qwen4exp_engine_k80" > "$OUT/binary.sha256" 2>/dev/null || shasum -a 256 "$ROOT/Pantheon/tests/qwen4exp_engine_k80" > "$OUT/binary.sha256"
rc=0
"$ROOT/Pantheon/tests/qwen4exp_engine_k80" "$MODEL" "$ENGRAM" "$PROMPT" "$N_GEN" "$CAP" "$DIES" > "$OUT/run.txt" 2>&1 || rc=$?
echo "exit $rc" >> "$OUT/run.txt"
touch "$OUT/ENGINE_DONE"
exit $rc
