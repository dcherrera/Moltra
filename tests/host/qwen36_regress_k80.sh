#!/bin/sh
# Qwen4 6.4 regression: the live Qwen3.6 K80 profile, built from MAIN and from this branch (#273/#274 stack),
# served on the same die pair, one greedy request each: the output hash must match and decode tok/s must
# be within noise. Same flags as scripts/k80_serve.sh (the fleet's measured settings).
# One scheduler job: --k80 2 --whole-board. Inputs: ROOT/PantheonMain (origin/main, git archive), ROOT/Pantheon
# (this branch, git archive), ROOT/foundry, env MODEL (the Qwen3.6 GGUF; the live profile's file).
# Optional: DIES (default 0,1), CTX_CAP (default 32768), N_GEN (default 256), RUNS (default 3 per arm; the
# hash must agree across ALL runs of both arms), PORT (default 8731).
# Decode tok/s = N_GEN / (time of a N_GEN+16-token request - time of a 16-token one): prefill cancels out.
# Results: ROOT/out_regress/{main,branch}.{build.log,serve.log,runN.json}, summary.txt (ends "RESULT PASS|FAIL"),
# REGRESS_DONE | REGRESS_FAILED. PASS = hashes identical everywhere; tok/s is reported with the ratio (the
# reader judges "within noise": the 2-3 run spread is printed).
# Usage (scheduler job, cwd ROOT): sh qwen36_regress_k80.sh [ROOT]
set -eu
ROOT=${1:-$(pwd)}
OUT=$ROOT/out_regress
DIES=${DIES:-0,1}
CTX_CAP=${CTX_CAP:-32768}
N_GEN=${N_GEN:-256}
RUNS=${RUNS:-3}
PORT=${PORT:-8731}
PROMPT='Write a numbered list of the first twelve prime numbers, then explain in two sentences why 1 is not prime.'
mkdir -p "$OUT"
rm -f "$OUT"/REGRESS_DONE "$OUT"/REGRESS_FAILED "$OUT"/summary.txt
SERVE_PID=
stop_serve() { [ -n "$SERVE_PID" ] && kill "$SERVE_PID" 2>/dev/null && wait "$SERVE_PID" 2>/dev/null; SERVE_PID=; }
trap 'rc=$?; stop_serve; [ -f "$OUT/REGRESS_DONE" ] || { touch "$OUT/REGRESS_FAILED"; echo "qwen36_regress FAILED (exit $rc)"; }' EXIT

# ask <max_tokens> <outfile>: one greedy chat request; prints curl's total seconds
ask() {
    body=$(printf '{"model":"qwen36","messages":[{"role":"user","content":"%s"}],"temperature":0,"max_tokens":%s,"stream":false}' "$PROMPT" "$1")
    curl -s -m 900 -o "$2" -w '%{time_total}' -H 'Content-Type: application/json' -d "$body" "http://127.0.0.1:$PORT/v1/chat/completions"
}
# choices_hash <json>: sha256 of everything from "choices" up to "usage" (ids and timestamps excluded)
choices_hash() { sed -e 's/.*"choices"://' -e 's/,"usage".*//' "$1" | sha256sum | cut -c1-16; }

run_arm() {   # arm dir
    arm=$1; dir=$2
    make -C "$dir" USE_CUDA=1 FOUNDRY="$ROOT/foundry" -j2 pantheon > "$OUT/$arm.build.log" 2>&1
    env PN_THREADS=2 PN_DIE_RESERVE_BYTES=512M PANTHEON_TOOL_GRAMMAR=1 QWEN35_KV_Q4=1 QWEN35_BATCH_SLOTS=1 \
        QWEN35_VOCAB_SPLIT=1 QWEN35_VOCAB_SPLIT_FULL_LOGITS=1 QWEN35_PREFILL_PIPELINE=1 QWEN35_MOE_DEDUP=1 \
        QWEN35_SSM_WARP=1 PN_SPARSE_SAMPLER=1 PN_GRAMMAR_ARM_WINDOW=1 FC_MOE_DEDUP_SHX=1 \
        FC_MOE_DEDUP_COMPACT=1 FC_ATTN_KTILE_REG=1 FC_ATTN_VSTAGE=1 \
        "$dir/pantheon-cuda" serve --model "$MODEL" --name qwen36 --dies "$DIES" --ctx-cap "$CTX_CAP" \
        --max-sessions 2 --reasoning-budget 8000 --host 127.0.0.1 --port "$PORT" > "$OUT/$arm.serve.log" 2>&1 &
    SERVE_PID=$!
    up=0
    for i in $(seq 1 180); do   # up to 30 min for the load
        kill -0 "$SERVE_PID" 2>/dev/null || break
        curl -s -m 5 -o /dev/null "http://127.0.0.1:$PORT/v1/models" && { up=1; break; }
        sleep 10
    done
    [ "$up" = 1 ] || { echo "$arm: serve did not come up" >&2; return 1; }
    ask 8 "$OUT/$arm.warm.json" > /dev/null
    for r in $(seq 1 "$RUNS"); do
        ts=$(ask 16 "$OUT/$arm.short$r.json")
        tl=$(ask $((N_GEN + 16)) "$OUT/$arm.run$r.json")
        h=$(choices_hash "$OUT/$arm.run$r.json")
        echo "$arm run$r hash $h decode $(echo "$tl $ts" | awk -v n="$N_GEN" '{printf "%.2f", n / ($1 - $2)}') tok/s" | tee -a "$OUT/summary.txt"
    done
    stop_serve
}

run_arm main "$ROOT/PantheonMain"
run_arm branch "$ROOT/Pantheon"
nh=$(grep ' hash ' "$OUT/summary.txt" | awk '{print $4}' | sort -u | wc -l)
for arm in main branch; do
    grep "^$arm " "$OUT/summary.txt" | awk -v a="$arm" '{s+=$6; n++} END {printf "%s mean %.2f tok/s over %d runs\n", a, s/n, n}' | tee -a "$OUT/summary.txt"
done
if [ "$nh" = 1 ] && grep -q ' hash ' "$OUT/summary.txt"; then
    echo "RESULT PASS (one greedy hash across both builds)" | tee -a "$OUT/summary.txt"
    rc=0
else
    echo "RESULT FAIL ($nh distinct hashes)" | tee -a "$OUT/summary.txt"
    rc=1
fi
touch "$OUT/REGRESS_DONE"
exit $rc
