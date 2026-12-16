#!/bin/sh
# Qwen4 multi-turn: does turn N+1 prefill only what it adds? `pantheon serve` with the Qwen4 profile on SIX dies,
# then per (history size, effort) one 3-turn conversation the way Argus sends it: one session_id, every earlier
# assistant reply echoed back with its reasoning_content. Each turn records the serve's own usage fields
# (prompt_tokens, cached_tokens, prefill_tokens, resume) and its timings (prompt_ms = prefill time; TTFT is the
# curl time of the turn minus the decode time the serve reports).
# One scheduler job: --k80 6 --whole-board. Inputs: ROOT/Pantheon (git archive), ROOT/foundry (its PTX is regenerated
# first on the K80), env MODEL (trunk GGUF; the -00002-of-00002 engram shard beside it).
# Optional env: DIES (default 0,1,2,3,4,5), CAP (default 131072), SIZES (turn-1 prompt tokens, default
# "8192 32768"), EFFORTS (default "off low"), N_GEN (reply tokens, default 64), PORT (default 8743).
# Results: ROOT/out_multiturn/{build.log,summary.txt,turn_*.json,serve.log}, MULTITURN_DONE | MULTITURN_FAILED.
# Assay: "@assay metric step=<turn-1 prompt tokens * 100 + effort index * 10 + turn>" lines (prefill_tokens, cached_tokens, prefill_ms,
# ttft_s), `result turn3_prefill_frac` (turn 3 prefill_tokens / prompt_tokens, largest size, first effort), done.
# SELFTEST=1: the tiny model on the CPU (any machine, no CUDA), small sizes: proves the script, not the speeds.
# Usage (scheduler job, cwd ROOT): sh qwen4exp_multiturn_k80.sh [ROOT]
set -eu
ROOT=${1:-$(pwd)}
OUT=$ROOT/out_multiturn
DIES=${DIES:-0,1,2,3,4,5}
CAP=${CAP:-131072}
SIZES=${SIZES:-8192 32768}
EFFORTS=${EFFORTS:-off low}
N_GEN=${N_GEN:-64}
PORT=${PORT:-8743}
BASE=http://127.0.0.1:$PORT/v1
NAME=qwen4
mkdir -p "$OUT"
rm -f "$OUT"/MULTITURN_DONE "$OUT"/MULTITURN_FAILED "$OUT"/summary.txt "$OUT"/assay.txt
SERVE_PID=
trap 'rc=$?; [ -n "$SERVE_PID" ] && { kill "$SERVE_PID" 2>/dev/null || true; wait "$SERVE_PID" 2>/dev/null || true; }; [ -f "$OUT/MULTITURN_DONE" ] || { touch "$OUT/MULTITURN_FAILED"; echo "qwen4exp_multiturn FAILED (exit $rc)"; }' EXIT
say() { echo "$*" | tee -a "$OUT/summary.txt"; }
assay() { echo "@assay $*" | tee -a "$OUT/assay.txt"; }
assay "expect turn3_prefill_frac"

if [ "${SELFTEST:-0}" = 1 ]; then
    make -C "$ROOT/Pantheon" FOUNDRY="$ROOT/foundry" pantheon tests/gen_qwen4exp_tiny > "$OUT/build.log" 2>&1
    (cd "$ROOT/Pantheon" && ./tests/gen_qwen4exp_tiny "$OUT/tiny") >> "$OUT/build.log" 2>&1
    MODEL=$OUT/tiny/qwen4exp-tiny-00001-of-00002.gguf
    PANTHEON=$ROOT/Pantheon/pantheon
    SERVE_EXTRA=--cpu
    CAP=4096; SIZES="300 1200"; N_GEN=8
else
    # Foundry's PTX regenerated (nvcc), as qwen4exp_slots_k80.sh does: the archived header lacks the Q8_0 HC /
    # moe_q80h modules, and without them the HC mixers are widened to F32 (not the shipped path).
    rm -f "$ROOT"/foundry/cuda_kernels/hyper_conn.ptx "$ROOT"/foundry/cuda_kernels/moe_expert_group.ptx \
        "$ROOT"/foundry/cuda_kernels/moe_q80h.ptx
    make -C "$ROOT/foundry/cuda_kernels" > "$OUT/ptx.log" 2>&1
    find "$ROOT/Pantheon/build" -name 'fc_cuda*.o' -exec rm -f {} + 2>/dev/null || true
    make -C "$ROOT/Pantheon" USE_CUDA=1 FOUNDRY="$ROOT/foundry" -j1 pantheon > "$OUT/build.log" 2>&1
    PANTHEON=$ROOT/Pantheon/pantheon-cuda
    SERVE_EXTRA="--dies $DIES"
fi
say "pantheon $("$PANTHEON" --version 2>&1 | head -1) | cap $CAP | sizes $SIZES | efforts $EFFORTS | reply $N_GEN tok"

# json_num FILE KEY: first integer value of "KEY":
json_num() { sed -n "s/.*\"$2\":\([0-9]*\).*/\1/p" "$1" | head -1; }
# json_dec FILE KEY: first decimal value of "KEY":
json_dec() { sed -n "s/.*\"$2\":\([0-9.]*\).*/\1/p" "$1" | head -1; }
# json_str FILE KEY: the first "KEY":"..." value, still JSON-escaped (it goes back into a request as is)
json_str() { sed -n -E "s/.*\"$2\":\"((\\\\.|[^\"\\\\])*)\".*/\1/p" "$1" | head -1; }
json_word() { sed -n "s/.*\"$2\":\"\([a-z_]*\)\".*/\1/p" "$1" | head -1; }
# escape FILE: the file's text as the inside of a JSON string
escape() { sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' -e 's/	/\\t/g' "$1" | awk 'BEGIN{ORS="\\n"} {print}'; }

# filler <bytes> <outfile>: deterministic text
filler() {
    awk -v n="$1" 'BEGIN {
        s = ""; i = 0
        while (length(s) < n) { i++; s = s sprintf("Entry %d: the survey crew logged %d samples near mile marker %d and moved on.\n", i, (i*37)%991, (i*13)%517) }
        printf "%s", substr(s, 1, n)
    }' > "$2"
}

start_serve() {
    : > "$OUT/serve.log"
    env PN_THREADS=${PN_THREADS:-1} PN_DIE_RESERVE_BYTES=512M PANTHEON_TOOL_GRAMMAR=1 \
        "$PANTHEON" serve --model "$MODEL" --name "$NAME" $SERVE_EXTRA --ctx-cap "$CAP" --max-sessions 1 \
        --reasoning-budget 8000 --host 127.0.0.1 --port "$PORT" > "$OUT/serve.log" 2>&1 &
    SERVE_PID=$!
    t0=$(date +%s)
    for i in $(seq 1 720); do
        kill -0 "$SERVE_PID" 2>/dev/null || { SERVE_PID=; return 1; }
        curl -s -m 5 -o /dev/null "$BASE/models" && { say "loaded in $(( $(date +%s) - t0 ))s"; return 0; }
        sleep 10
    done
    return 1
}
start_serve || { say "LOAD FAILED: $(tail -1 "$OUT/serve.log" | cut -c1-200)"; exit 1; }

# post <body> <out>: prints curl's total seconds
post() { curl -s -m 14400 -o "$2" -w '%{time_total}' -H 'Content-Type: application/json' --data-binary @"$1" "$BASE/chat/completions"; }

BPT=4
filler 4000 "$OUT/cal.txt"
printf '{"model":"%s","max_tokens":1,"messages":[{"role":"user","content":"%s"}]}' "$NAME" "$(escape "$OUT/cal.txt")" > "$OUT/cal_req.json"
post "$OUT/cal_req.json" "$OUT/cal.json" > /dev/null || true
pt=$(json_num "$OUT/cal.json" prompt_tokens)
[ -n "$pt" ] && [ "$pt" -gt 100 ] && BPT=$(awk -v t="$pt" 'BEGIN{printf "%.3f", 4000/t}')
say "calibration: $BPT bytes/token"

QUESTIONS="Summarise the log above in two sentences.|Which mile marker appears most often?|List three entries with more than 900 samples."
FRAC=
for size in $SIZES; do
    filler "$(awk -v t="$size" -v b="$BPT" 'BEGIN{printf "%d", t*b}')" "$OUT/hist_$size.txt"
    ei=0
    for eff in $EFFORTS; do
        ei=$((ei + 1))
        sid="mt-$size-$eff-$$"
        msgs=
        for turn in 1 2 3; do
            q=$(echo "$QUESTIONS" | cut -d'|' -f"$turn")
            if [ "$turn" = 1 ]; then
                printf '%s\n%s' "$(cat "$OUT/hist_$size.txt")" "$q" > "$OUT/user.txt"
            else
                printf '%s' "$q" > "$OUT/user.txt"
            fi
            msgs="$msgs${msgs:+,}{\"role\":\"user\",\"content\":\"$(escape "$OUT/user.txt")\"}"
            req=$OUT/req_${size}_${eff}_$turn.json
            printf '{"model":"%s","temperature":0,"max_tokens":%s,"stream":false,"session_id":"%s","reasoning_effort":"%s","messages":[%s]}' \
                "$NAME" "$N_GEN" "$sid" "$eff" "$msgs" > "$req"
            res=$OUT/turn_${size}_${eff}_$turn.json
            tt=$(post "$req" "$res" || echo 0)
            p=$(json_num "$res" prompt_tokens); c=$(json_num "$res" cached_tokens); f=$(json_num "$res" prefill_tokens)
            pms=$(json_dec "$res" prompt_ms); dms=$(json_dec "$res" predicted_ms); rk=$(json_word "$res" resume)
            ttft=$(awk -v t="$tt" -v d="${dms:-0}" 'BEGIN{printf "%.2f", t - d/1000}')
            [ -n "$p" ] || { say "size $size effort $eff turn $turn: ERROR $(head -c 300 "$res")"; break; }
            say "size $size effort $eff turn $turn: prompt $p tok, cached $c, prefilled $f, resume $rk, prefill ${pms}ms, TTFT ${ttft}s, total ${tt}s"
            assay "metric step=$((size * 100 + ei * 10 + turn)) prompt_tokens=$p cached_tokens=$c prefill_tokens=$f prefill_ms=$pms ttft_s=$ttft"
            [ "$turn" = 3 ] && [ "$eff" = "$(echo "$EFFORTS" | cut -d' ' -f1)" ] && FRAC=$(awk -v f="$f" -v p="$p" 'BEGIN{printf "%.4f", f/p}')
            content=$(json_str "$res" content); reasoning=$(json_str "$res" reasoning_content)
            msgs="$msgs,{\"role\":\"assistant\",\"reasoning_content\":\"$reasoning\",\"content\":\"$content\"}"
        done
        # the conversation is over: free its seat (--max-sessions 1), as Argus does on close
        printf '{"name":"%s","session_id":"%s"}' "$NAME" "$sid" > "$OUT/release.json"
        curl -s -m 60 -o /dev/null -H 'Content-Type: application/json' --data-binary @"$OUT/release.json" \
            "http://127.0.0.1:$PORT/session/release" || true
    done
done
[ -n "$FRAC" ] && assay "result turn3_prefill_frac=$FRAC"
grep -E "\[prefix_cache\]|registry: prefix cache" "$OUT/serve.log" | head -40 >> "$OUT/summary.txt" || true
assay "done"
say "RESULT DONE"
touch "$OUT/MULTITURN_DONE"
