#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# @file serve_pipe_gate_k80.sh
# @brief The serve gate for Qwen4's pipelined decode (batch_sched.c driver_pipe_locked): a real
#        `pantheon serve` of a split Qwen4 GGUF on six dies, driven by Argus bench_stream at
#        temperature 0, once per arm (ARMS, default "off on": PN_QWEN4_SERVE_PIPE=0 / 1; "hint0": the pipe on
#        and PN_QWEN4_ROW_HINT=0, the sampler scanning every row). Phases:
#          solo    seats s1..s4 each alone, a cold ~1.7k-token prompt, 128 tokens;
#          k=4,3,2 those seats together again on the same prompts (each turn rewinds to its prompt);
#          beside  s1, s2 decoding while s3 prefills a new ~6k-token prompt (liveness: that prefill
#                  must get the turn while both still decode, so a driver that never drains fails).
#        Every request's greedy token hash (PN_SERVE_TOKEN_HASH) per phase and seat goes to
#        <out>/<arm>/hashes.txt. GATE PASS needs: every arm's hashes identical to the first arm's
#        (REF_HASHES=<file> compares to that file instead), the "on" arms ran pipelined calls that
#        finished rows and "off" ran none, no pipelined failure or engine refusal in a serve log, and
#        the liveness check. Prints GATE PASS / GATE FAIL.
#
# Usage (staged checkout on the K80 bank, these dies idle):
#   ARGUS_BENCH=<bench_stream> CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,5,6,7,8,9 \
#     tests/local/serve_pipe_gate_k80.sh <model> <dies> <out dir>
# Optional: ARMS ("off on"), PORT (8416), CTX (32768), KV (f16), N_GEN (128), REF_HASHES.
set -u
cd "$(dirname "$0")/../.." || exit 1
model=${1:?model}; dies=${2:?dies}; out=${3:?out dir}
bench=${ARGUS_BENCH:?ARGUS_BENCH=<path to Argus bench_stream>}
ARMS=${ARMS:-off on}; PORT=${PORT:-8416}; CTX=${CTX:-32768}; KV=${KV:-f16}; N_GEN=${N_GEN:-128}
mkdir -p "$out" || exit 2

prompt() {  # prompt <file> <bytes> <src>
    { head -c "$2" "$3" | iconv -c -f UTF-8 -t UTF-8; printf '\n\nExplain what the code above does, '
      printf 'function by function.\n'; } > "$1"
}
prompt "$out/p1.txt" 6000 src/serve/batch_sched.c
prompt "$out/p2.txt" 6000 src/serve/serve_generation.c
prompt "$out/p3.txt" 6000 src/models/qwen4exp_forward_cuda.c
prompt "$out/p4.txt" 6000 src/serve/openai_chat.c
prompt "$out/fresh.txt" 21000 src/models/qwen4exp_load.c

fail=0
note() { echo "$*" | tee -a "$out/gate.txt"; }
: > "$out/gate.txt"

run_arm() {  # run_arm <arm>: one serve, every phase; hashes into $out/<arm>/hashes.txt
    local arm=$1 d="$out/$1" pipe
    local hint=1
    case $arm in off) pipe=0 ;; on) pipe=1 ;; hint0) pipe=1; hint=0 ;; *) note "unknown arm $arm"; return 1 ;; esac
    rm -rf "$d" && mkdir -p "$d"
    env PN_QWEN4_SERVE_PIPE=$pipe PN_QWEN4_ROW_HINT=$hint PN_SERVE_TOKEN_HASH=1 QWEN35_BS_STATS=1 setsid ./pantheon serve \
        --model "$model" --name q4 --dies "$dies" --ctx-cap "$CTX" --kv-type "$KV" --max-sessions 4 \
        --reasoning-budget 0 --host 127.0.0.1 --port "$PORT" > "$d/serve.log" 2>&1 < /dev/null &
    local pid=$!
    for _ in $(seq 1 1800); do
        kill -0 "$pid" 2>/dev/null || { note "$arm: serve exited"; tail -5 "$d/serve.log"; return 1; }
        curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null && break
        sleep 1
    done
    client() {  # client <name> <prompt> <session> <max tokens>
        exec env ARGUS_BASE="http://127.0.0.1:$PORT/v1" ARGUS_MODEL=q4 ARGUS_MAX_TOKENS="$4" \
            ARGUS_SESSION_ID="$3" ARGUS_BENCH_TOKLOG="$d/$1.tok" "$bench" "$2" > "$d/$1.out" 2>&1
    }
    hashes_since() {  # hashes_since <from line> <count>: wait until that many hash lines are in
        for _ in $(seq 1 60); do   # a release logs its hash just after the reply ends
            [ "$(tail -n +"$1" "$d/serve.log" | grep -c '^\[serve\] token hash ')" -ge "$2" ] && return 0
            sleep 1
        done
    }
    phase_hashes() {  # phase_hashes <phase> <from line> <count>: the token hash lines since then, by sid
        hashes_since "$2" "$3"
        tail -n +"$2" "$d/serve.log" | sed -n 's/^\[serve\] token hash slot=[0-9]* sid=\([^ ]*\) n=\([0-9]*\) fnv1a=\([0-9a-f]*\)$/\1 \2 \3/p' |
            sort | awk -v ph="$1" '{ print ph, $0 }' >> "$d/hashes.txt"
    }
    : > "$d/hashes.txt"
    local from
    from=$(($(wc -l < "$d/serve.log") + 1))
    for i in 1 2 3 4; do
        (client "solo_s$i" "$out/p$i.txt" "s$i" "$N_GEN")
        hashes_since "$from" "$i"   # each alone: the next starts after this one's release
    done
    phase_hashes solo "$from" 4
    for k in 4 3 2; do
        from=$(($(wc -l < "$d/serve.log") + 1))
        local pids=()
        for i in $(seq 1 "$k"); do (client "k${k}_s$i" "$out/p$i.txt" "s$i" "$N_GEN") & pids+=($!); done
        wait "${pids[@]}"
        phase_hashes "k$k" "$from" "$k"
    done
    # beside: two decoders (long budget, killed after), then a fresh prompt on s3
    local dp=()
    for i in 1 2; do (client "bd_s$i" "$out/p$i.txt" "s$i" 4000) & dp+=($!); done
    for _ in $(seq 1 600); do
        grep -q '^[0-9]' "$d/bd_s1.tok" 2>/dev/null && grep -q '^[0-9]' "$d/bd_s2.tok" 2>/dev/null && break
        sleep 1
    done
    sleep 5
    (client bp_s3 "$out/fresh.txt" s3 4)
    local alive=0
    for p in "${dp[@]}"; do kill -0 "$p" 2>/dev/null && alive=$((alive + 1)); done
    for p in "${dp[@]}"; do kill "$p" 2>/dev/null; done
    wait "${dp[@]}" 2>/dev/null
    echo "$alive" > "$d/beside_alive"
    kill -TERM "$pid" 2>/dev/null
    for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -KILL "$pid" 2>/dev/null
    local calls done_calls errs hints
    calls=$(grep -c '^\[bs\] pipe start=' "$d/serve.log")
    done_calls=$(grep -Ec '^\[bs\] pipe start=[0-9]+ done=[1-9]' "$d/serve.log")
    errs=$(grep -Ec 'pipelined decode failed|pipelined decode returned|refused: a pipelined group|decode_slots failed' "$d/serve.log")
    hints=$(grep -c '^qwen4exp: sampler survivor hints on' "$d/serve.log")
    note "$arm: $(wc -l < "$d/hashes.txt") hashes, pipe calls $calls (finishing rows $done_calls), errors $errs, beside decoders alive at the prefill's end $alive/2, prefill $(grep -o 'TTFT=[0-9.]*s' "$d/bp_s3.out")"
    [ "$errs" = 0 ] || { note "$arm: FAIL pipelined / step errors in serve.log"; return 1; }
    [ "$alive" = 2 ] || { note "$arm: FAIL the beside prefill did not get the turn while seats decoded"; return 1; }
    grep -q 'FINISH=' "$d/bp_s3.out" || { note "$arm: FAIL the beside prefill did not finish"; return 1; }
    if [ "$hint" = 1 ]; then
        [ "$hints" -gt 0 ] || { note "$arm: FAIL no draw took the sampler survivor hint"; return 1; }
    else
        [ "$hints" = 0 ] || { note "$arm: FAIL survivor hints with PN_QWEN4_ROW_HINT=0"; return 1; }
    fi
    if [ "$pipe" = 1 ]; then
        [ "$done_calls" -gt 0 ] || { note "$arm: FAIL no pipelined call finished a row"; return 1; }
    else
        [ "$calls" = 0 ] || { note "$arm: FAIL pipelined calls with the pipe off"; return 1; }
    fi
    return 0
}

ref=${REF_HASHES:-}
for arm in $ARMS; do
    run_arm "$arm" || fail=1
    h="$out/$arm/hashes.txt"
    n=$(wc -l < "$h" 2>/dev/null || echo 0)
    [ "$n" = 13 ] || { note "$arm: FAIL $n token hashes, want 13 (4 solo + 4 + 3 + 2)"; fail=1; }
    if [ -z "$ref" ]; then
        ref=$h
    elif cmp -s "$ref" "$h"; then
        note "$arm: hashes identical to $(basename "$(dirname "$ref")")"
    else
        note "$arm: FAIL hashes differ from $ref:"; diff "$ref" "$h" | tee -a "$out/gate.txt"; fail=1
    fi
done
# Batched = solo within the reference arm (informational: rewinding to the prompt reproduces it)
awk '{ h[$2] = h[$2] " " $4 } END { for (s in h) print "  " s ":" h[s] }' "$ref" | sort | tee -a "$out/gate.txt"
note "GATE $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail
