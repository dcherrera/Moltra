#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# @file seat_bench_k80.sh
# @brief Multi-seat speed of a batched K80 profile, the way agents use it: a real `pantheon serve`
#        (k80-three-boards settings by default: f16 KV, 131072 x 4 seats) driven by Argus
#        bench_stream (the product's SSE client, temperature 0.6; no tools by default, since a tool
#        call ends a seat early and shortens the window; BENCH_TOOLS=1 sends them). Three phases,
#        every number from the client's token logs:
#          cold   each seat's 12k-token prompt prefilled alone (TTFT, prefill tok/s);
#          decode 1, 2, 3, 4 seats decoding together on their warm sessions (seat_rates common);
#          beside 1, 2, 3 seats decoding while seat 4 (idle: all 4 seats are held, so a 5th session
#                 is refused) prefills a new 8k-token prompt, a different one for each k
#                 (seat_rates during: the decoders' rate inside that prefill, and its TTFT).
#
# Usage (staged checkout on the K80 bank, these dies idle, nothing else timed on their boards):
#   ARGUS_BENCH=<bench_stream> CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 \
#     tests/local/seat_bench_k80.sh <model> <dies> <out dir> [ENV=VALUE ...]
#   e.g. ... <dir>/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf 0,1,2,3,4,5 build/seat/new
#   (a split Qwen4 GGUF: the engine opens the -00002-of-00002 engram shard beside it)
# The ENV=VALUE pairs go to the serve only (an arm: PN_QWEN4_PREFILL_SUB=0, ...).
# Optional: PORT (8415), CTX (131072), SESSIONS (4), KV (f16), SMI_IDS (nvidia-smi ids to sample),
# BENCH_TOOLS (0; 1 sends read_file / write_file / bash), MTP (0; 1 serves with --mtp, as a profile
# with "mtp": true).
set -u
cd "$(dirname "$0")/../.." || exit 1
model=${1:?model}; dies=${2:?dies}; out=${3:?out dir}; shift 3
bench=${ARGUS_BENCH:?ARGUS_BENCH=<path to Argus bench_stream>}
PORT=${PORT:-8415}; CTX=${CTX:-131072}; SESSIONS=${SESSIONS:-4}; KV=${KV:-f16}
mkdir -p "$out" build || exit 2
cc -std=c11 -O2 -o build/seat_rates tests/local/seat_rates.c || exit 2

# Prompts: tracked sources of this checkout (the same bytes every arm), ~3.5 bytes a token.
prompt() {  # prompt <file> <bytes> <src>
    { head -c "$2" "$3" | iconv -c -f UTF-8 -t UTF-8; printf '\n\nRewrite the code above in full, adding a detailed comment '
      printf 'before every function that explains what it does and why.\n'; } > "$1"
}
prompt "$out/seat1.txt" 42000 src/serve/batch_sched.c
prompt "$out/seat2.txt" 42000 src/serve/serve_generation.c
prompt "$out/seat3.txt" 42000 src/models/qwen35moe_forward_cuda.c
prompt "$out/seat4.txt" 42000 src/serve/openai_chat.c
prompt "$out/fresh1.txt" 28000 src/models/qwen4exp_forward_cuda.c
prompt "$out/fresh2.txt" 28000 src/models/qwen4exp_load.c
prompt "$out/fresh3.txt" 28000 src/serve/serve_command.c
cat > "$out/tools.json" <<'EOF'
[{"type":"function","function":{"name":"read_file","description":"Read a file from the workspace.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Path relative to the workspace root."}},"required":["path"]}}},
 {"type":"function","function":{"name":"write_file","description":"Write a whole file.","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}},
 {"type":"function","function":{"name":"bash","description":"Run a shell command and return its output.","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}]
EOF
tools=(); [ "${BENCH_TOOLS:-0}" = 1 ] && tools=(ARGUS_BENCH_TOOLS="$out/tools.json")

mtp=(); [ "${MTP:-0}" = 1 ] && mtp=(--mtp)
env "$@" setsid ./pantheon serve --model "$model" "${mtp[@]}" --name q4 --dies "$dies" --ctx-cap "$CTX" \
    --kv-type "$KV" --max-sessions "$SESSIONS" --reasoning-budget 0 --host 127.0.0.1 \
    --port "$PORT" > "$out/serve.log" 2>&1 < /dev/null &
pid=$!
stop() {
    [ -n "${smi:-}" ] && kill "$smi" 2>/dev/null
    kill -TERM "$pid" 2>/dev/null
    for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -KILL "$pid" 2>/dev/null
}
for _ in $(seq 1 1800); do
    kill -0 "$pid" 2>/dev/null || { echo "serve exited"; tail -5 "$out/serve.log"; exit 3; }
    curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null && break
    sleep 1
done
curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null || { echo "serve not ready"; stop; exit 3; }
if [ -n "${SMI_IDS:-}" ]; then
    nvidia-smi -i "$SMI_IDS" --query-gpu=timestamp,index,utilization.gpu,clocks.sm,power.draw \
        --format=csv,noheader -lms 1000 > "$out/smi.csv" 2>&1 &
    smi=$!
fi

client() {  # client <name> <prompt> <session> <max tokens>; run it in ( ): it execs the client
    exec env ARGUS_BASE="http://127.0.0.1:$PORT/v1" ARGUS_MODEL=q4 ARGUS_MAX_TOKENS="$4" \
        ARGUS_SESSION_ID="$3" "${tools[@]}" \
        ARGUS_BENCH_TOKLOG="$out/$1.tok" "$bench" "$2" --temperature 0.6 > "$out/$1.out" 2>&1
}
prefill_line() {  # the serve's last one-token request: prompt, prefill, TTFT and prefill tok/s
    local l pf ms
    l=$(grep -E '^\[req\].* gen=1 ' "$out/serve.log" | tail -1)
    pf=$(echo "$l" | sed -n 's/.* prefill=\([0-9]*\).*/\1/p'); ms=$(echo "$l" | sed -n 's/.* ttft_ms=\([0-9]*\).*/\1/p')
    echo "$(echo "$l" | grep -o 'prompt=[0-9]* prefill=[0-9]* ttft_ms=[0-9.]*') prefill_tok_s=$(( ${pf:-0} * 1000 / ${ms:-1} ))"
}
first_token() {  # wait until every named token log has a token (or 1800 s)
    for _ in $(seq 1 1800); do
        local all=1
        for n in "$@"; do grep -q '^[0-9]' "$out/$n.tok" 2>/dev/null || all=0; done
        [ "$all" = 1 ] && return 0
        sleep 1
    done
    return 1
}

echo "== cold (each seat alone)" | tee "$out/summary.txt"
for i in 1 2 3 4; do
    (client "cold$i" "$out/seat$i.txt" "seat$i" 1)
    echo "cold$i $(prefill_line)" | tee -a "$out/summary.txt"
done

echo "== decode (k seats together, warm)" | tee -a "$out/summary.txt"
for k in 1 2 3 4; do
    logs=(); pids=()
    for i in $(seq 1 "$k"); do
        (client "dec${k}_$i" "$out/seat$i.txt" "seat$i" 400) & pids+=($!)
        logs+=("$out/dec${k}_$i.tok")
    done
    wait "${pids[@]}"
    echo "k=$k" | tee -a "$out/summary.txt"
    build/seat_rates common "${logs[@]}" | tee -a "$out/summary.txt"
done

echo "== beside (k seats decoding while seat 4 prefills a new prompt)" | tee -a "$out/summary.txt"
for k in 1 2 3; do
    logs=(); names=(); pids=()
    for i in $(seq 1 "$k"); do
        (client "pd${k}_$i" "$out/seat$i.txt" "seat$i" 2000) & pids+=($!)
        logs+=("$out/pd${k}_$i.tok"); names+=("pd${k}_$i")
    done
    first_token "${names[@]}"
    sleep 5
    (client "pf$k" "$out/fresh$k.txt" seat4 1)
    for p in "${pids[@]}"; do kill "$p" 2>/dev/null; done
    wait "${pids[@]}"
    echo "k=$k $(prefill_line)" | tee -a "$out/summary.txt"
    build/seat_rates during "$out/pf$k.tok" "${logs[@]}" | tee -a "$out/summary.txt"
done

grep -E '^\[req\]' "$out/serve.log" > "$out/req_lines.txt"
stop
echo "SEAT_BENCH_DONE"
