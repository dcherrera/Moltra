#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# serve_fill_seats.sh — every seat of a batched model sends a long prompt at the
# same moment: does each seat's prefill progress, and is each seat's greedy
# output what it gets alone? Against a LIVE `pantheon serve` (not started here).
#
#   MODE=together  all SEATS requests at once (default)
#   MODE=alone     the same requests one after another (the exactness reference)
#
# Each seat gets its own deterministic prompt (WORDS words, seeded by the seat
# number), a fresh session id (no prefix cache), temperature 0 and MAX_TOKENS.
# Per seat it records the time the request went out, the first streamed token,
# the end, the server's prompt_n/prompt_ms, and the md5 of every streamed
# content/reasoning string. OUT/summary.txt holds one line per seat plus the
# aggregate prefill rate (all prompt tokens / last first-token time) and
# PROGRESS: how many seats had streamed a first token when the first seat
# finished its reply (all of them = nobody sat behind another's prefill).
#
#   BASE_URL=http://127.0.0.1:8611 MODEL=m.gguf SEATS=3 WORDS=4000 \
#     OUT=build/fill/rr MODE=together tests/serve_fill_seats.sh
#   tests/serve_fill_seats.sh --compare build/fill/alone build/fill/rr
#
# Optional: API_KEY (sent as a bearer token, never written to OUT) and REPLICA
# (X-Pantheon-Replica: pin every seat to that model copy).
#
# Needs bash 5 ($EPOCHREALTIME) and curl.

set -u

if [ "${1:-}" = "--compare" ]; then
    a=${2:?dir A}; b=${3:?dir B}; bad=0; n=0
    for f in "$a"/seat_*.md5; do
        s=$(basename "$f"); n=$((n + 1))
        if [ ! -f "$b/$s" ] || [ "$(cat "$f")" != "$(cat "$b/$s")" ]; then
            echo "DIFF ${s%.md5}: $(cat "$f") vs $(cat "$b/$s" 2>/dev/null)"; bad=$((bad + 1))
        fi
    done
    [ "$n" -gt 0 ] || { echo "no seats in $a"; exit 2; }
    echo "compare: $((n - bad))/$n seats identical"
    [ "$bad" -eq 0 ]; exit
fi

BASE_URL=${BASE_URL:-http://127.0.0.1:8611}
MODEL=${MODEL:?MODEL}
SEATS=${SEATS:-3}
WORDS=${WORDS:-4000}
MAX_TOKENS=${MAX_TOKENS:-48}
MODE=${MODE:-together}
OUT=${OUT:?OUT}
TAG=${TAG:-$(basename "$OUT")}
CURL_HDR=(-H 'Content-Type: application/json')
[ -n "${API_KEY:-}" ] && CURL_HDR+=(-H "Authorization: Bearer $API_KEY")
[ -n "${REPLICA:-}" ] && CURL_HDR+=(-H "X-Pantheon-Replica: $REPLICA")
md5_of() { if command -v md5sum > /dev/null; then md5sum | cut -d' ' -f1; else md5 -q; fi; }
mkdir -p "$OUT"
rm -f "$OUT"/seat_*

# Deterministic filler: numbered lines of words from a small vocabulary.
make_prompt() {
    awk -v n="$WORDS" -v seed="$1" 'BEGIN {
        split("alpha beta gamma delta river stone engine copper lantern orbit harbor " \
              "signal meadow vector cipher garden falcon quartz ember tunnel summit " \
              "canyon ledger beacon", v, " ");
        x = seed * 7919 + 17; line = ""; k = 0; ln = 1;
        printf "Seat %d notes. Read them, then say in one sentence what they list.\n", seed;
        for (i = 0; i < n; i++) {
            x = (x * 1103515245 + 12345) % 2147483648;
            line = line " " v[int(x / 65536) % 24 + 1]; k++;
            if (k == 12) { printf "%d.%s.\n", ln++, line; line = ""; k = 0 }
        }
        if (k) print line
    }'
}

write_body() {   # seat -> $OUT/seat_<n>.body
    local s=$1
    make_prompt "$s" > "$OUT/seat_$s.prompt"
    awk -v model="$MODEL" -v sid="fill-$TAG-$s-$$-$(date +%s)" -v mt="$MAX_TOKENS" '
        BEGIN { RS = "^$" }
        { gsub(/\\/, "\\\\"); gsub(/"/, "\\\""); gsub(/\n/, "\\n");
          printf "{\"model\":\"%s\",\"stream\":true,\"max_tokens\":%d,\"temperature\":0,", model, mt;
          printf "\"session_id\":\"%s\",\"stream_options\":{\"include_usage\":true},", sid;
          printf "\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}]}", $0 }' \
        "$OUT/seat_$s.prompt" > "$OUT/seat_$s.body"
}

run_seat() {     # seat -> $OUT/seat_<n>.sse (each line prefixed with its arrival time)
    local s=$1
    echo "$EPOCHREALTIME" > "$OUT/seat_$s.t_send"
    curl -sN --max-time 14400 "${CURL_HDR[@]}" \
        --data-binary "@$OUT/seat_$s.body" "$BASE_URL/v1/chat/completions" |
        while IFS= read -r line; do
            [ -n "$line" ] && printf '%s %s\n' "$EPOCHREALTIME" "$line"
        done > "$OUT/seat_$s.sse"
    echo "$EPOCHREALTIME" > "$OUT/seat_$s.t_done"
}

for s in $(seq 1 "$SEATS"); do write_body "$s"; done
if [ "$MODE" = "alone" ]; then
    for s in $(seq 1 "$SEATS"); do run_seat "$s"; done
else
    for s in $(seq 1 "$SEATS"); do run_seat "$s" & done
    wait
fi

# Per seat: first streamed token, md5 of the streamed strings, server timings.
t0=""; t_first_max=0; t_done_min=""; prompt_sum=0; errors=0
: > "$OUT/summary.txt"
for s in $(seq 1 "$SEATS"); do
    sse="$OUT/seat_$s.sse"; ts=$(cat "$OUT/seat_$s.t_send"); td=$(cat "$OUT/seat_$s.t_done")
    tf=$(grep -m1 -E '"(reasoning_)?content":"([^"\\]|\\.)+' "$sse" | cut -d' ' -f1)
    grep -o -E '"(reasoning_)?content":"([^"\\]|\\.)*"' "$sse" | md5_of \
        > "$OUT/seat_$s.md5"
    pn=$(grep -o '"prompt_n":[0-9]*' "$sse" | tail -1 | cut -d: -f2)
    pms=$(grep -o '"prompt_ms":[0-9.]*' "$sse" | tail -1 | cut -d: -f2)
    ct=$(grep -o '"completion_tokens":[0-9]*' "$sse" | tail -1 | cut -d: -f2)
    if [ -z "$tf" ] || [ -z "$pn" ] || ! grep -q '\[DONE\]' "$sse"; then
        errors=$((errors + 1)); echo "seat $s ERROR: $(tail -c 300 "$sse")" >> "$OUT/summary.txt"
        continue
    fi
    echo "$tf" > "$OUT/seat_$s.t_first"
    awk -v s="$s" -v ts="$ts" -v tf="$tf" -v td="$td" -v pn="$pn" -v pms="$pms" -v ct="${ct:-0}" \
        -v md5="$(cat "$OUT/seat_$s.md5")" 'BEGIN {
        dec = (td > tf && ct > 1) ? (ct - 1) / (td - tf) : 0;
        printf "seat %d prompt_n=%d prompt_ms=%.0f ttft_s=%.1f done_s=%.1f gen=%d decode_tps=%.2f md5=%s\n",
               s, pn, pms, tf - ts, td - ts, ct, dec, md5 }' >> "$OUT/summary.txt"
    prompt_sum=$((prompt_sum + pn))
    t0=$(awk -v a="${t0:-$ts}" -v b="$ts" 'BEGIN { print (b < a) ? b : a }')
    t_first_max=$(awk -v a="$t_first_max" -v b="$tf" 'BEGIN { print (b > a) ? b : a }')
    t_done_min=$(awk -v a="${t_done_min:-$td}" -v b="$td" 'BEGIN { print (b < a) ? b : a }')
done
if [ "$errors" -eq 0 ]; then
    started=0
    for s in $(seq 1 "$SEATS"); do
        awk -v a="$(cat "$OUT/seat_$s.t_first")" -v b="$t_done_min" 'BEGIN { exit !(a < b) }' &&
            started=$((started + 1))
    done
    awk -v n="$prompt_sum" -v t0="$t0" -v t1="$t_first_max" -v mode="$MODE" -v st="$started" \
        -v seats="$SEATS" 'BEGIN {
        printf "aggregate mode=%s prompt_tokens=%d span_s=%.1f prefill_tps=%.1f\n",
               mode, n, t1 - t0, n / (t1 - t0);
        printf "PROGRESS %d/%d seats had a first token before the first seat finished\n", st, seats }' \
        >> "$OUT/summary.txt"
fi
cat "$OUT/summary.txt"
[ "$errors" -eq 0 ]
