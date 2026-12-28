#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# serve_chunked_body_smoke.sh — chunked request bodies end to end through `moltra serve`
# with curl (Transfer-Encoding: chunked, as Open-WebUI and other proxies send them).
# No model is loaded (serve --local). The bodies go to POST /admin/models/load with the
# padding first and "path" last: "model file not found" means the JSON was parsed to
# its end, so the whole body arrived.
#   1. a 100 MiB body with Content-Length, then chunked (over the reported 64 MiB)
#   2. a chunked body over --max-body-mb -> 413 that curl actually receives
#   3. the same body with Content-Length -> 413 (unchanged path)
#   4. a client that stops mid-body -> 408 within MOLTRA_READ_TIMEOUT_MS; the serve
#      still answers
# Prints the serve's peak RSS (sampled every 50 ms) for each 100 MiB body.
#
# Usage: tests/serve_chunked_body_smoke.sh [PORT]    (default 18431; needs ./moltra, curl)
# Scratch files go to build/scratch/chunked_smoke/.
set -u

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${1:-18431}"
BASE="http://127.0.0.1:${PORT}"
BIN="${REPO_DIR}/moltra"
WORK="${REPO_DIR}/build/scratch/chunked_smoke"
LOG="${WORK}/serve.log"
CAP_MB=128
FAILS=0

SERVER_PID=""
SAMPLER_PID=""
cleanup() {
    [ -n "$SAMPLER_PID" ] && [ "$SAMPLER_PID" -gt 0 ] && kill "$SAMPLER_PID" 2>/dev/null
    [ -n "$SERVER_PID" ] && [ "$SERVER_PID" -gt 0 ] && kill "$SERVER_PID" 2>/dev/null
    wait 2>/dev/null
}
trap cleanup EXIT
fail() { echo "FAIL: $*" >&2; FAILS=$((FAILS + 1)); }
pass() { echo "PASS: $*"; }

[ -x "$BIN" ] || { echo "FAIL: ./moltra not built (make moltra)" >&2; exit 1; }
mkdir -p "$WORK"

# A load request padded to about $2 MiB, "path" after the padding.
make_body() {
    printf '{"pad":"' >"$1"
    head -c $(($2 * 1024 * 1024)) /dev/zero | tr '\0' 'a' >>"$1"
    printf '","path":"/no/such/model.gguf"}' >>"$1"
}
make_body "$WORK/body100.json" 100
make_body "$WORK/body130.json" 130

MOLTRA_READ_TIMEOUT_MS=1000 "$BIN" serve --local --host 127.0.0.1 --port "$PORT" \
    --max-body-mb "$CAP_MB" >"$LOG" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 100); do
    grep -q "listening on" "$LOG" && break
    kill -0 "$SERVER_PID" 2>/dev/null || { cat "$LOG"; echo "FAIL: serve exited" >&2; exit 1; }
    sleep 0.1
done
grep -q "listening on" "$LOG" || { echo "FAIL: serve did not come up" >&2; exit 1; }
grep -q "request bodies up to ${CAP_MB} MiB" "$LOG" && pass "startup names the cap (${CAP_MB} MiB)" \
    || fail "startup line does not name the cap"

# The serve's RSS, one line per 50 ms; a phase's peak is the max over its lines.
: >"$WORK/rss"
( while kill -0 "$SERVER_PID" 2>/dev/null; do
      ps -o rss= -p "$SERVER_PID" 2>/dev/null | tr -d ' ' >>"$WORK/rss"
      sleep 0.05
  done ) &
SAMPLER_PID=$!
sleep 0.2
mark() { wc -l <"$WORK/rss" | tr -d ' '; }
peak_since() { tail -n +"$(($1 + 1))" "$WORK/rss" | sort -n | tail -1; }
idle_kb=$(peak_since 0)

post() {   # post FILE EXTRA_HEADER -> prints the HTTP code; the reply lands in $WORK/reply
    curl -sS --max-time 60 -o "$WORK/reply" -w '%{http_code}' -H 'Content-Type: application/json' \
        ${2:+-H "$2"} --data-binary @"$1" "$BASE/admin/models/load" 2>"$WORK/curl_err"
}
parsed() { grep -q "model file not found" "$WORK/reply"; }

# 1. 100 MiB with Content-Length, then chunked: both read to the end and parsed.
m=$(mark)
code=$(post "$WORK/body100.json" '')
sleep 0.3
cl_kb=$(peak_since "$m")
parsed && pass "100 MiB Content-Length body read and parsed (HTTP $code)" \
    || fail "100 MiB Content-Length body: HTTP $code $(head -c 200 "$WORK/reply") $(cat "$WORK/curl_err")"
m=$(mark)
code=$(post "$WORK/body100.json" 'Transfer-Encoding: chunked')
sleep 0.3
ch_kb=$(peak_since "$m")
parsed && pass "100 MiB chunked body read and parsed (HTTP $code)" \
    || fail "100 MiB chunked body: HTTP $code $(head -c 200 "$WORK/reply") $(cat "$WORK/curl_err")"

# 2. over the cap, chunked: curl gets the 413 (not a reset).
code=$(post "$WORK/body130.json" 'Transfer-Encoding: chunked')
[ "$code" = "413" ] && grep -q "${CAP_MB} MiB" "$WORK/reply" && pass "130 MiB chunked over a ${CAP_MB} MiB cap -> 413" \
    || fail "chunked over the cap: HTTP $code $(head -c 200 "$WORK/reply") $(cat "$WORK/curl_err")"

# 3. over the cap, Content-Length: unchanged 413.
code=$(post "$WORK/body130.json" '')
[ "$code" = "413" ] && pass "130 MiB Content-Length over the cap -> 413" \
    || fail "Content-Length over the cap: HTTP $code $(cat "$WORK/curl_err")"

# 4. a client that stops mid-body: 408 inside the 1 s read timeout, then the serve
#    still answers.
t0=$(date +%s)
reply=$( exec 3<>"/dev/tcp/127.0.0.1/${PORT}" &&
         printf 'POST /admin/models/load HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n10\r\nabc' >&3 &&
         head -c 12 <&3 )
t1=$(date +%s)
[ "$reply" = "HTTP/1.1 408" ] && [ $((t1 - t0)) -le 3 ] && pass "client stops mid-body -> 408 in $((t1 - t0)) s" \
    || fail "stalled client: got '$reply' after $((t1 - t0)) s"
code=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' "$BASE/v1/models")
[ "$code" = "200" ] && pass "serve answers after the stalled client" || fail "serve after stall: HTTP $code"

echo "serve RSS: idle ${idle_kb} KiB; peak for the 100 MiB body: Content-Length ${cl_kb} KiB" \
     "(+$(( (cl_kb - idle_kb) / 1024 )) MiB), chunked ${ch_kb} KiB (+$(( (ch_kb - idle_kb) / 1024 )) MiB)"
if [ "$FAILS" -gt 0 ]; then echo "serve_chunked_body_smoke: $FAILS FAILED"; exit 1; fi
echo "serve_chunked_body_smoke: all passed"
