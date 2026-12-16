#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# serve_sampling_range_smoke.sh — per-request sampling ranges against a LIVE serve.
#
# WHY THIS EXISTS
#   A request temperature of -1 used to be accepted and decoded greedy, so a
#   bench client that sent it produced a day of "default sampling" numbers that
#   were greedy.  Every sampling field a request carries is now range-checked
#   with the per-model defaults' rules and refused with HTTP 400 naming it.
#
#   This script asserts the refusals on the wire, then prints a hash of the
#   `choices` of a greedy and a seeded sampled request.  Run it against two
#   builds on the same model: the hashes must match (valid requests decode the
#   same bytes).
#
# USAGE
#   tests/serve_sampling_range_smoke.sh [BASE_URL]
#     BASE_URL  default http://127.0.0.1:8080
#   Exit 0 = every refusal held and both valid requests answered 200.
#
# @status Covers temperature, top_p, top_k, min_p, both penalties, seed,
#         max_tokens and a non-number value.
# @issues Needs a live serve + a loaded model; not part of `make test`.
# @todo None

set -uo pipefail

BASE="${1:-http://127.0.0.1:8080}"
HEAD='"messages":[{"role":"user","content":"List five prime numbers and say why each is prime."}],"enable_thinking":false'
FAILED=0

post() { curl -s --max-time 900 -w '\n%{http_code}' "$BASE/v1/chat/completions" \
              -H 'Content-Type: application/json' -d "{$HEAD,$1}"; }

refused() {
    local out code
    out=$(post "$1")
    code=$(printf '%s' "$out" | tail -n1)
    if [ "$code" = 400 ] && printf '%s' "$out" | grep -q "\"param\":\"$2\""; then
        printf '  [PASS] %-28s -> 400 param=%s\n' "$1" "$2"
    else
        printf '  [FAIL] %-28s -> %s %s\n' "$1" "$code" "$(printf '%s' "$out" | head -n1 | cut -c1-160)"
        FAILED=1
    fi
}

choices_hash() {
    local out code
    out=$(post "$1")
    code=$(printf '%s' "$out" | tail -n1)
    if [ "$code" != 200 ]; then
        printf '  [FAIL] %s -> %s\n' "$1" "$code"; FAILED=1; return
    fi
    printf '  [PASS] %-40s choices sha256=%s\n' "$1" \
        "$(printf '%s' "$out" | head -n1 | sed 's/.*"choices":\(.*\),"usage".*/\1/' | shasum -a 256 | cut -c1-16)"
}

echo "=== sampling range smoke @ $BASE ==="
refused '"temperature":-1.0'      temperature
refused '"temperature":5.01'      temperature
refused '"temperature":"0.7"'     temperature
refused '"top_p":0'               top_p
refused '"top_k":-1'              top_k
refused '"min_p":0.05'            min_p
refused '"presence_penalty":3'    presence_penalty
refused '"frequency_penalty":-3'  frequency_penalty
refused '"seed":1.5'              seed
refused '"max_tokens":0'          max_tokens
choices_hash '"temperature":0,"max_tokens":96'
choices_hash '"temperature":0.7,"seed":42,"max_tokens":96'
exit $FAILED
