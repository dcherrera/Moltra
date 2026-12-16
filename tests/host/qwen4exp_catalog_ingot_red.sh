#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Red proof for engram_coded_check (tests/host/qwen4exp_engram_coded.sh), the check behind
# qwen4exp_catalog_k80.sh ENGRAM_INGOT=1. Host only, no build. The ledger lines are the K80's own:
# coded from j-20261209-1422 (g3eq new), raw from j-20261209-1423 (the catalog profile on the GGUF).
# The coded serve must pass; a raw ledger, a store link to the GGUF, a dangling link and a log with
# no engram line must each fail.
# Usage: sh tests/host/qwen4exp_catalog_ingot_red.sh
set -u
. tests/host/qwen4exp_engram_coded.sh
D=build/qwen4exp_catalog_ingot_red
rm -rf "$D"
mkdir -p "$D"
trap 'rm -rf "$D"' EXIT
ISZ=20266162760
: > "$D/engram.gguf.ingot"
: > "$D/engram.gguf"
cat > "$D/coded.log" <<'EOF'
qwen4exp mem: die 0 (stage 0 rank 0): used 9758 of 12206 MiB = context 63 + ple 22 + hc 172 + block 352 + moe 8233 + scratch 105 + state 780 + other 27 MiB (free 2448 MiB)
qwen4exp mem: die 4 (engram 0 + side): used 10306 of 12206 MiB = context 63 + embd 515 + head 272 + engram 9441 + scratch 12 + other 0 MiB (free 1900 MiB)
qwen4exp mem: die 5 (engram 1 + side): used 10224 of 12206 MiB = context 63 + head 272 + engram 9885 + scratch 2 + other 0 MiB (free 1981 MiB)
EOF
cat > "$D/raw.log" <<'EOF'
qwen4exp mem: die 0 (stage 0 rank 0): used 9758 of 12206 MiB = context 63 + ple 22 + hc 172 + block 352 + moe 8233 + scratch 105 + state 780 + other 27 MiB (free 2448 MiB)
qwen4exp mem: die 4 (engram 0 + side): used 11002 of 12206 MiB = context 63 + embd 515 + head 272 + engram 10137 + scratch 12 + other 0 MiB (free 1204 MiB)
qwen4exp mem: die 5 (engram 1 + side): used 10954 of 12206 MiB = context 63 + head 272 + engram 10614 + scratch 2 + other 0 MiB (free 1252 MiB)
EOF
grep -v '(engram ' "$D/coded.log" > "$D/none.log"
ln -s engram.gguf.ingot "$D/to_ingot.shard00002.gguf"
ln -s engram.gguf "$D/to_gguf.shard00002.gguf"
ln -s missing.ingot "$D/dangling.shard00002.gguf"

fails=0
case_() {   # case_ <want pass|fail> <name> <log> <link>
    if engram_coded_check "$D/$3" "$D/$4" "$D/engram.gguf.ingot" "$ISZ" > "$D/out.txt"; then got=pass; else got=fail; fi
    if [ "$got" = "$1" ]; then
        echo "ok:    $2 ($got: $(cat "$D/out.txt"))"
    else
        echo "WRONG: $2: want $1, got $got ($(cat "$D/out.txt"))"; fails=$((fails + 1))
    fi
}
case_ pass "the coded serve (j-1422 ledger), link to the .ingot"     coded.log to_ingot.shard00002.gguf
case_ fail "the raw serve (j-1423 ledger), link to the .ingot"       raw.log   to_ingot.shard00002.gguf
case_ fail "the coded ledger, but the store links the GGUF"          coded.log to_gguf.shard00002.gguf
case_ fail "the raw serve and the GGUF link (ENGRAM_RED=1 on the K80)" raw.log to_gguf.shard00002.gguf
case_ fail "a dangling store link"                                   coded.log dangling.shard00002.gguf
case_ fail "no engram die ledger line"                               none.log  to_ingot.shard00002.gguf
test "$fails" -eq 0 && echo "qwen4exp_catalog_ingot_red: PASS" || { echo "qwen4exp_catalog_ingot_red: FAIL: $fails wrong" >&2; exit 1; }
