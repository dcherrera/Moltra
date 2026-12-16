#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# Self-test of ks_eval's gates and scoring on a fake bench (no GPU; runs on the Mac).
# Every gate must reject its planted bad candidate, a slower candidate must score below 1 and a
# faster one above 1. Exit 0 = all checks passed.
#   tests/kernel_search/test_ks_eval.sh
set -u
cd "$(dirname "$0")/../.."
T=build/ks/test_ks_eval
rm -rf "$T" && mkdir -p "$T/base" "$T/c"
cc -O2 -Wall -o build/ks/ks_eval tests/kernel_search/ks_eval.c -lm || exit 1
cc -O2 -Wall -o build/ks/ks_fake_bench tests/kernel_search/ks_fake_bench.c || exit 1
cc -O2 -Wall -DKS_FAKE_BENCH2 -o build/ks/ks_fake_bench2 tests/kernel_search/ks_fake_bench.c || exit 1
echo "base kernel" > "$T/base/matvec_q3k.ptx"
echo "base kq kernel" > "$T/base/matvec_kquants.ptx"
echo "variant kq TOKS=21.5" > "$T/c/kq.ptx"
echo "variant kq NOLOG" > "$T/c/kqnolog.ptx"
cp "$T/base/matvec_q3k.ptx" "$T/c/identical.ptx"
echo "variant NOLOG" > "$T/c/notloaded.ptx"
echo "variant WRONG" > "$T/c/wrong.ptx"
echo "variant TOKS=18.0" > "$T/c/slower.ptx"
echo "variant TOKS=21.0" > "$T/c/faster.ptx"
cat > "$T/plan" <<EOF
set bench build/ks/ks_fake_bench
set model none
set base_ptx $T/base
set passes 3
set base_every 2
cand identical matvec_q3k $T/c/identical.ptx d0
cand missing   matvec_q3k $T/c/nope.ptx d1
cand notloaded matvec_q3k $T/c/notloaded.ptx d2
cand wrong     matvec_q3k $T/c/wrong.ptx d3
cand slower    matvec_q3k $T/c/slower.ptx d4
cand faster    matvec_q3k $T/c/faster.ptx d5
cand nochange  - - d6
cand envfast   - - d7 KS_FAKE_TOKS=22.0
cand envwrong  - - d8 KS_FAKE_WRONG=1
cand samebench - - d9 KS_BENCH=build/ks/ks_fake_bench
cand ownbench  - - d10 KS_BENCH=build/ks/ks_fake_bench2 KS_FAKE_TOKS=23.0
cand combo     matvec_q3k,matvec_kquants $T/c/faster.ptx,$T/c/kq.ptx d11
cand comboid   matvec_q3k,matvec_kquants $T/c/faster.ptx,$T/base/matvec_kquants.ptx d12
cand combonl   matvec_q3k,matvec_kquants $T/c/faster.ptx,$T/c/kqnolog.ptx d13
EOF
build/ks/ks_eval "$T/plan" "$T/out" > "$T/eval.out" 2>&1
rc=$?
fail=0
check() { # name gate ratio-test
    local row
    row=$(awk -F'\t' -v n="$1" '$2=="cand" && $3==n' "$T/out/ledger.tsv")
    local gate ratio
    gate=$(echo "$row" | cut -f8)
    ratio=$(echo "$row" | cut -f12)
    if [ "$gate" != "$2" ]; then echo "FAIL $1: gate $gate, want $2"; fail=1; return; fi
    if [ -n "$3" ] && ! awk -v r="$ratio" "BEGIN{exit !(r $3)}"; then
        echo "FAIL $1: ratio $ratio, want $3"; fail=1; return
    fi
    echo "ok   $1: $gate ratio=$ratio"
}
[ $rc -eq 0 ] || { echo "FAIL ks_eval rc=$rc"; cat "$T/eval.out"; fail=1; }
check identical G0_IDENTICAL ""
check missing   G0_MISSING ""
check notloaded G1_NOT_LOADED ""
check wrong     G3_DIGEST_DIFF ""
check slower    PASS "< 0.95"
check faster    PASS "> 1.04"
check nochange  G0_NOCHANGE ""
check envfast   PASS_ENV "> 1.09"
check envwrong  G3_DIGEST_DIFF ""
check samebench G0_SAME_BENCH ""
check ownbench  PASS_ENV "> 1.14"
check combo     PASS "> 1.06"
check comboid   G0_IDENTICAL ""
check combonl   G1_NOT_LOADED ""
[ $fail -eq 0 ] && echo "test_ks_eval: PASS" || echo "test_ks_eval: FAIL"
exit $fail
