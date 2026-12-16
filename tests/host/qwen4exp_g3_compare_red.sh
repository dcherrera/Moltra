#!/bin/sh
# Green and red proof of tests/qwen4exp_g3_compare: matching tables PASS; a differing id, a logprob off by
# 1e-3, a row missing from one file, and an empty input each FAIL.
# Usage: sh tests/host/qwen4exp_g3_compare_red.sh   (after: make tests/qwen4exp_g3_compare)
set -u
BIN=${BIN:-tests/qwen4exp_g3_compare}
D=${TMPDIR_G3:-build/g3_compare_red}
mkdir -p "$D"
printf 'gen\tref_id\tllama_lp1\tfp32_id\tfp32_lp@ref1\n0\t5\t-0.1\t5\t-0.50000\n1\t7\t-0.2\t7\t-1.25000\n2\t9\t-0.3\t11\t-2.00000\n' > "$D/cpu.txt"
printf '0\t5\t-0.50001\t8\t-3\t-0.50001\n1\t7\t-1.25003\t4\t-3\t-1.25003\n2\t11\t-0.9\t9\t-2\t-2.00000\n' > "$D/k.tsv"
fail=0
expect() {  # expect <name> <want 0|1> <args...>
    n=$1; want=$2; shift 2
    "$BIN" "$@" > "$D/out.txt" 2>&1; rc=$?
    [ "$rc" -eq "$want" ] || { echo "WRONG $n: exit $rc, wanted $want"; cat "$D/out.txt"; fail=1; }
}
expect green 0 "$D/cpu.txt" "$D/k.tsv"
sed 's/^1\t7/1\t6/' "$D/k.tsv" > "$D/k_id.tsv";    expect id-differs 1 "$D/cpu.txt" "$D/k_id.tsv"
sed 's/-1.25003/-1.2510/g' "$D/k.tsv" > "$D/k_lp.tsv"; expect lp-off 1 "$D/cpu.txt" "$D/k_lp.tsv"
head -2 "$D/k.tsv" > "$D/k_short.tsv";            expect row-missing 1 "$D/cpu.txt" "$D/k_short.tsv"
: > "$D/empty.tsv";                                expect empty 1 "$D/cpu.txt" "$D/empty.tsv"
[ "$fail" -eq 0 ] && echo "qwen4exp_g3_compare red/green: PASS" || echo "qwen4exp_g3_compare red/green: FAIL"
exit "$fail"
