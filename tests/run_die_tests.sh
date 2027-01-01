#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_die_tests.sh — host tests that take another path on a die, built with USE_CUDA=1 and run on
# ONE die (CUDA_VISIBLE_DEVICES from the caller, e.g. a scheduler job), from a fresh clone at COMMIT.
# The CPU suite (CI) never runs them this way.
#
#   W=<work dir> COMMIT=<sha or branch> [TESTS="..."] [REDS="test:N ..."] bash tests/run_die_tests.sh
#
# TESTS: the tests to build and run (default: the tiny Qwen3-ASR tests that load onto the die).
# REDS: reds, each must FAIL: "test:N" built with -DPN_LLAMA_CUDA_RED=N, or "test:K=V" the plain
# build run with K=V in its environment.
# Writes $W/out/<test>.txt, <test>.red<N or K>.txt and summary.txt (one line each, then DONE rc=N). Signals nothing.
set -uo pipefail
: "${W:?}" "${COMMIT:?}"
TESTS=${TESTS:-test_qwen3_asr_ingot test_llama_kv_lazy test_asr_multi_session test_qwen3_asr_stream}
REDS=${REDS:-}
REPO=${REPO:-https://github.com/dcherrera/Moltra.git}
mkdir -p "$W/out" || exit 1
W=$(cd "$W" && pwd)
rm -f "$W/out/summary.txt"
note() { echo "$*" | tee -a "$W/out/summary.txt"; }
rm -rf "$W/src"
git clone -q --filter=blob:none "$REPO" "$W/src" && git -C "$W/src" checkout -q "$COMMIT" &&
    git -C "$W/src" submodule update --init -q || { note "clone failed"; note "DONE rc=3"; exit 3; }
note "moltra $(git -C "$W/src" log --oneline -1 | cut -c1-70); die ${CUDA_VISIBLE_DEVICES:-unset}"
mk() {   # test, extra CFLAGS, log
    rm -f "$W/src/tests/$1"
    make -C "$W/src" -j1 USE_CUDA=1 PORTABLE=1 PN_PTX_REGEN=0 CC="cc $2" "tests/$1" >"$3" 2>&1
}
rc=0
for t in $TESTS; do
    if ! mk "$t" "" "$W/out/$t.make.txt"; then
        note "$t: build failed"; tail -20 "$W/out/$t.make.txt"; rc=1; continue
    fi
    (cd "$W/src" && "./tests/$t") >"$W/out/$t.txt" 2>&1
    r=$?
    note "$t: exit $r, $(grep -c 'FAIL' "$W/out/$t.txt") FAIL lines; $(tail -1 "$W/out/$t.txt")"
    grep 'FAIL' "$W/out/$t.txt" >>"$W/out/summary.txt"
    [ $r -eq 0 ] || rc=1
done
for tr in $REDS; do
    t=${tr%%:*} n=${tr#*:}
    case $n in
    *=*) k=${n%%=*} flags= envs=$n ;;
    *) k=$n flags="-DPN_LLAMA_CUDA_RED=$n" envs= ;;
    esac
    # An env red reuses the plain binary while it is there (list env reds before build reds).
    if ! { [ -z "$flags" ] && [ -x "$W/src/tests/$t" ]; } && ! mk "$t" "$flags" "$W/out/$t.red$k.make.txt"; then
        note "$t red $n: build failed"; rc=1; continue
    fi
    (cd "$W/src" && env $envs "./tests/$t") >"$W/out/$t.red$k.txt" 2>&1
    r=$?
    note "$t red $n: exit $r $([ $r -ne 0 ] && echo '(fails, as it must)' || echo '(PASSED: the test cannot fail)')"
    grep 'FAIL' "$W/out/$t.red$k.txt" >>"$W/out/summary.txt"
    [ $r -ne 0 ] || rc=1
done
rm -rf "$W/src"
note "DONE rc=$rc"
exit $rc
