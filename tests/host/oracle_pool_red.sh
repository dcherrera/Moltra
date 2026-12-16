#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# oracle_pool_red.sh — the red proof for tests/test_oracle_matvec_pool (threaded oracle matvec).
#
# Builds the test from a copy of HEAD under build/pool_red/ (production sources are never
# touched): as is (must PASS), then with each mutation (must FAIL with the test's verdict):
#   slice_short   each thread's slice stops one row short (rows left unwritten)
#   slice_shift   each thread's slice starts one row late and ends one row late (overlap + gap)
#
# usage: tests/host/oracle_pool_red.sh <foundry dir>
set -u
foundry="$(cd "${1:?foundry dir}" && pwd)"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="$repo/build/pool_red"

arm() {  # arm <name> <perl substitution> <expect PASS|FAIL>
    local name="$1" sub="$2" want="$3" dir="$work/$1" file=src/oracle/oracle_pool.c
    rm -rf "$dir" && mkdir -p "$dir"
    git -C "$repo" archive HEAD | tar -x -C "$dir"
    if [ -n "$sub" ]; then
        perl -0pi -e "$sub" "$dir/$file"
        if git -C "$repo" show "HEAD:$file" | cmp -s - "$dir/$file"; then
            echo "$name: mutation did not apply: BROKEN"; return 1
        fi
    fi
    if ! make -C "$dir" FOUNDRY="$foundry" USE_BLAS=1 tests/test_oracle_matvec_pool \
            > "$dir/build.log" 2>&1; then
        echo "$name: build failed (see $dir/build.log): BROKEN"; return 1
    fi
    "$dir/tests/test_oracle_matvec_pool" > "$dir/test.log" 2>&1
    local verdict
    verdict=$(grep -o 'test_oracle_matvec_pool: [A-Z]*' "$dir/test.log")
    case "$verdict" in
        *"$want") echo "$name: $verdict  (expected $want) OK" ;;
        *) echo "$name: '${verdict:-no verdict}' (expected $want) WRONG"; return 1 ;;
    esac
}

fail=0
arm green "" PASS || fail=1
arm slice_short 's{\*hi = \(int\)\(\(long long\)p->len \* \(id \+ 1\) / p->n\);}{*hi = (int)((long long)p->len * (id + 1) / p->n) - 1;}' FAIL || fail=1
arm slice_shift 's{\*lo = \(int\)\(\(long long\)p->len \* id / p->n\);}{*lo = (int)((long long)p->len * id / p->n) + (id > 0);}' FAIL || fail=1
echo "oracle_pool_red: $([ $fail = 0 ] && echo PASS || echo FAIL)"
exit $fail
