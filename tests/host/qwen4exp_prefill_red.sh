#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# qwen4exp_prefill_red.sh — the red proof for tests/test_qwen4exp_prefill (CPU reference prefill,
# chunked = one-token steps). Runs on any host (no GPU).
#
# Builds the test from a copy of HEAD (or of the tree, without git) under build/prefill_red/ (production sources are never
# touched): once as is (must PASS), then once per mutation (each must FAIL with the test's own
# verdict; a crash or a build failure is broken, not red):
#   ple_first     every token of a chunk takes the PLE row ids of the chunk's first token
#   ple_once      only the chunk's first token goes through the PLE layer
#   head_row0     the logits come from the chunk's first token instead of its last
#   h_last        h holds only the last token's residual
#   taps_row0     the per-layer residuals are the first token's
#   engine_pos    the engine advances its position by one per prefill
#
# usage: [ONLY="arm ..."] tests/host/qwen4exp_prefill_red.sh <foundry dir>
set -u
foundry="$(cd "${1:?foundry dir}" && pwd)"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="$repo/build/prefill_red"
fwd=src/models/qwen4exp_forward.c
srv=src/models/qwen4exp_serve.c

# The sources under test: HEAD of a git checkout, else the tree as it is (a job's tarball),
# without build products.
snapshot() {
    if [ "$(git -C "$repo" rev-parse --show-toplevel 2>/dev/null)" = "$repo" ]; then
        git -C "$repo" archive HEAD | tar -x -C "$1"
    else
        (cd "$repo" && tar -c --exclude=./build --exclude='./tests/test_*[!.][!c]' .) | tar -x -C "$1"
    fi
}
rm -rf "$work/pristine" && mkdir -p "$work/pristine" && snapshot "$work/pristine"

arm() {  # arm <name> <file> <perl substitution> <expect PASS|FAIL>
    case " green ${ONLY:-$1} " in *" $1 "*) ;; *) return 0 ;; esac
    local name="$1" file="$2" sub="$3" want="$4" dir="$work/$1"
    rm -rf "$dir" && mkdir -p "$dir"
    snapshot "$dir"
    if [ -n "$sub" ]; then
        perl -0pi -e "$sub" "$dir/$file"
        if cmp -s "$work/pristine/$file" "$dir/$file"; then
            echo "$name: mutation did not apply: BROKEN"; return 1
        fi
    fi
    if ! make -C "$dir" FOUNDRY="$foundry" tests/test_qwen4exp_prefill -j"${JOBS:-4}" \
            > "$dir/build.log" 2>&1; then
        echo "$name: build failed (see $dir/build.log): BROKEN"; return 1
    fi
    (cd "$dir" && ./tests/test_qwen4exp_prefill) > "$dir/test.log" 2>&1
    local verdict
    verdict=$(grep -o 'test_qwen4exp_prefill: [A-Z]* ([0-9]* failing checks)' "$dir/test.log")
    case "$verdict" in
        *"$want"*) echo "$name: $verdict  (expected $want) OK" ;;
        *) echo "$name: '${verdict:-no verdict}' (expected $want) WRONG"; return 1 ;;
    esac
}

fail=0
arm green "" "" PASS || fail=1
arm ple_first $fwd 's{\(il == hp->ple_layer && ple_step\(s, tokens\[t\], X\) != 0\)}{(il == hp->ple_layer && ple_step(s, tokens[0], X) != 0)}' FAIL || fail=1
arm ple_once $fwd 's{\(il == hp->ple_layer && ple_step\(s, tokens\[t\], X\) != 0\)}{(il == hp->ple_layer && t == 0 && ple_step(s, tokens[t], X) != 0)}' FAIL || fail=1
arm head_row0 $fwd 's{memcpy\(s->X, s->Xs \+ \(size_t\)\(n - 1\) \* hcd,}{memcpy(s->X, s->Xs,}' FAIL || fail=1
arm h_last $fwd 's{memcpy\(h, s->Xs, \(size_t\)n \* hcd \* sizeof\(float\)\);}{memcpy(h + (size_t)(n - 1) * hcd, s->Xs + (size_t)(n - 1) * hcd, hcd * sizeof(float));}' FAIL || fail=1
arm taps_row0 $fwd 's{memcpy\(s->layer_out \+ \(size_t\)il \* hcd, s->Xs \+ \(size_t\)\(n - 1\) \* hcd,}{memcpy(s->layer_out + (size_t)il * hcd, s->Xs,}' FAIL || fail=1
arm engine_pos $srv 's{e->seq\[i\].pos \+= n;}{e->seq[i].pos += 1;}' FAIL || fail=1
echo "qwen4exp_prefill_red: $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail
