#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# qwen4exp_slots_red.sh — the red proof for tests/test_qwen4exp_slots (several sequences on one
# model, batched decode of several states, CPU reference). Runs on any host (no GPU).
#
# Builds the test from a copy of HEAD (or of the tree, without git) under build/slots_red/
# (production sources are never touched): once as is (must PASS), then once per mutation (each
# must FAIL with the test's own verdict; a crash or a build failure is broken, not red):
#   rows_logits    a batched step writes each row's logits into row u, not its sequence's row
#   out_pointer    logits_out[u] points at row u, not at its sequence's row
#   pos_once       a batched step advances only the first row's sequence position
#   dup_allowed    a state listed twice is stepped twice
#   attach_first   a new state takes sequence 0 whether or not it is held
#   bind_no_reset  binding a state to a row keeps the row's old contents
#   bind_keeps_old binding leaves the state's previous sequence held
#   steal_pinned   a state with no sequence may take over a pinned (scheduler) one
#   gen_no_bump    a reset leaves the sequence's generation as it was
#
# usage: [ONLY="arm ..."] tests/host/qwen4exp_slots_red.sh <foundry dir>
set -u
foundry="$(cd "${1:?foundry dir}" && pwd)"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="$repo/build/slots_red"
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
    if ! make -C "$dir" FOUNDRY="$foundry" tests/test_qwen4exp_slots -j"${JOBS:-4}" \
            > "$dir/build.log" 2>&1; then
        echo "$name: build failed (see $dir/build.log): BROKEN"; return 1
    fi
    (cd "$dir" && ./tests/test_qwen4exp_slots) > "$dir/test.log" 2>&1
    local verdict
    verdict=$(grep -o 'test_qwen4exp_slots: [A-Z]* ([0-9]* failing checks)' "$dir/test.log")
    case "$verdict" in
        *"$want"*) echo "$name: $verdict  (expected $want) OK" ;;
        *) echo "$name: '${verdict:-no verdict}' (expected $want) WRONG"; return 1 ;;
    esac
}

fail=0
arm green "" "" PASS || fail=1
arm rows_logits $srv 's{e->logits \+ \(size_t\)seqs\[u\] \* nv,(\s+)NULL\)}{e->logits + (size_t)u * nv,$1NULL)}' FAIL || fail=1
arm out_pointer $srv 's{logits_out\[u\] = e->logits \+ \(size_t\)seqs\[u\]}{logits_out[u] = e->logits + (size_t)u}' FAIL || fail=1
arm pos_once $srv 's{        e->seq\[seqs\[u\]\].pos\+\+;}{        if (u == 0) e->seq[seqs[u]].pos++;}' FAIL || fail=1
arm dup_allowed $srv 's{if \(seqs\[v\] == seqs\[u\]\)}{if (0)}' FAIL || fail=1
arm attach_first $srv 's{i = e->seq\[j\].owner \? -1 : j;}{i = j;}' FAIL || fail=1
arm bind_no_reset $srv 's{    if \(engine_reset\(e, row\) != 0\)\n        return -1;\n}{}' FAIL || fail=1
arm bind_keeps_old $srv 's{    if \(held >= 0\)\n        displace\(e, held\);\n}{}' FAIL || fail=1
arm steal_pinned $srv 's{        if \(!e->seq\[j\].pinned\)\n            i = j;}{        if (1)\n            i = j;}' FAIL || fail=1
arm gen_no_bump $srv 's{    e->seq\[i\].gen\+\+;\n}{}' FAIL || fail=1
echo "qwen4exp_slots_red: $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail
