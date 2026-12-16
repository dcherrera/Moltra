#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# qwen4exp_mtp_red.sh — the red proof for tests/qwen4exp_mtp_gate (3.7 MTP block, 3.6b decode).
#
# Builds the gate from a copy of HEAD under build/mtp_red/ (production sources are never
# touched): once as is (must PASS), then once per mutation applied to the copy (each must
# FAIL with the gate's own verdict — a crash or a build failure is broken, not red):
#   pos_shift      MTP attention runs one position late (row q roped and cached at q + 1)
#   hnorm_shared   hnorm uses stream 0's weights for every stream (not grouped)
#   eh_swapped     eh_proj input is [hnorm(h_s) | enorm(e)] instead of [enorm(e) | hnorm(h_s)]
#   split_kv_off   one-row decode past 512 KV cells never takes the split-KV kernel
#   split_one_nth  split-KV ignores the reference thread count (always one chunk)
#   no_dumps       the dump root is empty: the gate must not pass on self checks alone
#
# usage: tests/host/qwen4exp_mtp_red.sh <foundry dir> <tiny.gguf> <tiny-mtp.gguf> <dump root>
set -u
foundry="$(cd "${1:?foundry dir}" && pwd)"
model="$(cd "$(dirname "${2:?tiny.gguf}")" && pwd)/$(basename "$2")"
mtp="$(cd "$(dirname "${3:?tiny-mtp.gguf}")" && pwd)/$(basename "$3")"
dumps="$(cd "${4:?dump root}" && pwd)"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="$repo/build/mtp_red"
prompts="$repo/tests/data/qwen4exp_tiny_prompts.txt"

arm() {  # arm <name> <file> <perl substitution> <expect PASS|FAIL> [dump root]
    local name="$1" file="$2" sub="$3" want="$4" root="${5:-$dumps}" dir="$work/$1"
    rm -rf "$dir" && mkdir -p "$dir"
    git -C "$repo" archive HEAD | tar -x -C "$dir"
    if [ -n "$sub" ]; then
        perl -0pi -e "$sub" "$dir/$file"
        if git -C "$repo" show "HEAD:$file" | cmp -s - "$dir/$file"; then
            echo "$name: mutation did not apply: BROKEN"; return 1
        fi
    fi
    if ! make -C "$dir" FOUNDRY="$foundry" USE_BLAS=1 tests/qwen4exp_mtp_gate -j8 \
            > "$dir/build.log" 2>&1; then
        echo "$name: build failed (see $dir/build.log): BROKEN"; return 1
    fi
    "$dir/tests/qwen4exp_mtp_gate" "$model" "$mtp" "$prompts" "$root" > "$dir/gate.log" 2>&1
    local verdict
    verdict=$(grep -o 'qwen4exp_mtp_gate: [A-Z]* ([0-9]* failing checks)' "$dir/gate.log")
    case "$verdict" in
        *"$want"*) echo "$name: $verdict  (expected $want) OK" ;;
        *) echo "$name: '${verdict:-no verdict}' (expected $want) WRONG"; return 1 ;;
    esac
}

mtp_c=src/models/qwen4exp_oracle_mtp.c
qsa_c=src/models/qwen4exp_oracle_qsa.c
fail=0
arm green "" "" PASS || fail=1
arm pos_shift $mtp_c 's{&o->mtp_qsa, o->n, mix, y}{&o->mtp_qsa, o->n + 1, mix, y}' FAIL || fail=1
arm hnorm_shared $mtp_c 's{gh \+ \(size_t\)s \* e,}{gh,}' FAIL || fail=1
arm eh_swapped $mtp_c \
    's{l->enorm.data, cat\);}{l->enorm.data, cat + e);}; s{memcpy\(cat \+ e, hn}{memcpy(cat, hn}' \
    FAIL || fail=1
arm split_kv_off $qsa_c \
    's{const int split = o->ub_size == 1 && n_kv >= PN_ORACLE_FA_SPLIT_KV_MIN;}{const int split = 0;}' \
    FAIL || fail=1
arm split_one_nth $qsa_c 's{row_split\(hd, n_kv, o->ref_threads,}{row_split(hd, n_kv, 1,}' \
    FAIL || fail=1
mkdir -p "$work/empty_root"
arm no_dumps "" "" FAIL "$work/empty_root" || fail=1
echo "qwen4exp_mtp_red: $([ $fail = 0 ] && echo PASS || echo FAIL)"
exit $fail
