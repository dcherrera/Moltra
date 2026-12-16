#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# qwen4exp_prefix_cuda_red.sh — the red proof for tests/qwen4exp_prefix_k80 on the tiny model (K80 snapshots).
# Needs a CUDA host and six dies (DIES, default 0,1,2,3,4,5; a whole-board lease).
#
# Builds the runner from a copy of HEAD (or of the tree, without git) under build/prefix_cuda_red/ (production
# sources are never touched): as is (must print RESULT PASS), with an fp32 KV (B 11), a Q8W KV (B 300: past the
# 256-slot fp16 window ring) and a Q8W KV with sink 2 / window 8 (the body rows then carry most positions), then once
# per mutation of src/models/qwen4exp_cuda_snapshot.c (each must print RESULT FAIL; no result line is broken, not red).
# A = 59 (A % 4 = 3: the cut block's raw-key ring holds three keys) and D = 48, so a wrong pooled key or a lost row
# meets many top-k selections (one that no selection reads leaves the logits exact).
#   gdn_skip   the walk leaves out the GDN delta-rule state
#   raw_skip   the walk leaves out the indexer raw-key ring
#   ple_skip   the walk leaves out the PLE input rings
#   q8w: win_skip   the walk leaves out the fp16 window ring (K and V)
#   q8w: sink_skip  the walk leaves out the fp16 sink (K and V)
#   q8w w8: row_q4  the image's K / V rows sized as Q4 rows (fewer bytes than Q8_0)
#
# usage: [ONLY="arm ..."] [DIES=..] tests/host/qwen4exp_prefix_cuda_red.sh <foundry dir>
set -u
foundry="$(cd "${1:?foundry dir}" && pwd)"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="$repo/build/prefix_cuda_red"
dies=${DIES:-0,1,2,3,4,5}
snap=src/models/qwen4exp_cuda_snapshot.c

snapshot() {
    if [ "$(git -C "$repo" rev-parse --show-toplevel 2>/dev/null)" = "$repo" ]; then
        git -C "$repo" archive HEAD | tar -x -C "$1"
    else
        (cd "$repo" && tar -c --exclude=./build --exclude='./tests/test_*[!.][!c]' .) | tar -x -C "$1"
    fi
}
rm -rf "$work" && mkdir -p "$work/pristine" && snapshot "$work/pristine"
make -C "$work/pristine" FOUNDRY="$foundry" tests/gen_qwen4exp_tiny > "$work/gen.log" 2>&1 &&
    (cd "$work/pristine" && ./tests/gen_qwen4exp_tiny "$work/tiny") >> "$work/gen.log" 2>&1 ||
    { echo "tiny model: BROKEN (see $work/gen.log)"; exit 1; }

arm() {  # arm <name> <kv> <B> <perl substitution> <expect PASS|FAIL> [VAR=value ...]
    case " green green_q8w green_q8w_w8 ${ONLY:-$1} " in *" $1 "*) ;; *) return 0 ;; esac
    local name="$1" kv="$2" b="$3" sub="$4" want="$5" dir="$work/$1"
    shift 5
    mkdir -p "$dir" && snapshot "$dir"
    if [ -n "$sub" ]; then
        perl -0pi -e "$sub" "$dir/$snap"
        if cmp -s "$work/pristine/$snap" "$dir/$snap"; then
            echo "$name: mutation did not apply: BROKEN"; return 1
        fi
    fi
    if ! make -C "$dir" FOUNDRY="$foundry" USE_CUDA=1 tests/qwen4exp_prefix_k80 -j"${JOBS:-2}" \
            > "$dir/build.log" 2>&1; then
        echo "$name: build failed (see $dir/build.log): BROKEN"; return 1
    fi
    env "$@" "$dir/tests/qwen4exp_prefix_k80" "$work/tiny/qwen4exp-tiny-00001-of-00002.gguf" \
        "$work/tiny/qwen4exp-tiny-00002-of-00002.gguf" - 59 "$b" 9 48 "$dies" "$kv" > "$dir/run.log" 2>&1
    local verdict
    verdict=$(sed -n 's/^RESULT \([A-Z]*\)$/\1/p' "$dir/run.log")
    case "$verdict" in
        "$want") echo "$name: RESULT $verdict (expected $want) OK" ;;
        PASS|FAIL) echo "$name: RESULT $verdict (expected $want) WRONG"; return 1 ;;
        *) echo "$name: no result (see $dir/run.log): BROKEN"; return 1 ;;
    esac
}

fail=0
arm green fp32 11 "" PASS || fail=1
arm green_q8w q8w 300 "" PASS || fail=1
arm green_q8w_w8 q8w 300 "" PASS QWEN35_KV_Q4_SINK=2 QWEN35_KV_Q4_WIN=8 || fail=1
arm gdn_skip fp32 11 's{seg\(w, st->ssm_state, 0, fc_buffer_size\(st->ssm_state\)\)}{0}' FAIL || fail=1
arm raw_skip fp32 11 's{rc = seg\(w, st->raw_ring, 0, fc_buffer_size\(st->raw_ring\)\);}{rc = 0;}' FAIL || fail=1
arm ple_skip fp32 11 's{rc = seg\(w, g->sq->ring\[p\], 0, fc_buffer_size\(g->sq->ring\[p\]\)\);}{rc = 0;}' FAIL || fail=1
arm win_skip q8w 300 's{ \|\n\s*seg\(w, st->k_win, 0, fc_buffer_size\(st->k_win\)\) \|\n\s*seg\(w, st->v_win, 0, fc_buffer_size\(st->v_win\)\)}{}' FAIL || fail=1
arm sink_skip q8w 300 's{seg\(w, st->k_sink, 0, fc_buffer_size\(st->k_sink\)\) \|\n\s*seg\(w, st->v_sink, 0, fc_buffer_size\(st->v_sink\)\) \|\n\s*}{}' FAIL || fail=1
arm row_q4 q8w 300 's{pn_qwen4exp_kv_row_bytes\(g->kv_type, hp->head_dim_k\)}{pn_qwen4exp_kv_row_bytes(PN_QWEN4EXP_KV_Q4, hp->head_dim_k)}' FAIL \
    QWEN35_KV_Q4_SINK=2 QWEN35_KV_Q4_WIN=8 || fail=1
echo "qwen4exp_prefix_cuda_red: $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail
