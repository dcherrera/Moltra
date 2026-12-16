#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# qwen4exp_slots_cuda_red.sh — the red proof for tests/test_qwen4exp_slots_cuda (K80 batched
# decode of several sequences vs each alone). Needs a CUDA host; the layout arm wants
# QWEN4EXP_G3_DEVICES with two dies of one board first (e.g. "0,1,2,3,4,5" on a whole-board lease).
#
# Builds the test from a copy of HEAD (or of the tree, without git) under build/slots_cuda_red/
# (production sources are never touched): once as is (must PASS), then once per mutation of the
# batched step (each must FAIL with the test's own verdict; a crash or a build failure is
# broken, not red):
#   qsa_pos_row0    every row's attention runs at row 0's position
#   gdn_state_row0  every row's GDN recurrence runs on row 0's state
#   ple_ring_row0   every row's PLE conv ring is row 0's
#   ngram_row0      every row's engram hash history is row 0's
#   no_idx_q        the indexer queries are never computed in a batched step
#   pos_upload_one  only row 0's position reaches the dies
#   logits_row0     every row's logits are read from row 0
#   advance_row0    only row 0's sequence advances
#   rows_kv_plain   the rows append KV without the Q8W fp16 window (as plain Q8_0)
#   rows_attn_plain the rows attend without the Q8W fp16 window (as plain Q8_0)
#
# usage: [ONLY="arm ..."] tests/host/qwen4exp_slots_cuda_red.sh <foundry dir>
set -u
foundry="$(cd "${1:?foundry dir}" && pwd)"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="$repo/build/slots_cuda_red"
slt=src/models/qwen4exp_cuda_slots.c
blk=src/models/qwen4exp_cuda_blocks.c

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
    if ! make -C "$dir" FOUNDRY="$foundry" USE_CUDA=1 tests/test_qwen4exp_slots_cuda -j"${JOBS:-2}" \
            > "$dir/build.log" 2>&1; then
        echo "$name: build failed (see $dir/build.log): BROKEN"; return 1
    fi
    (cd "$dir" && ./tests/test_qwen4exp_slots_cuda) > "$dir/test.log" 2>&1
    local verdict
    verdict=$(grep -o 'test_qwen4exp_slots_cuda: [A-Z]* ([0-9]* failing checks)' "$dir/test.log")
    case "$verdict" in
        *"$want"*) echo "$name: $verdict  (expected $want) OK" ;;
        *) echo "$name: '${verdict:-no verdict}' (expected $want) WRONG"; return 1 ;;
    esac
}

fail=0
arm green "" "" PASS || fail=1
arm qsa_pos_row0 $slt 's{hp->idx_top_k / cr;\n    const size_t nq}{hp->idx_top_k / cr;\n    (void)pos;\n    const int pos0 = g->seq[g->row_seq[0]].n;\n#define pos pos0\n    const size_t nq}' FAIL || fail=1
arm gdn_state_row0 $slt 's{gdn_recurrence_row\(g, dv, &g->seq\[g->row_seq\[t\]\]}{gdn_recurrence_row(g, dv, &g->seq[g->row_seq[0]]}' FAIL || fail=1
arm ple_ring_row0 $slt 's{const pn_q4c_seq \*q = &g->seq\[g->row_seq\[t\]\];\n        fc_buffer \*v\[2\]}{const pn_q4c_seq *q = &g->seq[g->row_seq[0]];\n        fc_buffer *v[2]}' FAIL || fail=1
arm ngram_row0 $blk 's{g->row_seq \? &g->seq\[g->row_seq\[t\]\]}{g->row_seq ? &g->seq[g->row_seq[0]]}' FAIL || fail=1
arm no_idx_q $slt 's{selects \|= \(g->seq}{selects &= 0 * (g->seq}' FAIL || fail=1
arm pos_upload_one $slt 's{slot_pos, pos, \(size_t\)n \* sizeof\(int\)\)}{slot_pos, pos, sizeof(int))}' FAIL || fail=1
arm logits_row0 $slt 's{row_view\(g->die\[last\]\[p\].slot_logits, t, vl\)}{row_view(g->die[last][p].slot_logits, 0, vl)}' FAIL || fail=1
arm advance_row0 $slt 's{        g->seq\[seqs\[t\]\].n\+\+;}{        g->seq[seqs[0]].n += t == 0;}' FAIL || fail=1
arm rows_kv_plain $slt 's{pn_q4c_kv_append\(g, c, st, v\[K\], v\[V\], pos\)}{fc_qsa_kv_append_ctx(c, v[K], v[V], st->k_cache, st->v_cache, nkv, hd, g->cap, pos, 1, g->kv_type == PN_QWEN4EXP_KV_Q8W ? PN_QWEN4EXP_KV_Q8 : g->kv_type)}' FAIL || fail=1
arm rows_attn_plain $slt 's{pn_q4c_qsa_attend\(g, dv, st, v\[Q\], v\[ZQ\], v\[POS\], v\[CORE\]\)}{fc_qsa_attn_decode_kvt_ctx(c, v[Q], v[ZQ], st->k_cache, st->v_cache, s->sel, v[POS], s->m_scr, s->l_scr, s->acc_scr, v[CORE], nh, nkv, hd, g->cap, cr, budget, g->split_len, 1.0f / sqrtf((float)hd), g->kv_type == PN_QWEN4EXP_KV_Q8W ? PN_QWEN4EXP_KV_Q8 : g->kv_type)}' FAIL || fail=1
echo "qwen4exp_slots_cuda_red: $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail
