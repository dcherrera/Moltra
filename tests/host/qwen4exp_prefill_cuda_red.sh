#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# qwen4exp_prefill_cuda_red.sh — the red proof for tests/test_qwen4exp_prefill_cuda (K80 batched
# prefill vs one-token steps). Needs a CUDA host; the layout arms want QWEN4EXP_G3_DEVICES with
# two dies of one board first (e.g. "0,1,2,3,4,5" on a whole-board lease).
#
# Builds the test from a copy of HEAD (or of the tree, without git) under build/prefill_cuda_red/ (production sources are never
# touched): once as is (must PASS), then once per mutation of the batched path (each must FAIL
# with the test's own verdict; a crash or a build failure is broken, not red):
#   k_rope_shift   prefill K is roped one position late (q is not)
#   gate_off       the prefill attention output skips the sigmoid gate
#   gdn_norm_one   the GDN gated norm covers only the first token of a pass
#   shexp_offset   the shared expert's hidden rows land at the one-token offset
#   embed_stream0  stream 0 of a pass's residual is never written from the embedding
#   ngram_once     only a pass's first token enters the PLE n-gram context
#   idx_q_late     the indexer queries are skipped when only a later row of the pass selects
#   handoff_row    a stage hand-off carries only the first token's residual
#   hid_rows       the rank pair's hidden exchange carries one token's rows
#   logits_row0    the logits come from the pass's first token
#   kv8_append_short  a Q8_0 pass appends one K/V row too few (the boundary-flip rule must not
#                     explain it)
#   q4_append_short   the same for Q4
#   q8w_append_short  the same for Q8W
#   overlap_stage_pos overlapped passes never upload a later stage's position (it reads the
#                     previous pass's); must FAIL with the overlap check itself saying DIFFERS
#
# usage: [ONLY="arm ..."] tests/host/qwen4exp_prefill_cuda_red.sh <foundry dir>
set -u
foundry="$(cd "${1:?foundry dir}" && pwd)"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="$repo/build/prefill_cuda_red"
fwd=src/models/qwen4exp_forward_cuda.c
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
    if ! make -C "$dir" FOUNDRY="$foundry" USE_CUDA=1 tests/test_qwen4exp_prefill_cuda -j"${JOBS:-2}" \
            > "$dir/build.log" 2>&1; then
        echo "$name: build failed (see $dir/build.log): BROKEN"; return 1
    fi
    (cd "$dir" && ./tests/test_qwen4exp_prefill_cuda) > "$dir/test.log" 2>&1
    local verdict
    verdict=$(grep -o 'test_qwen4exp_prefill_cuda: [A-Z]* ([0-9]* failing checks)' "$dir/test.log")
    case "$verdict" in
        *"$want"*) echo "$name: $verdict  (expected $want) OK" ;;
        *) echo "$name: '${verdict:-no verdict}' (expected $want) WRONG"; return 1 ;;
    esac
}

fail=0
arm green "" "" PASS || fail=1
arm k_rope_shift $blk 's{fc_rope_neox_partial_nx_ctx\(c, s->k, nkv, hd, hp->rope_dim, pos,}{fc_rope_neox_partial_nx_ctx(c, s->k, nkv, hd, hp->rope_dim, pos + 1,}' FAIL || fail=1
arm gate_off $blk 's{fc_mul_ctx\(c, s->core_l, s->zq, s->core_l, n \* nh \* hd\);}{(void)0;}' FAIL || fail=1
arm gdn_norm_one $blk 's{s->core_l, n \* nv, S, hp->rms_eps,}{s->core_l, nv, S, hp->rms_eps,}' FAIL || fail=1
arm shexp_offset $blk 's{at\(s->hidl, \(size_t\)n \* k \* ffl\)}{at(s->hidl, (size_t)k * ffl)}' FAIL || fail=1
arm embed_stream0 $blk 's{for \(int st = 0; st < hp->hc_count; st\+\+\)\n        if \(fc_buffer_copy_2d_async}{for (int st = 1; st < hp->hc_count; st++)\n        if (fc_buffer_copy_2d_async}' FAIL || fail=1
arm ngram_once $blk 's{pn_qwen4exp_ple_ctx_push\(hist, hp, tokens\[t\]\);}{if (t == 0) pn_qwen4exp_ple_ctx_push(hist, hp, tokens[t]);}' FAIL || fail=1
arm idx_q_late $blk 's{if \(\(pos \+ n\) / cr > budget && }{if ((pos + 1) / cr > budget && }' FAIL || fail=1
arm handoff_row $fwd 's{b->sc.X\[cur\], rows \* hcd \* F\)}{b->sc.X[cur], hcd * F)}' FAIL || fail=1
arm hid_rows $fwd 's{hp->expert_ff, n \* \(k \+ 1\)\)}{hp->expert_ff, k + 1)}' FAIL || fail=1
arm logits_row0 $fwd 's{fc_buffer_offset_view\(dv->sc.m, \(size_t\)\(n - 1\) \*}{fc_buffer_offset_view(dv->sc.m, (size_t)0 *}' FAIL || fail=1
arm kv8_append_short $blk 's{g->cap, pos,\n                                  n, g->kv_type\)}{g->cap, pos,\n                                  n - (g->kv_type == PN_QWEN4EXP_KV_Q8), g->kv_type)}' FAIL || fail=1
arm q4_append_short $blk 's{g->cap, pos, n, g->kv_sink,}{g->cap, pos, n - 1, g->kv_sink,}' FAIL || fail=1
arm q8w_append_short $blk 's{st->v_win, nkv, hd, g->cap, pos, n,\n}{st->v_win, nkv, hd, g->cap, pos, n - 1,\n}' FAIL || fail=1
arm overlap_stage_pos $fwd 's{for \(int p = 0; stage_pos && p < g->n_rank; p\+\+\)}{for (int p = 0; stage_pos && g->serial_prefill && p < g->n_rank; p++)}' FAIL || fail=1
case " green ${ONLY:-overlap_stage_pos} " in *" overlap_stage_pos "*)
    if grep -q 'overlap, .*DIFFERS' "$work/overlap_stage_pos/test.log"; then
        echo "overlap_stage_pos: the overlap check reports DIFFERS OK"
    else
        echo "overlap_stage_pos: the overlap check did not catch it WRONG"; fail=1
    fi ;;
esac
echo "qwen4exp_prefill_cuda_red: $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail
