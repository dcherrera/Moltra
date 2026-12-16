#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# qwen4exp_prefix_red.sh — the red proof for tests/test_qwen4exp_prefix (Qwen4 prefix reuse and
# session images on the tiny model, CPU; any machine).
#
# Builds the test from a copy of HEAD (or of the tree, without git) under build/prefix_red/
# (production sources are never touched): once as is (must PASS), then once per mutation (each
# must FAIL with the test's own verdict; a crash or a build failure is broken, not red):
#   gdn_state     a snapshot carries zeros for the GDN delta-rule state
#   gdn_conv      a snapshot carries zeros for the GDN conv state
#   ple_hist      a snapshot carries zeros for the PLE conv history
#   ple_ctx       a snapshot carries zeros for the PLE n-gram context
#   qsa_pos       a checkpoint restore leaves the QSA layers at the old position
#   v_into_k      a full restore writes the V rows over the K rows
#   pool_half     a full image carries half of the completed blocks' pooled keys
#   raw_half      a full image carries half of the indexer raw keys
#   no_demote     a take-over leaves the displaced state at its old position
#   stale_ok      a checkpoint stays valid after its sequence was reset (generation ignored)
#   turn_tier_off the prefix cache never resumes from the turn checkpoint
#   ckpt_any_pos  a scheduler checkpoint restores whatever position the scheduler names
#   body_zero     a Q4 / Q8W full image carries zeros for the quantized body's K rows
#   no_kv_key     the layout key leaves out the KV format (an image restores across formats)
#   no_reuse      a rewound snapshot reallocates its storage on every take
#   mem_leak      a snapshot frees the caller's storage with free(), never its release
#
# usage: [ONLY="arm ..."] tests/host/qwen4exp_prefix_red.sh <foundry dir>
set -u
foundry="$(cd "${1:?foundry dir}" && pwd)"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="$repo/build/prefix_red"
fwd=src/models/qwen4exp_forward.c
srv=src/models/qwen4exp_serve.c
snp=src/models/qwen4exp_snapshot.c
pc=src/core/prefix_cache.c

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
    if ! make -C "$dir" FOUNDRY="$foundry" tests/test_qwen4exp_prefix -j"${JOBS:-4}" \
            > "$dir/build.log" 2>&1; then
        echo "$name: build failed (see $dir/build.log): BROKEN"; return 1
    fi
    (cd "$dir" && ./tests/test_qwen4exp_prefix) > "$dir/test.log" 2>&1
    local rc=$? verdict
    if grep -q "ALL TESTS PASSED" "$dir/test.log"; then verdict=PASS
    elif grep -q "\[FAIL\]" "$dir/test.log" && [ $rc -eq 1 ]; then verdict=FAIL
    else echo "$name: no verdict (exit $rc, see $dir/test.log): BROKEN"; return 1
    fi
    if [ "$verdict" = "$want" ]; then echo "$name: $verdict (expected $want) OK"
    else echo "$name: $verdict (expected $want) WRONG"; return 1
    fi
}

# zero <field>: the snapshot's segment for that field is zeros of the same size
zdef='s{(static int take_layer\()}{static int q4red_zero(pn_qwen4exp_snap *s, const void *u, size_t n) {\n    (void)u;\n    void *p = pn_qwen4exp_snap_reserve(s, n);\n    if (!p) return -1;\n    memset(p, 0, n);\n    return 0;\n}\n\n$1};'
zero() { echo "$zdef s{pn_qwen4exp_snap_append\\(snap, $1,}{q4red_zero(snap, $1,};"; }

fail=0
arm green "" "" PASS || fail=1
arm gdn_state $fwd "$(zero 'g->ssm_state')" FAIL || fail=1
arm gdn_conv $fwd "$(zero 'g->conv_state')" FAIL || fail=1
arm ple_hist $fwd "$(zero 's->ple.hist')" FAIL || fail=1
arm ple_ctx $fwd "$(zero '&s->ple_ctx')" FAIL || fail=1
arm qsa_pos $fwd 's{    q->n = pos;\n}{    q->n = s->n;\n}' FAIL || fail=1
arm v_into_k $fwd 's{put_seg\(r, q->v,}{put_seg(r, q->k,}' FAIL || fail=1
arm pool_half $fwd 's{\(n / \(size_t\)hp->compress_ratio\)}{(n / (size_t)hp->compress_ratio / 2)}g' FAIL || fail=1
arm raw_half $fwd 's{q->idx_raw, n \* id \* F\)}{q->idx_raw, (n / 2) * id * F)}g' FAIL || fail=1
arm no_demote $srv 's{        e->seq\[i\].owner->pos = 0;\n}{        (void)0;\n}' FAIL || fail=1
arm stale_ok $srv 's{return i >= 0 && pn_qwen4exp_snap_tag\(snap\) == e->seq\[i\].gen &&}{return i >= 0 &&}' FAIL || fail=1
arm turn_tier_off $pc 's{return is_qwen4\(c\) && sys_snapshot_supported\(c\);}{return 0 && is_qwen4(c);}' FAIL || fail=1
arm ckpt_any_pos $srv 's{pn_qwen4exp_snap_pos\(e->ckpt\[ck\]\) != pos\)}{0)}' FAIL || fail=1
arm body_zero $fwd "$(zero 'q->kq')" FAIL || fail=1
arm no_kv_key $fwd 's[s->qsa\[0\]\.idx_f16, s->qsa\[0\]\.kv_type, s->qsa\[0\]\.kv_sink, s->qsa\[0\]\.kv_win \};][s->qsa[0].idx_f16 };]' FAIL || fail=1
arm no_reuse $snp 's{return s->len \+ bytes <= s->cap \? 0 : resize\(s, s->len \+ bytes\);}{return resize(s, s->len + bytes);}' FAIL || fail=1
arm mem_leak $snp 's{    if \(s->data_mem\)\n        s->mem->release\(s->mem->ud, s->data\);\n    else\n}{}' FAIL || fail=1
echo "qwen4exp_prefix_red: $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail
