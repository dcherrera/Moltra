#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# qwen4exp_kv_red.sh — the red proof for tests/test_qwen4exp_kv (the CPU reference's f16 / Q8_0
# KV formats and their load options). Runs on any host (no GPU).
#
# Builds the test from a copy of HEAD (or of the tree, without git) under build/kv_red/
# (production sources are never touched): once as is (must PASS), then once per mutation (each
# must FAIL; a crash or a build failure is broken, not red):
#   f16_noop      round_row leaves f16 values unrounded
#   q8_scale128   the Q8_0 scale is amax / 128
#   v_unrounded   the QSA step rounds K but stores V as computed
#   set_noop      pn_qwen4exp_session_set_kv_type accepts the type and changes nothing
#   state_noring  stage_state_bytes leaves out the raw-key ring
#   map_q8_f16    the load option "q8" maps to the f16 format
#   q4_no_body    Q4 always reads the fp16 shadow (never the 4-bit body)
#   q4_no_shadow  Q4 always reads the 4-bit body (no sink / window)
#   q4_win_off1   the window takes one key more (s >= p - win)
#   q8w_no_shadow Q8W loses the fp16 shadow (reads its Q8_0 body everywhere)
#   q8w_body_fp32 Q8W's body is left unrounded (round_row skips it)
#
# usage: [ONLY="arm ..."] tests/host/qwen4exp_kv_red.sh <foundry dir>
set -u
foundry="$(cd "${1:?foundry dir}" && pwd)"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="$repo/build/kv_red"
qsa=src/models/qwen4exp_qsa.c
fwd=src/models/qwen4exp_forward.c
opt=src/local/load_options.c
ora=src/oracle/oracle_ops.c
hdr=src/models/qwen4exp.h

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
    if ! make -C "$dir" FOUNDRY="$foundry" tests/test_qwen4exp_kv -j"${JOBS:-4}" \
            > "$dir/build.log" 2>&1; then
        echo "$name: build failed (see $dir/build.log): BROKEN"; return 1
    fi
    (cd "$dir" && ./tests/test_qwen4exp_kv) > "$dir/test.log" 2>&1
    local rc=$? verdict
    # exit 0 with every test passed = PASS; exit 1 after the report = FAIL; anything else broke
    if [ $rc -eq 0 ] && grep -q 'ALL TESTS PASSED' "$dir/test.log"; then
        verdict=PASS
    elif [ $rc -eq 1 ] && grep -q ' total ' "$dir/test.log"; then
        verdict=FAIL
    else
        echo "$name: exit $rc without a report (see $dir/test.log): BROKEN"; return 1
    fi
    if [ "$verdict" = "$want" ]; then
        echo "$name: $verdict (expected $want) OK"
    else
        echo "$name: $verdict (expected $want) WRONG"; return 1
    fi
}

fail=0
arm green "" "" PASS || fail=1
arm f16_noop $qsa 's{x\[i\] = pn_oracle_round_fp16\(x\[i\]\);\n        return;}{return;}' FAIL || fail=1
arm q8_scale128 $ora 's{const float d = amax / 127;}{const float d = amax / 128;}' FAIL || fail=1
arm v_unrounded $qsa 's{pn_qwen4exp_kv_round_row\(st->kv_type, vrow, hp->head_dim_v\);}{(void)vrow;}' FAIL || fail=1
arm set_noop $fwd 's{s->qsa\[il\].kv_type = kv_type;}{(void)il;}' FAIL || fail=1
arm state_noring $qsa 's{\(uint64_t\)hp->compress_ratio \* id \* ie \+\n}{}' FAIL || fail=1
arm map_q8_f16 $opt 's{strcmp\(kv_type, "q8"\) == 0\)\n        return PN_KV_FORMAT_Q8;}{strcmp(kv_type, "q8") == 0)\n        return PN_KV_FORMAT_F16;}' FAIL || fail=1
arm q4_no_body $qsa 's{pn_qwen4exp_kv_shadowed\(st->kv_type\) && !pn_kvq4_is_fp16\(s, p, st->kv_sink, st->kv_win\)}{0}' FAIL || fail=1
arm q4_no_shadow $qsa 's{pn_qwen4exp_kv_shadowed\(st->kv_type\) && !pn_kvq4_is_fp16\(s, p, st->kv_sink, st->kv_win\)}{pn_qwen4exp_kv_shadowed(st->kv_type)}' FAIL || fail=1
arm q4_win_off1 $qsa 's{!pn_kvq4_is_fp16\(s, p, st->kv_sink, st->kv_win\)}{!pn_kvq4_is_fp16(s, p + 1, st->kv_sink, st->kv_win)}' FAIL || fail=1
arm q8w_no_shadow $hdr 's{return kv_type == PN_QWEN4EXP_KV_Q4 \|\| kv_type == PN_QWEN4EXP_KV_Q8W;}{return kv_type == PN_QWEN4EXP_KV_Q4;}' FAIL || fail=1
arm q8w_body_fp32 $qsa 's{if \(kv_type != PN_QWEN4EXP_KV_Q8 && kv_type != PN_QWEN4EXP_KV_Q8W\)}{if (kv_type != PN_QWEN4EXP_KV_Q8)}' FAIL || fail=1
echo "qwen4exp_kv_red: $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail
