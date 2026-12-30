#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# qwen4exp_forward_cuda_red.sh — the red proof for tests/test_qwen4exp_forward_cuda
# (gate G3 on the tiny model). Needs a CUDA host (one K80 die).
#
# Builds the test from a copy of HEAD (or of the tree, without git) under build/fwd_red/ (production sources are never
# touched): once as is (must PASS), then once per mutation of the forward's sources (each must
# FAIL with the test's own verdict; a crash or a build failure is broken, not red). The device
# exchange arm needs two dies of one board in QWEN4EXP_G3_DEVICES (e.g. "0,1"):
#   ple_off        the PLE layer updates a scratch buffer instead of the residual
#   gate_swap      QSA attention gets q and the output gate swapped
#   inject_wrong   the fused combine uses the attn mixer's inject logits for the MoE output
#   shexp_off      the shared expert is dropped from the MoE output
#   rope_dim       QSA q/k RoPE rotates half the rotary dims (a shift of both q and k by one
#                  position is invisible: attention sees only relative positions)
#   gdn_silu       the GDN output gate is silu (Qwen3.6) instead of sigmoid
#   embed_stream   stream 1 of the residual is never initialised from the embedding
#   select_late    the first selecting position skips the indexer scores and top-k
#   handoff_y      a stage boundary carries the residual but not the pending block output
#   shard_swap     engram partials land in the next shard's slot on the PLE die
#   tp_out_rows    rank 1 of a pair computes rank 0's ssm_out rows
#   host_gather    a host exchange writes rank 0's runs where rank 1's belong
#   xchg_swap      a device exchange writes each rank's rows into the partner's slot
#   side_rank1     with the embedding on the engram dies, only stage 0 rank 0 gets the streams
#   side_vocab     each engram die's logits land in the next die's vocab rows
#   coded_table    the coded engram's table image starts every code lookup one symbol high
#   ar_host        the all-reduce form's host reduce drops rank 1's partials
#   ar_dev         the all-reduce form's device reduce adds rank 0's partials twice
#   ar_out_cols    with the all-reduce form, every rank's ssm_out columns are rank 0's
#   ar_down_cols   with the all-reduce form, every rank's expert down columns start at 0
#
# usage: [ONLY="arm ..."] tests/host/qwen4exp_forward_cuda_red.sh <foundry dir>
set -u
foundry="$(cd "${1:?foundry dir}" && pwd)"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="$repo/build/fwd_red"
fwd=src/models/qwen4exp_forward_cuda.c
blk=src/models/qwen4exp_cuda_blocks.c
lwt=src/models/qwen4exp_cuda_layer_weights.c
tp=src/models/qwen4exp_cuda_tp.c
sde=src/models/qwen4exp_cuda_side.c
wts=src/models/qwen4exp_cuda_weights.c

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
    case " green ${ONLY:-$1} " in *" $1 "*) ;; *) return 0 ;; esac   # ONLY="a b": just those arms
    local name="$1" file="$2" sub="$3" want="$4" dir="$work/$1"
    rm -rf "$dir" && mkdir -p "$dir"
    snapshot "$dir"
    if [ -n "$sub" ]; then
        perl -0pi -e "$sub" "$dir/$file"
        if cmp -s "$work/pristine/$file" "$dir/$file"; then
            echo "$name: mutation did not apply: BROKEN"; return 1
        fi
    fi
    if ! make -C "$dir" FOUNDRY="$foundry" USE_CUDA=1 tests/test_qwen4exp_forward_cuda -j"${JOBS:-4}" \
            > "$dir/build.log" 2>&1; then
        echo "$name: build failed (see $dir/build.log): BROKEN"; return 1
    fi
    (cd "$dir" && ./tests/test_qwen4exp_forward_cuda) > "$dir/test.log" 2>&1
    local verdict
    verdict=$(grep -o 'test_qwen4exp_forward_cuda: [A-Z]* ([0-9]* failing checks)' "$dir/test.log")
    case "$verdict" in
        *"$want"*) echo "$name: $verdict  (expected $want) OK" ;;
        *) echo "$name: '${verdict:-no verdict}' (expected $want) WRONG"; return 1 ;;
    esac
}

fail=0
arm green "" "" PASS || fail=1
arm ple_off $blk 's{fc_ple_apply_ctx\(dv->ctx, &g->ple\[p\].w, s->e, X,}{fc_ple_apply_ctx(dv->ctx, &g->ple[p].w, s->e, s->xn,}' FAIL || fail=1
arm gate_swap $blk 's{fc_qsa_attn_decode_ctx\(c, s->q, s->zq,}{fc_qsa_attn_decode_ctx(c, s->zq, s->q,}' FAIL || fail=1
arm inject_wrong $fwd 's{pending \? sc->inject\[1\] : NULL, sc->inject\[0\]}{pending ? sc->inject[0] : NULL, sc->inject[0]}' FAIL || fail=1
arm shexp_off $blk 's{fc_add_ctx\(dv->ctx, s->mof, s->mof_sh, s->y, e\)}{fc_add_ctx(dv->ctx, s->mof, s->zero_e, s->y, e)}' FAIL || fail=1
arm rope_dim $blk 's{hp->rope_dim, pos, hp->rope_theta\)}{hp->rope_dim / 2, pos, hp->rope_theta)}' FAIL || fail=1
arm gdn_silu $blk 's{s->core_l, nv, S, hp->rms_eps, 1\)}{s->core_l, nv, S, hp->rms_eps, 0)}' FAIL || fail=1
arm embed_stream $blk 's{for \(int st = 1; st < hp->hc_count; st\+\+\)}{for (int st = 2; st < hp->hc_count; st++)}' FAIL || fail=1
arm select_late $blk 's{if \(\(pos \+ 1\) / cr <= budget\)}{if ((pos + 1) / cr <= budget + 1)}' FAIL || fail=1
arm handoff_y $fwd 's{if \(pending && \(pn_q4c_xfer\(g, a->ctx, a->sc.y,}{if (0 && (pn_q4c_xfer(g, a->ctx, a->sc.y,}' FAIL || fail=1
arm shard_swap $blk 's{\(pn_q4c_xfer\(g, sh->ctx, sh->part, dv->ctx, parts\[i\], pb\)}{(pn_q4c_xfer(g, sh->ctx, sh->part, dv->ctx, dv->part[(i + 1) % g->n_shard], pb)}' FAIL || fail=1
arm tp_out_rows $lwt 's{ro = one_run\(0, \(uint64_t\)g->loc\[p\].out0, \(uint64_t\)g->loc\[p\].out\), rn}{ro = one_run(0, 0, (uint64_t)g->loc[p].out), rn}' FAIL || fail=1
arm host_gather $tp 's{memcpy\(f \+ j \* stride \+ \(size_t\)off\[p\], a}{memcpy(f + j * stride + (size_t)off[0], a}' FAIL || fail=1
arm xchg_swap $tp 's{\(size_t\)p \* wb, \(size_t\)\(1 - p\) \* wb, pitch}{(size_t)(1 - p) * wb, (size_t)p * wb, pitch}' FAIL || fail=1
arm side_rank1 $sde 's{for \(int p = 0; p < g->n_rank; p\+\+\)\n        fc_buffer_from_cpu_n\(g->die\[0\]\[p\]}{for (int p = 0; p < 1; p++)\n        fc_buffer_from_cpu_n(g->die[0][p]}' FAIL || fail=1
arm side_vocab $sde 's{logits \+ sh->vocab_begin,}{logits + g->shard[(i + 1) % g->n_shard].vocab_begin,}' FAIL || fail=1
arm coded_table $wts 's{(\n    int rc = 0;\n    for \(int s = 0; !rc && s < g->n_shard; s\+\+\) \{)}{\n    for (int c = 4; image && c < 12; c++)\n        for (int k = 0; k < 1024; k++)\n            image[c * INGOT_Q8_ROW_CTX_BYTES + k] += image[c * INGOT_Q8_ROW_CTX_BYTES + k] < 255;$1}' FAIL || fail=1
arm ar_host $tp 's{for \(int p = 1; p < g->n_rank; p\+\+\) \{\n        fc_buffer_to_cpu_n\(part}{for (int p = 2; p < g->n_rank; p++) {\n        fc_buffer_to_cpu_n(part}' FAIL || fail=1
arm ar_dev $tp 's{sc->red, sc->red_hi, out\[p\]}{sc->red, sc->red, out[p]}' FAIL || fail=1
arm ar_out_cols $lwt 's{rc = vhead_runs\(g, 0, p, S\)}{rc = vhead_runs(g, 0, 0, S)}' FAIL || fail=1
arm ar_down_cols $lwt 's{rf = one_run\(0, f0, }{rf = one_run(0, 0, }' FAIL || fail=1
echo "qwen4exp_forward_cuda_red: $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail
