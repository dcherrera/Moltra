#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# qwen4exp_graph_red.sh — the red proof for the Qwen4 decode graphs (qwen4exp_cuda_graph.c): the graph
# and pgraph modes of tests/qwen4exp_slots_k80 on the real model (graphs off vs on, every logits row's
# bits; pgraph: the pipelined step's two groups on their own stages).
# Needs a CUDA host and six dies of three whole boards (the lease seen as 0..5 unless DIES says so).
#
# Builds the bench once from a copy of HEAD (or of the tree, without git) under build/graph_red/
# (production sources are never touched), then per mutation a copy of that build with one file
# changed and rebuilt (each must FAIL its mode's rule; a crash or a build failure is broken):
#   key_no_seq        the graph key ignores which sequence a row is (one sequence's state replayed for
#                     another)
#   key_no_sparse     the graph key ignores the indexer's dense edge (a dense graph replayed past it)
#   pos_in_graph      the QSA RoPE / KV append take the host position inside the graph (stale position)
#   stage_key         pgraph: a group's key set on every stage (the other group's graph replayed)
#   pipe_interleave   pgraph: the two groups' layers interleaved while capturing (refused: cut points
#                     would depend on issue order)
#
# usage: [ONLY="arm ..."] tests/host/qwen4exp_graph_red.sh <foundry dir> <trunk> <engram> <prompt ids>
#   env LENS (default 4100,2040,3000,1500), N_GEN (default 16), CAP (default 16384), DIES, QWEN4EXP_KV;
#   pgraph: PG_L (default 2048: rows 5 ids apart cross the dense edge, each key for 3+ steps), SLOTS (2,3,4);
#   PRISTINE = an already built checkout of the same sources to copy instead of building (a job's tree);
#   WORK = where the copies go (default build/graph_red).
set -u
foundry="$(cd "${1:?foundry dir}" && pwd)"
trunk=${2:?trunk}; engram=${3:?engram}; prompt=${4:?prompt ids}
repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="${WORK:-$repo/build/graph_red}"
LENS=${LENS:-4100,2040,3000,1500}; N_GEN=${N_GEN:-16}; CAP=${CAP:-16384}; DIES=${DIES:-0,1,2,3,4,5}
PG_L=${PG_L:-2048}; SLOTS=${SLOTS:-2,3,4}
gr=src/models/qwen4exp_cuda_graph.c
blk=src/models/qwen4exp_cuda_blocks.c
slt=src/models/qwen4exp_cuda_slots.c

snapshot() {
    if [ "$(git -C "$repo" rev-parse --show-toplevel 2>/dev/null)" = "$repo" ]; then
        git -C "$repo" archive HEAD | tar -x -C "$1"
    else
        (cd "$repo" && tar -c --exclude=./build --exclude='./tests/test_*[!.][!c]' .) | tar -x -C "$1"
    fi
}
build() { make -C "$1" FOUNDRY="$foundry" USE_CUDA=1 tests/qwen4exp_slots_k80 -j"${JOBS:-2}" > "$1/build.log" 2>&1; }

rm -rf "$work" && mkdir -p "$work/pristine"
if [ -n "${PRISTINE:-}" ]; then
    (cd "$PRISTINE" && tar -c --exclude=./build/graph_red .) | tar -x -C "$work/pristine"
else
    snapshot "$work/pristine"
fi
if ! build "$work/pristine"; then echo "pristine build failed (see $work/pristine/build.log): BROKEN"; exit 1; fi

arm() {  # arm <name> <mode graph|pgraph> <file> <perl substitution> <expect PASS|FAIL>
    case " green pgreen ${ONLY:-$1} " in *" $1 "*) ;; *) return 0 ;; esac
    local name="$1" mode="$2" file="$3" sub="$4" want="$5" dir="$work/$1"
    if [ -n "$sub" ]; then
        rm -rf "$dir" && cp -a "$work/pristine" "$dir"
        perl -0pi -e "$sub" "$dir/$file"
        if cmp -s "$work/pristine/$file" "$dir/$file"; then
            echo "$name: mutation did not apply: BROKEN"; return 1
        fi
        if ! build "$dir"; then echo "$name: build failed (see $dir/build.log): BROKEN"; return 1; fi
    else
        dir="$work/pristine"
    fi
    local lens=$LENS slots=1 rule=GRAPH_RULE
    [ "$mode" = pgraph ] && lens=$PG_L slots=$SLOTS rule=PGRAPH_RULE
    "$dir/tests/qwen4exp_slots_k80" "$trunk" "$engram" "$prompt" "$mode" "$CAP" "$lens" "$N_GEN" "$slots" 256 \
        "$DIES" > "$work/$name.log" 2>&1
    local verdict
    verdict=$(grep -o "^$rule [A-Z]*" "$work/$name.log")
    grep -E '^GRAPH rows|^PGRAPH N=[0-9]* diff' "$work/$name.log"
    case "$verdict" in
        "$rule $want") echo "$name: $verdict (expected $want) OK" ;;
        *) echo "$name: '${verdict:-no verdict}' (expected $want) WRONG"; return 1 ;;
    esac
}

fail=0
arm green graph "" "" PASS || fail=1
arm pgreen pgraph "" "" PASS || fail=1
arm key_no_seq graph $gr 's{return memcmp\(a->seq, b->seq, \(size_t\)a->n \* sizeof\(int\)\) == 0;}{return 1;}' FAIL || fail=1
arm key_no_sparse graph $gr 's{a->n != b->n \|\| a->sparse != b->sparse\)}{a->n != b->n)}' FAIL || fail=1
arm pos_in_graph graph $blk 's{    if \(!g->dpos\)\n        return fc_attn_qknorm_rope_ctx}{    if (1)\n        return fc_attn_qknorm_rope_ctx}' FAIL || fail=1
arm stage_key pgraph $gr 's{    for \(int s = s0; s < s1; s\+\+\)\n        if \(!stage_direct\(e, s\)\)\n            G->cur\[s\] = e;}{    for (int s = 0; s < PN_Q4C_MAX_STAGES; s++)\n        if (!stage_direct(e, s))\n            G->cur[s] = e;}' FAIL || fail=1
arm pipe_interleave pgraph $slt 's{const int whole = pn_q4c_gr_active\(g, last\) \|\| \(n > 0 && pn_q4c_gr_active\(g, 0\)\);}{const int whole = 0;}' FAIL || fail=1
echo "qwen4exp_graph_red: $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail
