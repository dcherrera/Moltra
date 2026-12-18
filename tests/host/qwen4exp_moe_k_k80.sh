#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Qwen4 with more routed experts per token on the K80 (tests/qwen4exp_moe_k_k80.c): k = 8 (as trained)
# vs k = 12 / 16, with and without the Eq. 4 token alpha. One scheduler job on six dies of three whole
# boards (--k80 6 --whole-board).
#   MODE=smoke: (1) foundry's router test with the new fc_moe_topk_rescale on one die (PTX regenerated
#     from the foundry sources in a copy); its other PTX modules must be byte-identical to the
#     checked-in header; (2) the OFF proof: tests/qwen4exp_engine_k80 built from main and from this
#     branch on the same foundry (one pair per foundry staged, see below), QWEN4EXP_MOE_* unset, same
#     prompt: the greedy hashes must be identical; (3) the harness on 3 problems, short budgets.
#   MODE=full: the harness only: every problem, gen arms GEN_ARMS, KL arms KL_ARMS, speed at SPEED_LEN.
# Inputs: ROOT/Pantheon (this branch), ROOT/foundry (its foundry branch), ROOT/k16/problems.tsv;
#   smoke also ROOT/Pantheon-main + ROOT/foundry-main, and optionally ROOT/Pantheon-pin + foundry-pin
#   with ROOT/Pantheon-bpin + foundry-bpin (a second foundry, plus the new kernel). env MODELDIR (the
#   Qwen4 Q8_0 GGUFs under their catalog filenames).
# Optional env: GEN_ARMS (8,16a,16), KL_ARMS (8,12a,16a,16), MAX_GEN (4096), KL_N (1024),
#   SPEED_LEN (8192), DIES (0,1,2,3,4,5: the lease's own numbering), PN_TREE / FD_TREE (the
#   harness's trees under ROOT, Pantheon / foundry).
# Results: ROOT/out_k16/<MODE>/{build*.log,foundry_test.txt,engine_<tag>.txt,run.txt,gen_*.txt,
#   assay_*.txt}, then K16_DONE | K16_FAILED; "@assay" lines on stdout (summary).
# Usage (scheduler job, cwd ROOT): MODE=smoke|full MODELDIR=<dir> bash qwen4exp_moe_k_k80.sh [ROOT]
set -u
ROOT=${1:-$(pwd)}
MODE=${MODE:-smoke}
MODELDIR=${MODELDIR:?MODELDIR (the Qwen4 files)}
DIES=${DIES:-0,1,2,3,4,5}
PN_TREE=${PN_TREE:-Pantheon}
FD_TREE=${FD_TREE:-foundry}
OUT=$ROOT/out_k16/$MODE
MODEL=$MODELDIR/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
ENGRAM=$MODELDIR/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf
mkdir -p "$OUT"
rm -f "$OUT"/K16_DONE "$OUT"/K16_FAILED
unset QWEN4EXP_MOE_K QWEN4EXP_MOE_K_MAX QWEN4EXP_MOE_ALPHA
fail() {
    echo "FAILED: $*" | tee -a "$OUT/summary.txt"
    echo "@assay done status=fail reason=$1"
    touch "$OUT/K16_FAILED"
    exit 1
}
say() { echo "$*" | tee -a "$OUT/summary.txt"; }
[ -f "$MODEL" ] && [ -f "$ENGRAM" ] || fail missing_model "$MODEL / $ENGRAM"
[ -f "$ROOT/k16/problems.tsv" ] || fail missing_problems "$ROOT/k16/problems.tsv"
echo "@assay config mode=$MODE"

if [ "$MODE" = smoke ]; then
    # (1) foundry: regenerate the PTX in this copy, keep every module but MOE_ROUTING identical
    F=$ROOT/foundry
    cp "$F/cuda/fc_cuda_ptx.h" "$OUT/fc_cuda_ptx.checked_in.h"
    make -C "$F/cuda_kernels" > "$OUT/build_foundry_ptx.log" 2>&1 || fail foundry_ptx "see build_foundry_ptx.log"
    cp "$F/cuda/fc_cuda_ptx.h" "$OUT/fc_cuda_ptx.regen.h"
    strip_moe() { awk '/^static const char FC_PTX_MOE_ROUTING\[\]/ { skip = 1 } skip && /^    ;$/ { skip = 0; next } !skip' "$1"; }
    if strip_moe "$OUT/fc_cuda_ptx.checked_in.h" | cmp -s - <(strip_moe "$OUT/fc_cuda_ptx.regen.h"); then
        say "ptx: every module but MOE_ROUTING identical to the checked-in header"
    else
        fail ptx_other_modules "regenerated modules other than MOE_ROUTING differ"
    fi
    grep -q "fc_moe_topk_rescale" "$OUT/fc_cuda_ptx.regen.h" || fail ptx_missing "no fc_moe_topk_rescale in the regenerated header"
    make -C "$F" USE_CUDA=1 cuda/tests/test_moe_router_rank > "$OUT/build_foundry_test.log" 2>&1 || fail foundry_test_build "see build_foundry_test.log"
    "$F/cuda/tests/test_moe_router_rank" > "$OUT/foundry_test.txt" 2>&1
    rc=$?
    cat "$OUT/foundry_test.txt"
    [ $rc -eq 0 ] || fail foundry_test "test_moe_router_rank exit $rc"
    say "foundry test_moe_router_rank PASS"
    echo "@assay result foundry_test_pass=1"

    # (2) OFF: the engine test's greedy hash, main vs this branch, for each foundry staged: main =
    #   Pantheon-main + foundry-main vs branch = Pantheon + foundry (that foundry plus the new kernel);
    #   pin = Pantheon-pin + foundry-pin vs bpin = Pantheon-bpin + foundry-bpin (main's foundry
    #   submodule commit, plus the new kernel). Every staged tree runs; then each pair must match.
    echo "1 100 2000 30000 4 5 600 7000 80 9" > "$OUT/prompt_ids"
    declare -A hash
    for spec in main:Pantheon-main:foundry-main branch:Pantheon:foundry pin:Pantheon-pin:foundry-pin \
                bpin:Pantheon-bpin:foundry-bpin; do
        IFS=: read -r tag pt ft <<< "$spec"
        [ -d "$ROOT/$pt" ] && [ -d "$ROOT/$ft" ] || continue
        if ! make -C "$ROOT/$pt" USE_CUDA=1 FOUNDRY="$ROOT/$ft" -j2 tests/qwen4exp_engine_k80 > "$OUT/build_$tag.log" 2>&1; then
            hash[$tag]=build_failed
            say "engine $tag ($pt + $ft): build failed, see build_$tag.log"
            continue
        fi
        "$ROOT/$pt/tests/qwen4exp_engine_k80" "$MODEL" "$ENGRAM" "$OUT/prompt_ids" 64 512 "$DIES" > "$OUT/engine_$tag.txt" 2>&1
        rc=$?
        h=$(grep '^run1 ' "$OUT/engine_$tag.txt" | sed 's/.*hash \([0-9a-f]*\).*/\1/')
        hash[$tag]=${h:-none}
        say "engine $tag ($pt + $ft): exit $rc hash ${hash[$tag]} $(grep -m1 'non-finite' "$OUT/engine_$tag.txt")"
        grep -h '^run' "$OUT/engine_$tag.txt"
    done
    same=0
    for pair in main:branch pin:bpin; do
        a=${pair%:*} b=${pair#*:}
        [ -n "${hash[$a]:-}" ] && [ -n "${hash[$b]:-}" ] || continue
        if [ "${hash[$a]}" = "${hash[$b]}" ] && ! [[ ${hash[$a]} =~ ^[0-9a-f]+$ ]]; then
            say "OFF: $a and $b both fail (${hash[$a]}): not this change; no proof from this pair"
        elif [ "${hash[$a]}" = "${hash[$b]}" ]; then
            say "OFF proof: $a and $b greedy hash identical (${hash[$a]})"
            same=$((same + 1))
        else
            fail off_hash_differs "$a ${hash[$a]} $b ${hash[$b]}"
        fi
    done
    [ $same -gt 0 ] || fail off_no_pair "no main/branch pair gave an identical hash"
    echo "@assay result off_identical=1"
    head -2 "$ROOT/k16/problems.tsv" > "$OUT/problems.tsv"
    sed -n '21p' "$ROOT/k16/problems.tsv" >> "$OUT/problems.tsv"
    GEN_ARMS=${GEN_ARMS:-8,16a}
    KL_ARMS=${KL_ARMS:-8,16a}
    MAX_GEN=${MAX_GEN:-384}
    KL_N=${KL_N:-48}
    SPEED_LEN=${SPEED_LEN:-1024}
else
    cp "$ROOT/k16/problems.tsv" "$OUT/problems.tsv"
    GEN_ARMS=${GEN_ARMS:-8,16a,16}
    KL_ARMS=${KL_ARMS:-8,12a,16a,16}
    MAX_GEN=${MAX_GEN:-4096}
    KL_N=${KL_N:-1024}
    SPEED_LEN=${SPEED_LEN:-8192}
fi

# (3) the harness, from ROOT/PN_TREE built on ROOT/FD_TREE
make -C "$ROOT/$PN_TREE" USE_CUDA=1 FOUNDRY="$ROOT/$FD_TREE" -j2 tests/qwen4exp_moe_k_k80 > "$OUT/build_harness.log" 2>&1 || fail build_harness "see build_harness.log"
echo "@assay config gen_arms=$GEN_ARMS kl_arms=$KL_ARMS max_gen=$MAX_GEN kl_n=$KL_N speed_len=$SPEED_LEN tree=$PN_TREE+$FD_TREE"
"$ROOT/$PN_TREE/tests/qwen4exp_moe_k_k80" "$MODEL" "$ENGRAM" "$OUT/problems.tsv" "$GEN_ARMS" "$KL_ARMS" \
    "$MAX_GEN" "$KL_N" "$SPEED_LEN" "$DIES" "$OUT" \
    "$ROOT/$PN_TREE/evals/corpus/held_out.txt" "$ROOT/$PN_TREE/src/models/qwen4exp_cuda_blocks.c" \
    > "$OUT/run.txt" 2>&1
rc=$?
grep -E '^(GEN|KL|SPEED|SUM|RESULT|loaded|  die)' "$OUT/run.txt"
[ $rc -eq 0 ] && grep -q '^RESULT DONE' "$OUT/run.txt" || fail harness "exit $rc, see run.txt"
for f in "$OUT"/assay_*.txt; do   # each arm's results, keys prefixed k<arm>_
    arm=$(basename "$f" .txt); arm=${arm#assay_}
    grep -h '@assay result' "$f" | sed "s/ \([a-z0-9_]*\)=/ k${arm}_\1=/g"
done
touch "$OUT/K16_DONE"
echo "@assay done status=ok"
