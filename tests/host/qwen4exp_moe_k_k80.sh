#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Qwen4 with more routed experts per token on the K80 (tests/qwen4exp_moe_k_k80.c): k = 8 (as trained)
# vs k = 12 / 16, with and without the Eq. 4 token alpha. One scheduler job on six dies of three whole
# boards (--k80 6 --whole-board).
#   MODE=smoke: (1) foundry's router test with the new fc_moe_topk_rescale on one die (PTX regenerated
#     from the foundry sources in a copy); its other PTX modules must be byte-identical to the
#     checked-in header; (2) the OFF proof: tests/qwen4exp_engine_k80 built from main (ROOT/Pantheon-main
#     + ROOT/foundry-main) and from this branch, QWEN4EXP_MOE_* unset, same prompt: the greedy hashes
#     must be identical; (3) the harness on 2 problems, short budgets.
#   MODE=full: the harness only: every problem, gen arms GEN_ARMS, KL arms KL_ARMS, speed at SPEED_LEN.
# Inputs: ROOT/Pantheon (this branch), ROOT/foundry (its foundry branch), ROOT/k16/problems.tsv;
#   smoke also ROOT/Pantheon-main, ROOT/foundry-main. env MODELDIR (the Qwen4 Q8_0 GGUFs under their
#   catalog filenames).
# Optional env: GEN_ARMS (8,16a,16), KL_ARMS (8,12a,16a,16), MAX_GEN (4096), KL_N (1024),
#   SPEED_LEN (8192), DIES (0,1,2,3,4,5: the lease's own numbering).
# Results: ROOT/out_k16/<MODE>/{build*.log,foundry_test.txt,engine_main.txt,engine_branch.txt,run.txt,
#   gen_*.txt,assay_*.txt}, then K16_DONE | K16_FAILED; "@assay" lines on stdout (summary).
# Usage (scheduler job, cwd ROOT): MODE=smoke|full MODELDIR=<dir> bash qwen4exp_moe_k_k80.sh [ROOT]
set -u
ROOT=${1:-$(pwd)}
MODE=${MODE:-smoke}
MODELDIR=${MODELDIR:?MODELDIR (the Qwen4 files)}
DIES=${DIES:-0,1,2,3,4,5}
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

    # (2) OFF: main vs branch, greedy hash of the engine test
    make -C "$ROOT/Pantheon-main" USE_CUDA=1 FOUNDRY="$ROOT/foundry-main" -j2 tests/qwen4exp_engine_k80 > "$OUT/build_main.log" 2>&1 || fail build_main "see build_main.log"
    make -C "$ROOT/Pantheon" USE_CUDA=1 FOUNDRY="$ROOT/foundry" -j2 tests/qwen4exp_engine_k80 tests/qwen4exp_moe_k_k80 > "$OUT/build_branch.log" 2>&1 || fail build_branch "see build_branch.log"
    echo "1 100 2000 30000 4 5 600 7000 80 9" > "$OUT/prompt_ids"
    "$ROOT/Pantheon-main/tests/qwen4exp_engine_k80" "$MODEL" "$ENGRAM" "$OUT/prompt_ids" 64 512 "$DIES" > "$OUT/engine_main.txt" 2>&1 || fail engine_main "see engine_main.txt"
    "$ROOT/Pantheon/tests/qwen4exp_engine_k80" "$MODEL" "$ENGRAM" "$OUT/prompt_ids" 64 512 "$DIES" > "$OUT/engine_branch.txt" 2>&1 || fail engine_branch "see engine_branch.txt"
    hm=$(grep '^run1 ' "$OUT/engine_main.txt" | sed 's/.*hash \([0-9a-f]*\).*/\1/')
    hb=$(grep '^run1 ' "$OUT/engine_branch.txt" | sed 's/.*hash \([0-9a-f]*\).*/\1/')
    grep -h '^run\|die ' "$OUT/engine_main.txt" "$OUT/engine_branch.txt"
    [ -n "$hm" ] && [ "$hm" = "$hb" ] || fail off_hash_differs "main $hm branch $hb"
    say "OFF proof: main and branch greedy hash identical ($hm)"
    echo "@assay result off_identical=1"
    head -2 "$ROOT/k16/problems.tsv" > "$OUT/problems.tsv"
    sed -n '21p' "$ROOT/k16/problems.tsv" >> "$OUT/problems.tsv"
    GEN_ARMS=${GEN_ARMS:-8,16a}
    KL_ARMS=${KL_ARMS:-8,16a}
    MAX_GEN=${MAX_GEN:-384}
    KL_N=${KL_N:-48}
    SPEED_LEN=${SPEED_LEN:-1024}
else
    make -C "$ROOT/Pantheon" USE_CUDA=1 FOUNDRY="$ROOT/foundry" -j2 tests/qwen4exp_moe_k_k80 > "$OUT/build_branch.log" 2>&1 || fail build_branch "see build_branch.log"
    cp "$ROOT/k16/problems.tsv" "$OUT/problems.tsv"
    GEN_ARMS=${GEN_ARMS:-8,16a,16}
    KL_ARMS=${KL_ARMS:-8,12a,16a,16}
    MAX_GEN=${MAX_GEN:-4096}
    KL_N=${KL_N:-1024}
    SPEED_LEN=${SPEED_LEN:-8192}
fi

# (3) the harness
echo "@assay config gen_arms=$GEN_ARMS kl_arms=$KL_ARMS max_gen=$MAX_GEN kl_n=$KL_N speed_len=$SPEED_LEN"
"$ROOT/Pantheon/tests/qwen4exp_moe_k_k80" "$MODEL" "$ENGRAM" "$OUT/problems.tsv" "$GEN_ARMS" "$KL_ARMS" \
    "$MAX_GEN" "$KL_N" "$SPEED_LEN" "$DIES" "$OUT" \
    "$ROOT/Pantheon/evals/corpus/held_out.txt" "$ROOT/Pantheon/src/models/qwen4exp_cuda_blocks.c" \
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
