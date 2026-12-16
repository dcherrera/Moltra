#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# Kernel search scoring (a scheduler job on ONE whole K80 board, from a staged src-*/Pantheon
# after build_job.sh and ptx_job.sh): pins 2505,875 on the granted dies, samples clocks and
# throttle reasons every 500 ms, writes the ks_eval plan and runs it.
#   env: OUT, MODEL (required); SELECT (candidate names, default all in build/ks/var/plan.cands);
#        EXTRA (a file of extra cand lines, e.g. env-only knobs); DEPTH (8192) NGEN (129)
#        PASSES (3) BASE_EVERY (2)
set -u
cd "$(dirname "$0")/../.."
OUT=${OUT:?set OUT}
MODEL=${MODEL:?set MODEL to the Qwen3.6-35B-A3B Q3_K_M gguf}
DIES=${CUDA_VISIBLE_DEVICES:?no dies granted}
mkdir -p "$OUT"
nvidia-smi -i "$DIES" -ac 2505,875 > "$OUT/clocks_set.txt" 2>&1 || echo "clock set FAILED" >> "$OUT/clocks_set.txt"
# The job user may not be allowed to set clocks: what counts is that 2505,875 is in effect.
nvidia-smi -i "$DIES" --query-gpu=index,clocks.applications.memory,clocks.applications.graphics \
    --format=csv,noheader,nounits > "$OUT/clocks_app.txt" 2>&1
if grep -qv "^[0-9]*, 2505, 875$" "$OUT/clocks_app.txt"; then
    echo "application clocks are not 2505,875:"; cat "$OUT/clocks_app.txt"
    echo "@assay done status=fail reason=clocks"; exit 3
fi
# The catalog k80-pair layout: a 2-die layer split over the granted dies.
export QWEN35_GPU_DIES=${QWEN35_GPU_DIES:-0,1}
# Its context cap (ctx_cap 40960): the default 4096 ring wraps at DEPTH 8192 and attention falls
# back to host softmax (CPU-bound, ~2.5 tok/s measured).
export QWEN35_MAX_SEQ=${QWEN35_MAX_SEQ:-40960}
nvidia-smi -i "$DIES" --query-gpu=timestamp,index,clocks.sm,clocks_throttle_reasons.active,power.draw,temperature.gpu,utilization.gpu \
    --format=csv,noheader -lms 500 > "$OUT/clocks.csv" 2>&1 &
SAMPLER=$!
{
    echo "set bench tests/bench_depth_qwen35"
    echo "set model $MODEL"
    echo "set base_ptx build/ks/ptx_base"
    echo "set depth ${DEPTH:-8192}"
    echo "set ngen ${NGEN:-129}"
    echo "set passes ${PASSES:-3}"
    echo "set base_every ${BASE_EVERY:-2}"
    if [ -n "${SELECT:-}" ]; then
        for n in $SELECT; do grep "^cand $n " build/ks/var/plan.cands || echo "# $n not built"; done
    else
        cat build/ks/var/plan.cands
    fi
    [ -n "${EXTRA:-}" ] && cat "$EXTRA"
} > "$OUT/plan"
{ echo "dies=$DIES"; sha256sum tests/bench_depth_qwen35 build/ks/ks_eval; date -u; } > "$OUT/meta.txt"
build/ks/ks_eval "$OUT/plan" "$OUT"
rc=$?
kill $SAMPLER 2>/dev/null
echo "ks_eval rc=$rc $(date -u)" >> "$OUT/meta.txt"
exit $rc
