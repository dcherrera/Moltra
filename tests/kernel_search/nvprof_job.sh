#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# Kernel search step 1b (a scheduler job on ONE whole K80 board): per-kernel GPU time of the
# decode step under nvprof. The decode runs as captured graphs, so the synced SPROF split
# inflates small phases; nvprof's kernel summary is the unsynced split. Prefill is cut to
# FAKE real tokens (QWEN35_DEPTH_FAKE: then skipped to DEPTH, real attention cost) so the
# summary is decode kernels; a second run with NGEN=2 gives the prefill+load share to subtract.
#   env: OUT, MODEL (required), DEPTH (8192), NGEN (129), FAKE (64)
set -u
cd "$(dirname "$0")/../.."
OUT=${OUT:?set OUT}
MODEL=${MODEL:?set MODEL to the Qwen3.6-35B-A3B Q3_K_M gguf}
DEPTH=${DEPTH:-8192}
NGEN=${NGEN:-129}
B=tests/bench_depth_qwen35
NVPROF=${NVPROF:-/usr/local/cuda-11.4/bin/nvprof}
mkdir -p "$OUT"
DIES=${CUDA_VISIBLE_DEVICES:?no dies granted}
nvidia-smi -i "$DIES" --query-gpu=index,clocks.applications.memory,clocks.applications.graphics \
    --format=csv,noheader,nounits > "$OUT/clocks_app.txt" 2>&1
if grep -qv "^[0-9]*, 2505, 875\$" "$OUT/clocks_app.txt"; then
    echo "application clocks are not 2505,875:"; cat "$OUT/clocks_app.txt"; exit 3
fi
export QWEN35_GPU_DIES=${QWEN35_GPU_DIES:-0,1} QWEN35_MAX_SEQ=${QWEN35_MAX_SEQ:-40960}
export QWEN35_DEPTH_FAKE=${FAKE:-64} QWEN35_DEPTH_KS=1
for n in "$NGEN" 2; do
    $NVPROF --print-gpu-summary --csv --log-file "$OUT/gpu_summary_n$n.csv" \
        $B "$MODEL" 1 "$DEPTH" "$n" > "$OUT/n$n.out" 2> "$OUT/n$n.err"
    echo "ngen=$n rc=$?" >> "$OUT/meta.txt"
done
grep -h "DEPTHBENCH" "$OUT"/n*.out
echo DONE > "$OUT/DONE"
