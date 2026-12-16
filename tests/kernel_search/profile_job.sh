#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# Kernel search step 1 (a scheduler job on ONE whole K80 board, run from a staged src-*/Pantheon):
# the measured decode profile of Qwen3.6-35B-A3B Q3_K_M on its catalog k80-pair layout (2-die
# layer split, one die busy at a time), 1 user, plain greedy decode at DEPTH.
#   1. census of the file's tensor types;
#   2. plain run: pass 1 digests the full logits (QWEN35_DEPTH_DIGEST), passes 2-4 time clean;
#   3. profiled run: QWEN35_SPROF + QWEN35_PROF_SUB phase split (syncs: read shares, not ms).
# Clocks, throttle reasons and power are sampled every 500 ms for the whole job.
#   env: OUT, MODEL (required), DEPTH (8192), NGEN (129), PLAIN_ONLY=1 skips step 3
# Each bench run is wrapped in /usr/bin/time -v (<run>.time: peak RSS for the --ram ask).
set -u
cd "$(dirname "$0")/../.."
OUT=${OUT:?set OUT}
MODEL=${MODEL:?set MODEL to the Qwen3.6-35B-A3B Q3_K_M gguf}
DEPTH=${DEPTH:-8192}
NGEN=${NGEN:-129}
B=tests/bench_depth_qwen35
T() { /usr/bin/time -v -o "$1" "${@:2}"; }
mkdir -p "$OUT"
DIES=${CUDA_VISIBLE_DEVICES:?no dies granted}
# Constant application clocks on every granted die (the bank default is 562; never -rac).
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
{ echo "dies=$DIES model=$MODEL depth=$DEPTH ngen=$NGEN"; sha256sum $B; date -u; } > "$OUT/meta.txt"
nvidia-smi -i "$DIES" --query-gpu=index,clocks.applications.graphics,clocks.max.sm \
    --format=csv >> "$OUT/meta.txt" 2>&1
nvidia-smi -i "$DIES" --query-gpu=timestamp,index,clocks.sm,clocks_throttle_reasons.active,power.draw,temperature.gpu,utilization.gpu \
    --format=csv,noheader -lms 500 > "$OUT/clocks.csv" 2>&1 &
SAMPLER=$!
build/ks/gguf_census "$MODEL" --tensors > "$OUT/census.txt" 2>&1
t0=$(date +%s)
QWEN35_SDIAG=1 QWEN35_DEPTH_KS=1,1,1,1 QWEN35_DEPTH_DIGEST=1 QWEN35_DEPTH_DIGEST_PASSES=1 \
    T "$OUT/plain.time" $B "$MODEL" 1 "$DEPTH" "$NGEN" > "$OUT/plain.out" 2> "$OUT/plain.err"
echo "plain rc=$? secs=$(( $(date +%s) - t0 ))" >> "$OUT/meta.txt"
if [ -z "${PLAIN_ONLY:-}" ]; then
    t0=$(date +%s)
    QWEN35_SPROF=1 QWEN35_PROF_SUB=1 QWEN35_DEPTH_KS=1,1 \
        T "$OUT/prof.time" $B "$MODEL" 1 "$DEPTH" "$NGEN" > "$OUT/prof.out" 2> "$OUT/prof.err"
    echo "prof rc=$? secs=$(( $(date +%s) - t0 ))" >> "$OUT/meta.txt"
fi
grep -h "Maximum resident" "$OUT"/*.time | sed "s/^\s*/peak_rss: /" >> "$OUT/meta.txt"
# The CPU fallback must never pass as a GPU number.
if grep -q "HOST softmax\|on CPU\|upload skipped" "$OUT/plain.err"; then
    echo "plain run left the GPU path:"; grep -m3 "HOST softmax\|on CPU\|upload skipped" "$OUT/plain.err"
    echo "@assay done status=fail reason=host_path"; exit 4
fi
kill $SAMPLER 2>/dev/null
# passes 2-4 of the plain run are the clean ones (pass 1 digests)
TOKS=$(grep "^DEPTHBENCH" "$OUT/plain.out" | sed -n "2,4p" | sed "s/.*per_user=\([0-9.]*\).*/\1/" | sort -n | sed -n 2p)
[ -n "$TOKS" ] && echo "@assay result decode_tok_s=$TOKS"
grep -h "DEPTHBENCH\|DIGEST" "$OUT/plain.out"
grep -h "SPROF cum\|SUBDEC" "$OUT/prof.err" | tail -4
echo DONE > "$OUT/DONE"
[ -n "$TOKS" ] && echo "@assay done" || echo "@assay done status=fail reason=no_tok_s"
