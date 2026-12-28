#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# Kernel search: build every candidate's PTX (an --ops scheduler job, from a staged src-*/Pantheon
# whose build_job.sh has run). A candidate is tests/kernel_search/variants/<name>.patch, a diff
# of ../foundry/cuda_kernels (paths "a/cuda_kernels/<file>"), whose first line is
#   # module <module>          (the .cu it changes, e.g. matvec_q3k)
# Each is applied to a fresh copy of the kernels, its module compiled with the same nvcc flags
# as cuda_kernels/Makefile, then ptxas'd for sm_37 so the SASS stats (registers, spill, total
# instructions per kernel) land beside it. Writes build/ks/var/<name>/<module>.ptx, the .sass,
# and build/ks/var/plan.cands (one ks_eval "cand" line per candidate that compiled).
#   env: VARIANTS (space-separated names; default every patch)
set -u
cd "$(dirname "$0")/../.."
NVCC=${NVCC:-/usr/local/cuda-11.4/bin/nvcc}
BIN=$(dirname "$NVCC")
V=tests/kernel_search/variants
OUTV=build/ks/var
mkdir -p "$OUTV"
# VARIANTS=<names> rebuilds only those (the others, possibly in use by a running eval, stay).
if [ -n "${VARIANTS:-}" ]; then
    touch "$OUTV/plan.cands"
    for n in $VARIANTS; do grep -v "^cand $n " "$OUTV/plan.cands" > "$OUTV/plan.cands.tmp"; mv "$OUTV/plan.cands.tmp" "$OUTV/plan.cands"; done
    names=$VARIANTS
else
    : > "$OUTV/plan.cands"
    names=$(ls $V/*.patch 2>/dev/null | xargs -n1 basename | sed "s/\.patch$//")
fi
for n in $names; do
    p=$V/$n.patch
    mod=$(sed -n '1s/^# module //p' "$p")
    d=$OUTV/$n
    rm -rf "$d" && mkdir -p "$d/src"
    cp -R ../foundry/cuda_kernels "$d/src/cuda_kernels"
    # ingot_decode.cu and ple_engram.cu include ../third_party/ingot/ingot/cuda/ (Moltra's Ingot submodule).
    mkdir -p "$d/src/third_party/ingot/ingot" && cp -R third_party/ingot/ingot/cuda "$d/src/third_party/ingot/ingot/cuda"
    if ! (cd "$d/src" && patch -p1 -s < "$OLDPWD/$p") > "$d/patch.log" 2>&1; then
        echo "VAR $n PATCH_FAIL"; continue
    fi
    if ! (cd "$d/src/cuda_kernels" && $NVCC -ptx -arch=sm_37 -ccbin gcc-11 -Wno-deprecated-gpu-targets \
            -isystem nvcc_shim -o "../../$mod.ptx" "$mod.cu") > "$d/nvcc.log" 2>&1; then
        echo "VAR $n NVCC_FAIL"; tail -3 "$d/nvcc.log"; continue
    fi
    $BIN/ptxas -arch=sm_37 -v -o "$d/$mod.cubin" "$d/$mod.ptx" > "$d/ptxas.log" 2>&1
    $BIN/cuobjdump -sass "$d/$mod.cubin" > "$d/$mod.sass" 2>/dev/null
    h=$(sha256sum "$p" | cut -c1-12)
    echo "cand $n $mod $PWD/$d/$mod.ptx $h" >> "$OUTV/plan.cands"
    if cmp -s "$d/$mod.ptx" "build/ks/ptx_base/$mod.ptx"; then echo "VAR $n IDENTICAL_PTX"; else echo "VAR $n ok"; fi
done
# Base SASS of every module a candidate touched, for the per-kernel instruction diff.
for mod in $(awk '{print $3}' "$OUTV/plan.cands" | sort -u); do
    [ -f "$OUTV/base_$mod.sass" ] && continue
    $BIN/ptxas -arch=sm_37 -v -o "$OUTV/base_$mod.cubin" "build/ks/ptx_base/$mod.ptx" > "$OUTV/base_$mod.ptxas.log" 2>&1
    $BIN/cuobjdump -sass "$OUTV/base_$mod.cubin" > "$OUTV/base_$mod.sass" 2>/dev/null
done
wc -l < "$OUTV/plan.cands" | sed 's/^/candidates built: /'
