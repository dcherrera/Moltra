#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# Kernel search build (an --ops scheduler job, run from a staged src-*/Pantheon): the CUDA
# bench_depth_qwen35 against ../foundry (PTX rebuilt by nvcc into build/ptx), the GGUF
# census and the C evaluator. Keeps the regenerated PTX as build/ks/ptx_base, the set every
# variant overrides one module of. Prints sha256s and the build time.
set -u
cd "$(dirname "$0")/../.."
mkdir -p build/ks
t0=$(date +%s)
nice -n 10 make -j"${KS_JOBS:-2}" USE_CUDA=1 FOUNDRY=../foundry tests/bench_depth_qwen35 > build/ks/build.log 2>&1
rc=$?
cc -O2 -Wall -o build/ks/gguf_census tests/kernel_search/gguf_census.c >> build/ks/build.log 2>&1 || rc=1
if [ -f tests/kernel_search/ks_eval.c ]; then
    cc -O2 -Wall -o build/ks/ks_eval tests/kernel_search/ks_eval.c -lm >> build/ks/build.log 2>&1 || rc=1
fi
rm -rf build/ks/ptx_base && mkdir -p build/ks/ptx_base
cp build/ptx/cuda_kernels/*.ptx build/ks/ptx_base/ 2>/dev/null || rc=1
tail -3 build/ks/build.log
sha256sum tests/bench_depth_qwen35 build/ptx/cuda/fc_cuda_ptx.h 2>&1
ls build/ks/ptx_base | tr '\n' ' '; echo
echo "BUILD rc=$rc secs=$(( $(date +%s) - t0 ))"
exit $rc
