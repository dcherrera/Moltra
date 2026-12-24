#!/bin/bash
# The RIFE CUDA op table's gate on ONE K80 die (CUDA 11.4): build with the PTX header regenerated from
# foundry's kernels, run the CPU reference suites, tests/test_rife_ops_cuda (full: 1024x576 shapes and an
# in-between's time), tests/test_rife_interp (pn_interp_frames on the die vs the host) and the op table's red
# proof (tests/rife_ops_cuda_mutants.sh). Run from the repo root on a CUDA host:
#   FOUNDRY=<foundry checkout> bash tests/run_rife_cuda_gate.sh <out dir>
# Writes <out>/summary.txt (one line per step) and <out>/DONE or <out>/FAILED; @assay lines on stdout.
set -uo pipefail
OUT=$(mkdir -p "${1:?out dir}" && cd "$1" && pwd)
F=${FOUNDRY:?FOUNDRY}
rm -f "$OUT/DONE" "$OUT/FAILED" "$OUT/summary.txt"
fail() { echo "FAILED: $1" | tee -a "$OUT/summary.txt" > "$OUT/FAILED"; echo "@assay done"; exit 1; }
note() { echo "$*" | tee -a "$OUT/summary.txt"; }
export PATH=/usr/local/cuda-11.4/bin:$PATH
rm -f tests/test_rife_ops tests/test_rife_net tests/test_rife_ops_cuda
make -s FOUNDRY="$F" tests/test_rife_ops tests/test_rife_net > "$OUT/make_cpu.txt" 2>&1 || fail "cpu build"
for t in test_rife_ops test_rife_net; do
    ./tests/$t > "$OUT/$t.txt" 2>&1 || fail "$t"
    note "$t: $(tail -1 "$OUT/$t.txt")"
done
make -s USE_CUDA=1 FOUNDRY="$F" tests/test_rife_ops_cuda > "$OUT/make_cuda.txt" 2>&1 || fail "cuda build (make_cuda.txt)"
note "die CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
./tests/test_rife_ops_cuda > "$OUT/test_rife_ops_cuda.txt" 2>&1
rc=$?
grep -E '^FAIL|^net|worst' "$OUT/test_rife_ops_cuda.txt" >> "$OUT/summary.txt"
grep '^@assay metric' "$OUT/test_rife_ops_cuda.txt"
note "test_rife_ops_cuda rc=$rc: $(tail -1 "$OUT/test_rife_ops_cuda.txt")"
[ "$rc" = 0 ] || fail "test_rife_ops_cuda"
rm -f tests/test_rife_interp
make -s USE_CUDA=1 FOUNDRY="$F" tests/test_rife_interp > "$OUT/make_interp.txt" 2>&1 || fail "interp build (make_interp.txt)"
./tests/test_rife_interp > "$OUT/test_rife_interp.txt" 2>&1
rc=$?
grep -E '^FAIL|^die vs host' "$OUT/test_rife_interp.txt" >> "$OUT/summary.txt"
note "test_rife_interp rc=$rc: $(tail -1 "$OUT/test_rife_interp.txt")"
[ "$rc" = 0 ] || fail "test_rife_interp"
FOUNDRY="$F" bash tests/rife_interp_mutants.sh USE_CUDA=1 > "$OUT/interp_mutants.txt" 2>&1
rc=$?
grep -v '(ok)$' "$OUT/interp_mutants.txt" >> "$OUT/summary.txt"
[ "$rc" = 0 ] || fail "rife_interp_mutants"
FOUNDRY="$F" bash tests/rife_ops_cuda_mutants.sh > "$OUT/mutants.txt" 2>&1
rc=$?
cat "$OUT/mutants.txt" >> "$OUT/summary.txt"
[ "$rc" = 0 ] || fail "rife_ops_cuda_mutants"
note "mutants: $(tail -1 "$OUT/mutants.txt")"
echo DONE > "$OUT/DONE"
echo "@assay done"
