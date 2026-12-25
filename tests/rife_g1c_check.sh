#!/bin/bash
# build/rife_g1c can pass and can fail, on a real RIFE model on the CPU: the oracle frames are `moltra interpolate
# --cpu` of the same keyframes (identical: pass), then the t=0.25 / 0.75 frames swapped, one missing, and a floor
# above identical's 999 dB (each must fail); a middle frame equal to the t=0.5 frame gives 999 dB ground truth.
# Needs RIFE_GGUF (a converted model) and RIFE_A / RIFE_B (two
# same-size PNG keyframes); skips without them. Run from the repo root after `make moltra build/rife_g1c`.
set -u
G1C=${G1C:-./build/rife_g1c}   # tests/rife_g1c_mutants.sh points it at a mutated build
: "${RIFE_GGUF:=}" "${RIFE_A:=}" "${RIFE_B:=}"
if [ -z "$RIFE_GGUF" ] || [ -z "$RIFE_A" ] || [ -z "$RIFE_B" ]; then
    echo "skip rife_g1c_check (RIFE_GGUF / RIFE_A / RIFE_B unset)"; exit 0
fi
D=build/scratch/g1c
rm -rf "$D" && mkdir -p "$D/eval" "$D/oracle" "$D/o" || exit 2
cp "$RIFE_A" "$D/eval/x_0.png" && cp "$RIFE_B" "$D/eval/x_2.png" || exit 2
printf '# id seq first step kind\nx synthetic 0 1 small\n' > "$D/list.txt"
./moltra interpolate --cpu --model "$RIFE_GGUF" --a "$RIFE_A" --b "$RIFE_B" --times 0.25,0.5,0.75 --out "$D/o" \
    2> "$D/interp.txt" || { cat "$D/interp.txt"; exit 2; }
mv "$D/o/frame_01.png" "$D/oracle/x_t025.png" && mv "$D/o/frame_02.png" "$D/oracle/x_t050.png" &&
    mv "$D/o/frame_03.png" "$D/oracle/x_t075.png" || exit 2
fail=0
g1c() { "$G1C" --cpu --model "$RIFE_GGUF" --eval "$D/eval" --oracle "$D/oracle" --list "$D/list.txt" "$@" \
    > "$D/out.txt" 2>&1; }
check() {  # want_rc what
    if [ "$rc" = "$1" ]; then echo "ok: $2"; else echo "FAIL: $2 (rc $rc, want $1)"; tail -5 "$D/out.txt"; fail=1; fi
}
g1c; rc=$?
check 0 "identical frames pass"
grep -q 'passed=3 psnr_vs_oracle_db_worst=999.000' "$D/out.txt" || { echo "FAIL: 3 cases at 999 dB"; fail=1; }
mv "$D/oracle/x_t025.png" "$D/s.png" && mv "$D/oracle/x_t075.png" "$D/oracle/x_t025.png" &&
    mv "$D/s.png" "$D/oracle/x_t075.png"
g1c; rc=$?
check 1 "t=0.25 and 0.75 swapped fail"
mv "$D/oracle/x_t025.png" "$D/s.png" && mv "$D/oracle/x_t075.png" "$D/oracle/x_t025.png" &&
    mv "$D/s.png" "$D/oracle/x_t075.png"
g1c; rc=$?
check 0 "swapped back pass"
mv "$D/oracle/x_t050.png" "$D/gone.png"
g1c; rc=$?
check 1 "a missing oracle frame fails"
mv "$D/gone.png" "$D/oracle/x_t050.png"
g1c --min 1000; rc=$?
check 1 "a floor above 999 dB fails"
grep -q 'psnr_gt_db_t050=-1.0000' "$D/out.txt" || { echo "FAIL: no ground truth gives -1"; fail=1; }
cp "$D/oracle/x_t050.png" "$D/eval/x_1.png"   # the ground truth = the t=0.5 frame: 999 dB, a small-motion case
g1c; rc=$?
check 0 "with a ground truth"
grep -q 'psnr_gt_db_t050=999.0000 psnr_gt_db_small=999.0000 psnr_gt_db_large=-1.0000' "$D/out.txt" ||
    { echo "FAIL: ground truth at t=0.5 999 dB, small"; grep '^@assay result' "$D/out.txt"; fail=1; }
cp "$D/oracle/x_t025.png" "$D/eval/x_1.png"
g1c; rc=$?
grep -q 'psnr_gt_db_t050=999.0000' "$D/out.txt" && { echo "FAIL: the ground truth is not the t=0.5 frame"; fail=1; }
"$G1C" --cpu --model "$RIFE_GGUF" --eval "$D/eval" --list "$D/list.txt" > "$D/out.txt" 2>&1; rc=$?
check 0 "no oracle: frames back pass"
[ "$fail" = 0 ] && echo "ok rife_g1c_check" || { echo "FAIL rife_g1c_check"; exit 1; }
