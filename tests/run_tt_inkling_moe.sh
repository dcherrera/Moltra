#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_tt_inkling_moe.sh — Inkling p150 plan 1.7 (+ 1.3, the MXFP8 layer) on the card host: build the
#   programs the test arms (matmul_bfp8 for the device's firmware, rtriad_router, rtriad_nvfp4 and its
#   LUT red, all from ONE foundry tree so their firmware is one build), the card binary, probe the cores,
#   run the green pass (1 / 8 / 48 / 64 members), each red as its own process (PN_TT_RED is read once a
#   process), probe again. The caller holds the card (a scheduler --tt job); this script takes none.
#
#   OUT=<dir> FD=<foundry checkout> PD=<Pantheon checkout> PROG=<dir> [PROBE_CORES=all] \
#     bash tests/run_tt_inkling_moe.sh
#
# Result: $OUT/result.txt (ALLDONE last), $OUT/green.txt and $OUT/red_*.txt the card logs.
# status: new 2026-12-16.  issues: none known.  todo: none.
set -u
FD=${FD:?foundry checkout}
PD=${PD:?Pantheon checkout}
OUT=${OUT:?output directory}
PROG=${PROG:?program directory}
PROBE_CORES=${PROBE_CORES:-all}
K=$FD/tt/kernels
T=$FD/tt/tools/build/ft_tt_core
rm -rf "$OUT" "$PROG"; mkdir -p "$OUT" "$PROG"
RES=$OUT/result.txt; : > "$RES"
say () { echo "$@" >> "$RES"; }
stop () { say "$@"; say ALLDONE; exit 1; }
say "=== Inkling pn_tt_moe NVFP4 + sigmoid, plan 1.7  $(date -Is)"
say "foundry $(cat "$FD/.commit" 2>/dev/null)  Pantheon $(cat "$PD/.commit" 2>/dev/null)"

build () { # name reader compute writer reader-ct compute-ct writer-ct cbtable defines
  rm -rf "${PROG:?}/$1"
  RELOCATE_KERNEL_TEXT=1 READER_CTARGS=$5 COMPUTE_CTARGS=$6 WRITER_CTARGS=$7 KERNEL_DEFINES="$9" \
    CB_TABLE=$K/cb_tables/$8.cbtable \
    bash "$FD/tt/build_tensix_program.sh" "$K/$2" "$K/$3" "$K/$4" "$PROG/$1" > "$OUT/build_$1.log" 2>&1
  local rc=$?
  say "program $1 rc=$rc $(ls "$PROG/$1"/*.elf 2>/dev/null | wc -l) elf"
  [ $rc = 0 ] || { tail -12 "$OUT/build_$1.log" | sed 's/^/   /' >> "$RES"; stop "PROGRAM BUILD FAILED"; }
}
R=resident_matmul_reader.c; C=resident_matmul_compute.c; W=resident_matmul_writer.c
NV="-DFT_RTRIAD_MOE=1 -DFT_RTRIAD_NVFP4=1"
# The shipped recipes (tt/ft_tt_programs.h provenance; foundry tests/run_inkling_*.sh).
build matmul_bfp8 matmul_reader.c matmul_compute.c vector_add_writer.c 0,1,2048,1088 0,1,16 16,2048 matmul_bfp8_b ""
build rtriad_router $R $C $W 0,1,2048,2048,1 0,1,16,1 16,4096,1 matmul_router "-DFT_RTRIAD_ROUTER=1"
build rtriad_nvfp4 $R $C $W 0,1,2048,576,1 0,1,16,1 16,2048,1 matmul_nvfp4 "$NV"
build rtriad_nvfp4_lutred $R $C $W 0,1,2048,576,1 0,1,16,1 16,2048,1 matmul_nvfp4 "$NV -DFT_E2M1_LUT_RED"
cmp -s "$PROG/rtriad_nvfp4/trisc1.elf" "$PROG/rtriad_nvfp4_lutred/trisc1.elf" && stop "RED BUILD IDENTICAL TO THE REAL ONE"
for p in rtriad_router rtriad_nvfp4 rtriad_nvfp4_lutred; do
  for f in fw_brisc.elf fw_ncrisc.elf fw_trisc0.elf fw_trisc1.elf fw_trisc2.elf; do
    cmp -s "$PROG/matmul_bfp8/$f" "$PROG/$p/$f" || stop "FIRMWARE DIFFERS: $p $f"
  done
done
# ft_tt_core's health probe runs its own vector_add triad.
rm -rf "$PROG/vector_add"
bash "$FD/tt/build_tensix_program.sh" "$K/vector_add_reader.c" "$K/vector_add_compute.c" "$K/vector_add_writer.c" \
  "$PROG/vector_add" > "$OUT/build_vector_add.log" 2>&1 || stop "VECTOR_ADD BUILD FAILED"
make -C "$FD/tt/tools" PHASE1B=1 -j2 > "$OUT/tools.log" 2>&1 || stop "TOOLS DID NOT BUILD"
make -C "$PD" USE_TT=1 FOUNDRY="$FD" tests/test_tt_inkling_moe > "$OUT/test_build.log" 2>&1 ||
  { tail -20 "$OUT/test_build.log" | sed 's/^/   /' >> "$RES"; stop "TEST BUILD FAILED"; }
say "test built"

VA="--program $PROG/vector_add --i-know-this-must-be-a-vector-add-triad"
# shellcheck disable=SC2086
FT_TT_DRIVER=udrv "$T" probe "$PROBE_CORES" --write --driver udrv $VA > "$OUT/cores_before.txt" 2>&1
say "cores before: $(grep -a '^probe:' "$OUT/cores_before.txt" | tail -1)"
export PN_TT_PROGRAM_DIR=$PROG PN_TT_DISPATCH=oneshot FT_TT_DRIVER=udrv
summ () { grep -a "^ok \|^FAIL\|^==\|ALL CHECKS\|SOME CHECKS\|ARMED\|MoE —\|refused\|REFUSED\|failed" "$1" | cut -c1-240 | sed 's/^/   /' >> "$RES"; }
timeout 1800 "$PD/tests/test_tt_inkling_moe" --save "$OUT/green.bin" > "$OUT/green.txt" 2>&1
say "green rc=$?"; summ "$OUT/green.txt"
for red in moe_stride_off moe_mx_stride_off moe_idx_shift moe_down_offset nvfp4_lut_bit; do
  PN_TT_RED=$red timeout 900 "$PD/tests/test_tt_inkling_moe" --red $red --green "$OUT/green.bin" > "$OUT/red_$red.txt" 2>&1
  say "red $red rc=$?"; summ "$OUT/red_$red.txt"
done
# shellcheck disable=SC2086
FT_TT_DRIVER=udrv "$T" probe "$PROBE_CORES" --write --driver udrv $VA > "$OUT/cores_after.txt" 2>&1
say "cores after: $(grep -a '^probe:' "$OUT/cores_after.txt" | tail -1)"
say "finished $(date -Is)"
say ALLDONE
