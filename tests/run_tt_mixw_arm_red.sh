#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# The RED PROOF for tests/test_tt_mixw_arm: each arm mutates one rule in a COPY of the tree
# (build/mixw_red/, never the checkout), rebuilds the test from scratch and must see it FAIL.
# A clean copy must pass first, so a red is the mutation's and not the harness's.
#
# usage: tests/run_tt_mixw_arm_red.sh <foundry checkout>   (USE_TT=1, no card)
set -u
FOUNDRY_DIR="$(cd "${1:?foundry checkout}" && pwd)"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COPY="$ROOT/build/mixw_red"
ARM_C=src/accel/tt/pn_tt_mixw_arm.c
DEV_C=src/accel/tt/pn_tt_device.c

fresh_copy() {
    rm -rf "$COPY" && mkdir -p "$COPY/tests" &&
        cp -R "$ROOT/src" "$ROOT/include" "$ROOT/cli" "$ROOT/third_party" "$ROOT/tools" "$ROOT/lib" "$ROOT/Makefile" "$COPY/" &&
        cp "$ROOT/tests/test_tt_mixw_arm.c" "$COPY/tests/"
}

# Build from scratch (no .o, binary deleted: make 3.81's one-second mtime trap) and run.
build_run() {
    local rc
    rm -f "$COPY/tests/test_tt_mixw_arm"
    (cd "$COPY" && make -s USE_TT=1 FOUNDRY="$FOUNDRY_DIR" tests/test_tt_mixw_arm \
        >/dev/null 2>&1) || { echo "BUILD FAILED"; return 2; }
    (cd "$COPY" && ./tests/test_tt_mixw_arm >out.txt 2>/dev/null)
    rc=$?
    grep -E '^(FAIL|PASS)' "$COPY/out.txt"
    return "$rc"
}

fail=0
run_arm() {  # name, file, sed expression
    local name="$1" file="$2" expr="$3" out rc
    fresh_copy || { echo "ARM $name: copy failed"; fail=1; return; }
    sed -i.orig -e "$expr" "$COPY/$file"
    if cmp -s "$COPY/$file" "$COPY/$file.orig"; then
        echo "ARM $name: FAIL — the mutation did not apply"; fail=1; return
    fi
    out=$(build_run); rc=$?
    printf '%s\n' "$out" | sed 's/^/    /'
    if [ "$rc" = 1 ]; then echo "ARM $name: PASS (went red)"; else
        echo "ARM $name: FAIL — rc=$rc, the test did not catch it"; fail=1; fi
}

fresh_copy || exit 1
out=$(build_run); rc=$?
printf '%s\n' "$out" | sed 's/^/    /'
[ "$rc" = 0 ] && echo "ARM clean: PASS (green)" || { echo "ARM clean: FAIL rc=$rc"; exit 1; }

run_arm mask_mixw   "$ARM_C" 's/return PN_TT_RESIDENT_MIXW;$/return PN_TT_RESIDENT_BFP8;/'
run_arm force       "$ARM_C" \
    's/force_mixw ? PN_TT_RESIDENT_MIXW : PN_TT_RESIDENT_BFP8/PN_TT_RESIDENT_BFP8/'
run_arm moe_skip    "$ARM_C" 's/ || pn_tt_entry_is_moe_block(entry) ||/ ||/'
run_arm extra_fold  "$ARM_C" \
    's/mask |= pn_tt_artifact_dense_tile_mask(device, &device->extra_artifact);/(void)0;/'
run_arm extra_admit "$ARM_C" 's/(extra \& PN_TT_TILE_MASK_BFP4) == 0u)/true)/'
run_arm embd_bfp4   "$ARM_C" 's/entry->format != FT_TT_FORMAT_BFP4_B)/true)/'
run_arm flag_set    "$ARM_C" \
    's/parameters\[FT_TT_QUEUE_MATMUL_B_N_MAJOR\] |= flag;/(void)flag;/'
run_arm flag_bfp8   "$ARM_C" 's/if (device->resident_program != PN_TT_RESIDENT_MIXW)$/if (false)/'
run_arm presend     "$ARM_C" 's/return FT_TT_EINVAL;$/return FT_TT_OK;/'
run_arm serves_tile "$ARM_C" 's/tile_bytes == FT_TT_OP_TILE_BYTES_BFP4_B;$/true;/'
run_arm stash       "$ARM_C" \
    's/(uint64_t)stash_tiles \* page_bytes \/ weight_tile_bytes/stash_tiles/'
run_arm kind_name   "$ARM_C" 's/        return PN_TT_RESIDENT_PROGRAM;$/        return "rtriad_bfp8";/'
run_arm serves_fusion "$ARM_C" \
    's/return device->resident_program == PN_TT_RESIDENT_BFP8 \&\& device->resident_image_fused;/return device->resident_image_fused;/'
run_arm presend_fused "$ARM_C" 's/if (fused != 0u \&\& !pn_tt_resident_serves_fusion(device)) {/if (false) {/'
run_arm embd_open   "$DEV_C" \
    's/if (pn_tt_refuse_source_bfp4(&device->artifact, "artifact") != 0)/if (false)/'
run_arm have_mixw   "$DEV_C" "s/    device->have_mixw = true;/    (void)0;/"

rm -rf "$COPY"
[ "$fail" = 0 ] && echo "RED PROOF: every arm went red" || echo "RED PROOF: FAILED"
exit "$fail"
