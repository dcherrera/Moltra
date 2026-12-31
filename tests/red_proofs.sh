#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# red_proofs.sh — the red builds of host tests that link the engine's shared objects must FAIL.
#
# Each case is a test whose red is a -D define read by an engine unit (not by the test file). The
# plain build must pass; the red build (CC="cc -D<define>") must build and then fail. A red that
# passes means the define never reached the unit: this exits 1, because that gate proves nothing.
# tests/red_guard.sh covers every red macro without running a test; this runs the ones a host can.
# The CUDA-built cases compile the CUDA host code (no GPU is touched); that is a different object
# set, so the object dirs are cleared before and after them.
#
#   sh tests/red_proofs.sh [make flags, e.g. -j4]      from the repo root
JOBS=${JOBS:-}
MK_ARGS=$*   # extra make arguments, e.g. -f OtherMakefile
fail=0
mkdir -p build/scratch

# run_case <make vars> <test> <define> <pre-tests>: plain must pass, red must fail
run_case() {
    vars=$1; t=$2; def=$3; pre=$4
    plain() {   # delete the binaries first: macOS make 3.81 skips same-second edits
        rm -f "$t" $pre
        # shellcheck disable=SC2086
        make -s $JOBS $MK_ARGS $vars "$@" $pre "$t" > build/scratch/red_proof_build.txt 2>&1 ||
            { grep -E ' error:|undefined reference|ld: |\*\*\*' build/scratch/red_proof_build.txt | head -8; return 2; }
        for p in $pre; do "./$p" > build/scratch/red_proof_pre.txt 2>&1 || return 3; done
        "./$t" > build/scratch/red_proof_run.txt 2>&1
    }
    plain; rc=$?
    if [ $rc != 0 ]; then echo "RED PROOF BROKEN: $t plain build does not pass (rc=$rc)"; fail=1; return; fi
    plain CC="cc -D$def"; rc=$?
    case $rc in
        0) echo "RED PASSED: $t built with -D$def passes: the define never reached the code"; fail=1 ;;
        1) echo "ok: $t with -D$def fails" ;;
        *) echo "RED PROOF BROKEN: $t with -D$def: build or setup failed (rc=$rc)"; fail=1 ;;
    esac
}

HOST="PORTABLE=1 USE_BLAS=1"
run_case "$HOST" tests/test_asr_backend PN_ASR_BACKEND_RED ""
run_case "$HOST" tests/test_tts_qwen3tts PN_Q3T_TTS_RED=1 tests/test_qwen3tts_model
run_case "$HOST" tests/test_tts_sessions TTS_SESSIONS_RED=1 ""   # one session shared: cross-request mixing
run_case "$HOST" tests/test_tts_sessions TTS_TURNS_RED=1 ""      # turns by arrival, not earliest due

# the CUDA-built cases: the CUDA host code is compiled and dlopen'd, no GPU is touched
CFG_OBJS="build/lib build/diffusion build/ingot build/oracle build/rife build/zimage"
rm -rf $CFG_OBJS
CUDA="PORTABLE=1 USE_CUDA=1 PN_PTX_REGEN=0"
run_case "$CUDA" tests/test_qwen35_tp_forget QW_FORGET_RED ""
rm -rf $CFG_OBJS
[ "$fail" = 0 ] || exit 1
echo "red_proofs: all reds fail"
