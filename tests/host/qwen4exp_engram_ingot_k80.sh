#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# Qwen4 engram as an Ingot file on the K80: the table coded with row access (Ingot mode 3 Q8_0,
# 16-row one-lane groups) lives on the two engram dies and every gathered row is decoded there
# (foundry fc_ple_gather_q80r). Same bits as the raw table; what changes is each engram die's
# free memory. One scheduler job on six dies of three whole boards (--k80 6 --whole-board; the
# lease seen as dies 0..5 unless DIES says otherwise). The script never sets CUDA_VISIBLE_DEVICES.
# Inputs: ROOT/Pantheon (this branch) and ROOT/foundry (the branch with the row access kernels),
# from git archive; every mode regenerates the PTX here (nvcc 11.4) before it builds.
#   MODE=g2: regenerate the PTX (header, md5s, ple_engram ptxas to OUT); foundry's test_ple_q80r
#     (K80: gather bit-identical to the raw gather on two shards, every row checked, timing) and
#     test_ple_q80r_ref (the device decoder as C vs the codec); Pantheon's tiny gates
#     test_qwen4exp_forward_cuda (with the .ingot engram arm) and test_qwen4exp_engram_ingot (CPU).
#   MODE=red: the PTX with -DQ80R_RED=1 (code context without the median) must fail
#     test_ple_q80r; the clean PTX restored; Pantheon's red arm coded_table
#     (tests/host/qwen4exp_forward_cuda_red.sh) must fail the tiny gate, green must pass.
#   MODE=check: tests/qwen4exp_engram_check on ENGRAM (the raw GGUF) and INGOT (its .ingot):
#     every row decoded on the engram dies (CHECK_DIES, default the last two) against the raw
#     row, and the .ingot's recorded hash of its source against the raw table.
#   MODE=g3eq: the real model on the G1 prompts (G1DIR, PROMPTS default "1 2 3 4 5 6 7 8"),
#     teacher-forced with qwen4exp_g3 ref, OLD = ENGRAM and NEW = INGOT: every prompt's logits
#     hash must be equal; per-die memory lines of both loads.
#   MODE=speed: decode tok/s, OLD and NEW alternated (OLD NEW OLD NEW), qwen4exp_g3 bench
#     N_GEN (default 128) greedy tokens after PROMPT (default $G1DIR/p8.prompt_ids).
#   MODE=prefill: chunked prefill tok/s (qwen4exp_g3 prefill, PREFILL_LEN default 8192, CHUNK
#     256, REPS 2 per load), OLD NEW OLD NEW; every last-row logits hash must be equal.
# env MODEL ENGRAM INGOT G1DIR, KV (KV type, default q8).
# Assay (experiment qwen4-engram-gather): stdout carries only "@assay config / metric / done":
#   g2 step 0: q80r_pass, ref_pass, forward_pass, engram_ingot_pass;  red step 0: caught (of 2);
#   check step 0: rows, bad_rows, hash_equal;  g3eq step 0: prompts, hash_equal, old/new_ms_token;
#   speed step 0: old_tps, new_tps, old_tps_1 .. new_tps_2;  prefill step 0: old_tps, new_tps,
#   hash_equal.
# Results: ROOT/out_engram/{build.log,<mode>*.txt,...,ENGRAM_DONE|ENGRAM_FAILED}.
# Usage (scheduler job, cwd ROOT): MODE=g2|red|check|g3eq|speed|prefill sh qwen4exp_engram_ingot_k80.sh [ROOT]
set -eu
ROOT=${1:-$(pwd)}
MODE=${MODE:-g2}
OUT=$ROOT/out_engram
DIES=${DIES:-0,1,2,3,4,5}
CHECK_DIES=${CHECK_DIES:-$(echo "$DIES" | awk -F, '{print $(NF-1) "," $NF}')}
P=$ROOT/Pantheon
F=$ROOT/foundry
KV=${KV:-q8}
mkdir -p "$OUT"
rm -f "$OUT"/ENGRAM_DONE "$OUT"/ENGRAM_FAILED
trap 'rc=$?; [ -f "$OUT/ENGRAM_DONE" ] || { touch "$OUT/ENGRAM_FAILED"; echo "qwen4exp_engram_ingot_k80 $MODE FAILED (exit $rc)"; }' EXIT
echo "start $(date -u +%FT%TZ) MODE=$MODE CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}" > "$OUT/$MODE.env"

ptx() {   # ptx [nvcc extra flags]: every module into cuda/fc_cuda_ptx.h (the changed ones rebuilt)
    rm -f "$F"/cuda_kernels/ple_engram.ptx "$F"/cuda_kernels/hyper_conn.ptx
    make -C "$F/cuda_kernels" NVCCFLAGS_EXTRA="${1:-}" >> "$OUT/build.log" 2>&1
}

q80r_gate() {   # q80r_gate <log>: 0 when foundry's K80 row access test passes
    rm -f "$F"/cuda/tests/test_ple_q80r
    make -C "$F" USE_CUDA=1 cuda/tests/test_ple_q80r >> "$OUT/build.log" 2>&1
    (cd "$F" && ./cuda/tests/test_ple_q80r) > "$1" 2>&1
}

fresh() {   # fresh <binary>: this foundry's PTX regenerated, no Pantheon object built on an older one
    : > "$OUT/build.log"
    ptx
    find "$P/build" -name 'fc_cuda*.o' -exec rm -f {} + 2>/dev/null || true
    rm -f "$P/$1"
}

g3_build() {
    fresh tests/qwen4exp_g3
    make -C "$P" USE_CUDA=1 FOUNDRY="$F" -j2 tests/qwen4exp_g3 >> "$OUT/build.log" 2>&1
    sha256sum "$P/tests/qwen4exp_g3" > "$OUT/${MODE}_binary.sha256"
}

assay() { echo "@assay $*"; }

rc=0
case "$MODE" in
g2)
    assay config mode=g2
    : > "$OUT/build.log"
    ptx
    cp "$F/cuda/fc_cuda_ptx.h" "$OUT/fc_cuda_ptx.h"
    md5sum "$F/cuda/fc_cuda_ptx.h" "$F"/cuda_kernels/*.ptx > "$OUT/ptx.md5"
    /usr/local/cuda-11.4/bin/ptxas -arch=sm_37 -v "$F/cuda_kernels/ple_engram.ptx" -o /dev/null \
        > "$OUT/ptxas_ple_engram.txt" 2>&1 || true
    g=PASS
    q80r_gate "$OUT/g2_q80r.txt" || g=FAIL
    make -C "$F" USE_CUDA=1 test-ple-q80r-ref > "$OUT/g2_q80r_ref.txt" 2>&1 || g=FAIL
    rm -f "$P"/tests/test_qwen4exp_forward_cuda "$P"/tests/test_qwen4exp_engram_ingot
    find "$P/build" -name 'fc_cuda*.o' -exec rm -f {} + 2>/dev/null || true   # the new PTX header
    make -C "$P" USE_CUDA=1 FOUNDRY="$F" -j2 tests/test_qwen4exp_forward_cuda \
        tests/test_qwen4exp_engram_ingot >> "$OUT/build.log" 2>&1 || g=FAIL
    (cd "$P" && QWEN4EXP_G3_DEVICES="$DIES" ./tests/test_qwen4exp_forward_cuda) \
        > "$OUT/g2_forward_cuda.txt" 2>&1 || g=FAIL
    (cd "$P" && ./tests/test_qwen4exp_engram_ingot) > "$OUT/g2_engram_ingot.txt" 2>&1 || g=FAIL
    qp=0; grep -q 'test_ple_q80r: PASS' "$OUT/g2_q80r.txt" && qp=1
    rp=0; grep -q 'test_ple_q80r_ref: PASS' "$OUT/g2_q80r_ref.txt" && rp=1
    fp=0; grep -q 'test_qwen4exp_forward_cuda: PASS' "$OUT/g2_forward_cuda.txt" && fp=1
    ep=0; grep -q 'ALL TESTS PASSED' "$OUT/g2_engram_ingot.txt" && ep=1
    { grep -E 'bit-identical|DIFFER|rows differ|gather_q80' "$OUT/g2_q80r.txt"; tail -n 1 "$OUT/g2_q80r.txt"
      tail -n 1 "$OUT/g2_q80r_ref.txt"
      grep -E 'engram|DIFFERS' "$OUT/g2_forward_cuda.txt"; tail -n 1 "$OUT/g2_forward_cuda.txt"
      grep -E 'differ|PASS|FAIL' "$OUT/g2_engram_ingot.txt" | tail -n 6; echo "RESULT $g"; } > "$OUT/g2.txt"
    assay metric step=0 q80r_pass=$qp ref_pass=$rp forward_pass=$fp engram_ingot_pass=$ep
    [ "$g" = PASS ] || rc=1
    ;;
red)
    assay config mode=red
    : > "$OUT/build.log"
    : > "$OUT/red.txt"
    caught=0
    ptx "-DQ80R_RED=1"
    if q80r_gate "$OUT/red_q80r.txt"; then echo "Q80R_RED=1: test_ple_q80r PASSED: not caught" >> "$OUT/red.txt"
    else echo "Q80R_RED=1: test_ple_q80r FAILED: caught" >> "$OUT/red.txt"; caught=$((caught + 1)); fi
    ptx   # the clean PTX back
    (cd "$P" && QWEN4EXP_G3_DEVICES="$DIES" ONLY="coded_table" \
        bash tests/host/qwen4exp_forward_cuda_red.sh "$F") > "$OUT/red_pantheon.txt" 2>&1 || true
    grep -E '^(green|coded_table):' "$OUT/red_pantheon.txt" >> "$OUT/red.txt" || true
    caught=$((caught + $(grep -cE '^coded_table: .*expected FAIL\) OK' "$OUT/red_pantheon.txt" || true)))
    grep -qE '^green: .*expected PASS\) OK' "$OUT/red_pantheon.txt" || caught=0
    all=PASS; [ $caught -eq 2 ] || { all=FAIL; rc=1; }
    echo "RESULT red $all ($caught of 2 mutations caught)" >> "$OUT/red.txt"
    assay metric step=0 mutations=2 caught=$caught
    ;;
check)
    assay config mode=check dies=$CHECK_DIES
    fresh tests/qwen4exp_engram_check
    make -C "$P" USE_CUDA=1 FOUNDRY="$F" -j2 tests/qwen4exp_engram_check >> "$OUT/build.log" 2>&1
    (cd "$P" && ./tests/qwen4exp_engram_check "$ENGRAM" "$INGOT" "$CHECK_DIES") > "$OUT/check.txt" 2>&1 || rc=1
    grep '^@assay ' "$OUT/check.txt" || true
    ;;
g3eq)
    g3_build
    prompts=${PROMPTS:-1 2 3 4 5 6 7 8}
    assay config mode=g3eq kv=$KV prompts="$prompts"
    (cd "$P" && ./tests/qwen4exp_g3 -l 2,2,2 -k "$KV" "$MODEL" "$ENGRAM" ref "$G1DIR" $prompts) \
        > "$OUT/g3eq_old.txt" 2>&1 || rc=1
    (cd "$P" && ./tests/qwen4exp_g3 -l 2,2,2 -k "$KV" "$MODEL" "$INGOT" ref "$G1DIR" $prompts) \
        > "$OUT/g3eq_new.txt" 2>&1 || rc=1
    grep '^logits_hash' "$OUT/g3eq_old.txt" > "$OUT/hash_old.txt" || true
    grep '^logits_hash' "$OUT/g3eq_new.txt" > "$OUT/hash_new.txt" || true
    n=$(wc -l < "$OUT/hash_old.txt")
    eq=0; [ "$n" -gt 0 ] && cmp -s "$OUT/hash_old.txt" "$OUT/hash_new.txt" && eq=1
    ms() { sed -n 's/.*decode \([0-9.]*\) ms\/token.*/\1/p' "$1" | awk '{s+=$1; n++} END {if (n) printf "%.2f", s/n}'; }
    { echo "prompts $n, logits hashes equal: $eq"; diff "$OUT/hash_old.txt" "$OUT/hash_new.txt" || true
      grep 'qwen4exp mem:' "$OUT/g3eq_old.txt" | sed 's/^/OLD /'; grep 'qwen4exp mem:' "$OUT/g3eq_new.txt" | sed 's/^/NEW /'
      echo "RESULT g3eq $([ $eq = 1 ] && echo PASS || echo FAIL)"; } > "$OUT/g3eq.txt"
    assay metric step=0 prompts=$n hash_equal=$eq old_ms_token=$(ms "$OUT/g3eq_old.txt") new_ms_token=$(ms "$OUT/g3eq_new.txt")
    [ $eq = 1 ] || rc=1
    ;;
speed)
    g3_build
    prompt=${PROMPT:-$G1DIR/p8.prompt_ids}
    assay config mode=speed kv=$KV n_gen=${N_GEN:-128} prompt=$(basename "$prompt")
    : > "$OUT/speed.txt"
    m=
    for i in 1 2; do
        for arm in old new; do
            e=$ENGRAM; [ $arm = new ] && e=$INGOT
            (cd "$P" && ./tests/qwen4exp_g3 -l 2,2,2 -k "$KV" "$MODEL" "$e" bench "${N_GEN:-128}" \
                "$prompt" greedy) > "$OUT/speed_${arm}_$i.txt" 2>&1 || rc=1
            t=$(sed -n 's/.*greedy: \([0-9.]*\) tok\/s.*/\1/p' "$OUT/speed_${arm}_$i.txt" | head -1)
            echo "$arm run $i: ${t:-?} tok/s" >> "$OUT/speed.txt"
            m="$m ${arm}_tps_$i=${t:-0}"
        done
    done
    mean() { sed -n "s/^$1 run [0-9]*: \([0-9.]*\) tok\/s/\1/p" "$OUT/speed.txt" | awk '{s+=$1; n++} END {if (n) printf "%.3f", s/n}'; }
    echo "RESULT speed old $(mean old) new $(mean new) tok/s" >> "$OUT/speed.txt"
    assay metric step=0 old_tps=$(mean old) new_tps=$(mean new)$m
    ;;
prefill)
    g3_build
    prompt=${PROMPT:-$G1DIR/p8.prompt_ids}
    L=${PREFILL_LEN:-8192}
    assay config mode=prefill kv=$KV len=$L chunk=${CHUNK:-256} reps=${REPS:-2}
    : > "$OUT/prefill.txt"
    for run in old.1 new.1 old.2 new.2; do
        arm=${run%.*}
        e=$ENGRAM; [ $arm = new ] && e=$INGOT
        (cd "$P" && ./tests/qwen4exp_g3 -l 2,2,2 -k "$KV" "$MODEL" "$e" prefill "$L" "$prompt" \
            "${CHUNK:-256}" "${REPS:-2}") > "$OUT/prefill_$run.txt" 2>&1 || rc=1
        sed -n "s/^prefill rep \([0-9]*\) .*, \([0-9.]*\) tok\/s  logits_hash \([0-9a-f]*\).*/$arm \1 \2 \3/p" \
            "$OUT/prefill_$run.txt" >> "$OUT/prefill.txt"
    done
    mean() { awk -v a="$1" '$1 == a {s += $3; n++} END {if (n) printf "%.2f", s / n; else printf "0"}' "$OUT/prefill.txt"; }
    eq=$(awk '{h[$4] = 1; n++} END {k = 0; for (x in h) k++; print (n >= 8 && k == 1) ? 1 : 0}' "$OUT/prefill.txt")
    echo "RESULT prefill old $(mean old) new $(mean new) tok/s, hash_equal $eq" >> "$OUT/prefill.txt"
    assay metric step=0 old_tps=$(mean old) new_tps=$(mean new) hash_equal=$eq
    [ "$eq" = 1 ] || rc=1
    ;;
*)
    echo "unknown MODE $MODE" >&2
    exit 2
    ;;
esac
assay done status=$([ $rc -eq 0 ] && echo ok || echo fail)
touch "$OUT/ENGRAM_DONE"
exit $rc
