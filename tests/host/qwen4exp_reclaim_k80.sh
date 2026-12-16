#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# Qwen4 trunk-die memory reclaim on the K80: Q8_0 hyper-connection mixers (foundry's Q8_0 HC
# kernels instead of the F32 widening), Q8_0 experts in the 272-B half-scale super-block
# (foundry's moe_q80h module instead of the 288-B one) and the token embedding + lm_head on
# the engram dies.
# Both give the same bits as before; what changes is each trunk die's free memory, so the
# largest KV cap. One scheduler job on six dies of three whole boards (--k80 6 --whole-board;
# the lease seen as dies 0..5 unless DIES says otherwise). The script never sets
# CUDA_VISIBLE_DEVICES.
# Inputs: ROOT/Pantheon (this branch) and ROOT/foundry (the branch with the Q8_0 HC kernels),
# both from git archive; the PTX is regenerated here (nvcc 11.4).
#   MODE=g2: regenerate the PTX (header + md5s + hyper_conn / moe_q80h ptxas to OUT); foundry's
#     test_hyper_conn (Q8_0 mixers vs the reference and bit for bit vs their F32 widening,
#     decode and batched; timing per weight type) three times: default, FC_HC_BATCH_MIN_N=2 (every
#     batch through the large-batch HC kernels) and =0 (none: the old kernels' timing),
#     test_moe_q80h (272-B experts = 288-B bit for bit on every grouped call; decode timing of
#     both) and Pantheon's tiny K80 gates test_qwen4exp_forward_cuda (layouts with the embedding + lm_head on the engram dies and on
#     the trunk: bit-identical to one die) and test_qwen4exp_prefill_cuda.
#   MODE=red: the PTX with FC_HC_RED=4 (Q8_0 HC chunks read with the row's first scale) and with
#     FC_HC_RED=5 (large-batch kernels: two FMAs swapped) must each fail test_hyper_conn, with
#     FC_Q80H_RED (272-B scales one slot off) test_moe_q80h; the clean PTX restored; Pantheon's red arms side_rank1 and side_vocab
#     (tests/host/qwen4exp_forward_cuda_red.sh) must fail the tiny gate.
#   MODE=g3eq: the real model on the G1 prompts (G1DIR, PROMPTS default "1 2 3 4 5 6 7 8"),
#     teacher-forced with qwen4exp_g3 ref, twice: OLD = -H 1 -W 1 -E 1 -B 1 and FC_HC_BATCH_MIN_N=0
#     (embedding + lm_head on the trunk, HC widened to F32 on the 8 / 4-token batch kernels, 288-B
#     experts, a cuBLAS handle per die: the load before this branch) and NEW = the defaults. Every
#     prompt's logits hash must be equal (G3 equality); per-die memory lines of both loads.
#   MODE=speed: decode tok/s, OLD and NEW alternated (OLD NEW OLD NEW), qwen4exp_g3 bench
#     N_GEN (default 128) greedy tokens after PROMPT (default $G1DIR/p8.prompt_ids).
#   MODE=prefill: chunked prefill tok/s (qwen4exp_g3 prefill, PREFILL_LEN default 8192, CHUNK 256,
#     REPS 2 per load) in the order OLD NEW NEWH HCW OLD NEW NEWH (NEWH = NEW + -H 1: 288-B experts;
#     HCW = NEW + -W 1: HC widened to F32 on the large-batch kernels); every last-row logits hash
#     must be equal. (j-0957 split the rest: side mode and the cuBLAS handle cost nothing.)
#   MODE=fit: qwen4exp_kv_long per KV type of KVS (default "q8 q8w q4 f16 fp32"), one load per
#     type at its largest cap, LENS (default 8192): the new max cap per format, the per-die
#     memory ledger lines, prefill / decode tok/s at each length.
# env MODEL ENGRAM (trunk and engram GGUFs), G1DIR, KV (g3eq / speed KV type, default fp32).
# Assay (experiment qwen4-1m-reclaim): stdout carries only "@assay config / metric / done":
#   g2  step 0: hc_fail (all three runs), q80h_pass, forward_pass, prefill_pass;  red  step 0: caught (of 5);
#   g3eq  step 0: prompts, hash_equal, old_ms_token, new_ms_token;
#   speed step 0: old_tps, new_tps (means), old_tps_1 .. new_tps_2;
#   prefill step 0: old_tps, new_tps, newh_tps, hcw_tps (means), hash_equal;
#   fit   from qwen4exp_kv_long (step 0: max_cap, loaded_cap, die_mib_max; per length tok/s).
# Results: ROOT/out_reclaim/{build.log,<mode>*.txt,...,RECLAIM_DONE|RECLAIM_FAILED}.
# Usage (scheduler job, cwd ROOT): MODE=g2|red|g3eq|speed|prefill|fit sh qwen4exp_reclaim_k80.sh [ROOT]
set -eu
ROOT=${1:-$(pwd)}
MODE=${MODE:-g2}
OUT=$ROOT/out_reclaim
DIES=${DIES:-0,1,2,3,4,5}
P=$ROOT/Pantheon
F=$ROOT/foundry
KV=${KV:-fp32}
OLDENV=FC_HC_BATCH_MIN_N=0   # the OLD arms: foundry's 8 / 4-token HC batch kernels at every n
mkdir -p "$OUT"
rm -f "$OUT"/RECLAIM_DONE "$OUT"/RECLAIM_FAILED
trap 'rc=$?; [ -f "$OUT/RECLAIM_DONE" ] || { touch "$OUT/RECLAIM_FAILED"; echo "qwen4exp_reclaim_k80 $MODE FAILED (exit $rc)"; }' EXIT
echo "start $(date -u +%FT%TZ) MODE=$MODE CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}" > "$OUT/$MODE.env"

ptx() {   # ptx [nvcc extra flags]: every module into cuda/fc_cuda_ptx.h (the changed ones rebuilt)
    rm -f "$F"/cuda_kernels/hyper_conn.ptx "$F"/cuda_kernels/moe_expert_group.ptx "$F"/cuda_kernels/moe_q80h.ptx
    make -C "$F/cuda_kernels" NVCCFLAGS_EXTRA="${1:-}" >> "$OUT/build.log" 2>&1
}

q80h_gate() {   # q80h_gate <log>: 0 when test_moe_q80h passes
    rm -f "$F"/cuda/tests/test_moe_q80h
    make -C "$F" USE_CUDA=1 cuda/tests/test_moe_q80h >> "$OUT/build.log" 2>&1
    (cd "$F" && ./cuda/tests/test_moe_q80h) > "$1" 2>&1
}

hc_gate() {   # hc_gate <log> [FC_HC_BATCH_MIN_N]: 0 when test_hyper_conn passes
    rm -f "$F"/cuda/tests/test_hyper_conn
    make -C "$F" USE_CUDA=1 cuda/tests/test_hyper_conn >> "$OUT/build.log" 2>&1
    if [ -n "${2:-}" ]; then (cd "$F" && FC_HC_BATCH_MIN_N=$2 ./cuda/tests/test_hyper_conn) > "$1" 2>&1
    else (cd "$F" && ./cuda/tests/test_hyper_conn) > "$1" 2>&1; fi
}

pantheon_tiny() {   # pantheon_tiny <log prefix>: 0 when the tiny K80 gates pass
    rm -f "$P"/tests/test_qwen4exp_prefill_cuda "$P"/tests/test_qwen4exp_forward_cuda
    find "$P/build" -name 'fc_cuda*.o' -exec rm -f {} + 2>/dev/null || true   # the new PTX header
    make -C "$P" USE_CUDA=1 FOUNDRY="$F" -j2 tests/test_qwen4exp_prefill_cuda tests/test_qwen4exp_forward_cuda \
        >> "$OUT/build.log" 2>&1
    r=0
    (cd "$P" && QWEN4EXP_G3_DEVICES="$DIES" ./tests/test_qwen4exp_forward_cuda) > "$OUT/$1_forward_cuda.txt" 2>&1 || r=1
    (cd "$P" && QWEN4EXP_G3_DEVICES="$DIES" ./tests/test_qwen4exp_prefill_cuda) > "$OUT/$1_prefill_cuda.txt" 2>&1 || r=1
    return $r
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
    for k in hyper_conn moe_q80h moe_expert_group; do
        /usr/local/cuda-11.4/bin/ptxas -arch=sm_37 -v "$F/cuda_kernels/$k.ptx" -o /dev/null \
            > "$OUT/ptxas_$k.txt" 2>&1 || true
    done
    g=PASS
    hc_gate "$OUT/g2_hyper_conn.txt" || g=FAIL
    hc_gate "$OUT/g2_hyper_conn_all.txt" 2 || g=FAIL
    hc_gate "$OUT/g2_hyper_conn_old.txt" 0 || g=FAIL
    q80h_gate "$OUT/g2_moe_q80h.txt" || g=FAIL
    pantheon_tiny g2 || g=FAIL
    hfail=0
    for h in "" _all _old; do
        f=$(grep -o '[0-9]* failed' "$OUT/g2_hyper_conn$h.txt" | tail -n 1 | tr -dc '0-9')
        hfail=$((hfail + ${f:-99}))
    done
    fp=0; grep -q 'test_qwen4exp_forward_cuda: PASS' "$OUT/g2_forward_cuda.txt" && fp=1
    pp=0; grep -q 'test_qwen4exp_prefill_cuda: PASS' "$OUT/g2_prefill_cuda.txt" && pp=1
    qp=0; grep -q 'test_moe_q80h: PASS' "$OUT/g2_moe_q80h.txt" && qp=1
    { grep -E 'timing|bit-identical|DIFFERENT|q80|differs' "$OUT/g2_hyper_conn.txt" || true; tail -n 3 "$OUT/g2_hyper_conn.txt"
      echo "FC_HC_BATCH_MIN_N=2:"; grep -E 'differs|DIFFERENT' "$OUT/g2_hyper_conn_all.txt" || true; tail -n 3 "$OUT/g2_hyper_conn_all.txt"
      echo "FC_HC_BATCH_MIN_N=0 (old kernels):"; grep -E 'timing' "$OUT/g2_hyper_conn_old.txt" || true; tail -n 3 "$OUT/g2_hyper_conn_old.txt"
      grep -E 'timing|bit-identical|DIFFERENT|FAILED' "$OUT/g2_moe_q80h.txt" || true; tail -n 1 "$OUT/g2_moe_q80h.txt"
      grep -E 'engram|bit-identical|DIFFERS' "$OUT/g2_forward_cuda.txt" || true; tail -n 2 "$OUT/g2_forward_cuda.txt"
      tail -n 3 "$OUT/g2_prefill_cuda.txt"; echo "RESULT $g"; } > "$OUT/g2.txt"
    assay metric step=0 hc_fail=$hfail q80h_pass=$qp forward_pass=$fp prefill_pass=$pp
    [ "$g" = PASS ] || rc=1
    ;;
red)
    assay config mode=red
    : > "$OUT/build.log"
    : > "$OUT/red.txt"
    caught=0
    ptx "-DFC_HC_RED=4"
    if hc_gate "$OUT/red_hc4.txt"; then echo "FC_HC_RED=4: test_hyper_conn PASSED: not caught" >> "$OUT/red.txt"
    else echo "FC_HC_RED=4: test_hyper_conn FAILED: caught" >> "$OUT/red.txt"; caught=$((caught + 1)); fi
    ptx "-DFC_HC_RED=5"
    if hc_gate "$OUT/red_hc5.txt"; then echo "FC_HC_RED=5: test_hyper_conn PASSED: not caught" >> "$OUT/red.txt"
    else echo "FC_HC_RED=5: test_hyper_conn FAILED: caught" >> "$OUT/red.txt"; caught=$((caught + 1)); fi
    ptx "-DFC_Q80H_RED"
    if q80h_gate "$OUT/red_q80h.txt"; then echo "FC_Q80H_RED: test_moe_q80h PASSED: not caught" >> "$OUT/red.txt"
    else echo "FC_Q80H_RED: test_moe_q80h FAILED: caught" >> "$OUT/red.txt"; caught=$((caught + 1)); fi
    ptx   # the clean PTX back
    (cd "$P" && QWEN4EXP_G3_DEVICES="$DIES" ONLY="side_rank1 side_vocab" \
        bash tests/host/qwen4exp_forward_cuda_red.sh "$F") > "$OUT/red_pantheon.txt" 2>&1 || true
    grep -E '^(green|side_rank1|side_vocab):' "$OUT/red_pantheon.txt" >> "$OUT/red.txt" || true
    caught=$((caught + $(grep -cE '^side_(rank1|vocab): .*expected FAIL\) OK' "$OUT/red_pantheon.txt" || true)))
    grep -qE '^green: .*expected PASS\) OK' "$OUT/red_pantheon.txt" || caught=0
    all=PASS; [ $caught -eq 5 ] || { all=FAIL; rc=1; }
    echo "RESULT red $all ($caught of 5 mutations caught)" >> "$OUT/red.txt"
    assay metric step=0 mutations=5 caught=$caught
    ;;
g3eq)
    g3_build
    prompts=${PROMPTS:-1 2 3 4 5 6 7 8}
    assay config mode=g3eq kv=$KV prompts="$prompts"
    (cd "$P" && env $OLDENV ./tests/qwen4exp_g3 -l 2,2,2 -k "$KV" -H 1 -W 1 -E 1 -B 1 "$MODEL" "$ENGRAM" ref "$G1DIR" $prompts) \
        > "$OUT/g3eq_old.txt" 2>&1 || rc=1
    (cd "$P" && ./tests/qwen4exp_g3 -l 2,2,2 -k "$KV" "$MODEL" "$ENGRAM" ref "$G1DIR" $prompts) \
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
            fl=; ev=; [ $arm = old ] && { fl="-H 1 -W 1 -E 1 -B 1"; ev=$OLDENV; }
            (cd "$P" && env $ev ./tests/qwen4exp_g3 -l 2,2,2 -k "$KV" $fl "$MODEL" "$ENGRAM" bench "${N_GEN:-128}" \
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
    for run in old.1 new.1 newh.1 hcw.1 old.2 new.2 newh.2; do
        arm=${run%.*}
        ev=
        case $arm in
        old) fl="-H 1 -W 1 -E 1 -B 1"; ev=$OLDENV ;; newh) fl="-H 1" ;; hcw) fl="-W 1" ;; *) fl= ;;
        esac
        (cd "$P" && env $ev ./tests/qwen4exp_g3 -l 2,2,2 -k "$KV" $fl "$MODEL" "$ENGRAM" prefill "$L" "$prompt" \
            "${CHUNK:-256}" "${REPS:-2}") > "$OUT/prefill_$run.txt" 2>&1 || rc=1
        sed -n "s/^prefill rep \([0-9]*\) .*, \([0-9.]*\) tok\/s  logits_hash \([0-9a-f]*\).*/$arm \1 \2 \3/p" \
            "$OUT/prefill_$run.txt" >> "$OUT/prefill.txt"
    done
    mean() { awk -v a="$1" '$1 == a {s += $3; n++} END {if (n) printf "%.2f", s / n; else printf "0"}' "$OUT/prefill.txt"; }
    eq=$(awk '{h[$4] = 1; n++} END {k = 0; for (x in h) k++; print (n >= 14 && k == 1) ? 1 : 0}' "$OUT/prefill.txt")
    echo "RESULT prefill old $(mean old) new $(mean new) newh $(mean newh) hcw $(mean hcw) tok/s," \
        "hash_equal $eq" >> "$OUT/prefill.txt"
    assay metric step=0 old_tps=$(mean old) new_tps=$(mean new) newh_tps=$(mean newh) hcw_tps=$(mean hcw) \
        hash_equal=$eq
    [ "$eq" = 1 ] || rc=1
    ;;
fit)
    fresh tests/qwen4exp_kv_long
    make -C "$P" USE_CUDA=1 FOUNDRY="$F" -j2 tests/qwen4exp_kv_long >> "$OUT/build.log" 2>&1
    sha256sum "$P/tests/qwen4exp_kv_long" > "$OUT/fit_binary.sha256"
    prompt=${PROMPT:-$G1DIR/p8.prompt_ids}
    lens=${LENS:-8192}
    for kv in ${KVS:-q8 q8w q4 f16 fp32}; do
        assay config mode=fit kv=$kv lens=$lens n_gen=${N_GEN:-32}
        mkdir -p "$OUT/refs_$kv"
        REF_DIR="$OUT/refs_$kv" "$P/tests/qwen4exp_kv_long" "$MODEL" "$ENGRAM" "$prompt" "$lens" "${N_GEN:-32}" \
            "$DIES" "$kv" "${CHUNK:-256}" > "$OUT/fit_$kv.txt" 2>&1 || rc=1
        grep '^@assay ' "$OUT/fit_$kv.txt" || true
    done
    ;;
*)
    echo "unknown MODE $MODE" >&2
    exit 2
    ;;
esac
assay done status=$([ $rc -eq 0 ] && echo ok || echo fail)
touch "$OUT/RECLAIM_DONE"
exit $rc
