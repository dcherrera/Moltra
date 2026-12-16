#!/bin/sh
# Qwen4 f16 / Q8_0 / Q4 (+ fp16 sink / window shadow) KV caches on the K80. One scheduler job on six dies of three whole boards
# (--k80 6 --whole-board; the lease seen as dies 0..5 unless DIES says otherwise). The script never
# sets CUDA_VISIBLE_DEVICES: the scheduler's lease is the device list (foundry's gates use device 0
# of it; qwen4exp_g3 -l 2,2,2 uses 0..5).
# Inputs: ROOT/Pantheon (this branch) and ROOT/foundry (the branch with the f16 / Q8_0 / Q4 kernels),
# both from git archive; the PTX is regenerated here from ROOT/foundry/cuda_kernels (nvcc 11.4).
#   MODE=g2: regenerate the PTX (the header and per-module md5s go to OUT), then foundry's QSA
#     gates test_qsa_decode / test_qsa_prefill (f16 / Q8_0 / Q4 cache bytes vs the host, attention
#     vs the reference) and Pantheon's tiny K80 gates test_qwen4exp_prefill_cuda (incl. the f16 /
#     Q8_0 / Q4 arms: K80 vs the CPU reference with the same KV type, layouts bit-identical) and
#     test_qwen4exp_forward_cuda (the fp32 path unchanged).
#   MODE=red: per foundry mutation (FC_QSA_RED_KV16_TRUNC, FC_QSA_RED_KV8_BLOCK,
#     FC_KV_RED_Q8_UNSIGNED, FC_QSA_RED_NO_SHADOW) the QSA PTX rebuilt with it and the three QSA gates run: each
#     mutation must fail at least one (all reported); the clean PTX is restored after. Then
#     tests/host/qwen4exp_prefill_cuda_red.sh arms kv8_append_short / q4_append_short (a Q8_0 / Q4
#     pass appends one row too few): the tiny gate's boundary-flip rule must not explain them.
#   MODE=g1: the real model on the G1 prompts (G1DIR, p<k>.prompt_ids / gen_ids), teacher-forced:
#     qwen4exp_g3 ref per KV type (KVS, default "fp32 f16 q8 q4"; fp32 first) with log-probs, then
#     qwen4exp_kv_compare of each type against fp32 per prompt (ids, near-tie flips, |lp| max /
#     mean / over 1e-4) and, when CPU_DIR holds p<k>.cpu.txt (qwen4exp_numdiff), qwen4exp_g3_compare
#     of each type against the fp32 CPU reference. PROMPTS (default "1 2 3 4 5 6 7 8").
#   MODE=fit: qwen4exp_kv_long over the KV types of KVS in order (fp32 first; references kept in
#     OUT/refs across jobs): per type the largest
#     cap the dies hold ("FIT kv=.. max_cap=.."), the device copy loaded at that cap, prefill and
#     decode tok/s at each length of LENS (default 8192,32768,131072) that fits, and per length the
#     drift against the most precise type that ran it ("DRIFT kv=.. L=.. ref=..": ids, near-tie
#     flips, |lp| max / mean / over 1e-4, teacher-forced on the reference's N_GEN greedy ids),
#     per-die MiB at full capacity. LONG=1 sets LENS to 8192,32768,131072,262144,524288,786432
#     (past fp32's ~150k the reference is f16, then q8): many hours at today's prefill rate.
#     PROMPT (default $G1DIR/p8.prompt_ids, repeated to each length); CHUNK 256, N_GEN 32.
# TAG (g1): suffix of the output names (g1_<kv><TAG>), for a variant of one format, e.g. Q4 with
#   QWEN35_KV_Q4_SINK / QWEN35_KV_Q4_WIN changed (the q4 split then uses those).
# env MODEL ENGRAM (trunk and engram GGUFs) for g1 / fit.
# Assay (experiment qwen4-kv, one arm per job): g1 and fit take ONE format per job (KVS=fp32 first:
# later formats compare against its saved log-probs / references in OUT), so each job is one arm
# (fp32 the baseline). stdout carries only "@assay config / metric / done" lines:
#   g1   step = prompt length: lp_max / lp_mean / flips / over_tol vs the fp32 CPU tables (p3 p5 p7
#        p8), kv_lp_max / kv_lp_mean / kv_flips / kv_near_tie / kv_over_tol vs fp32 KV on the K80;
#        q4 also kv_shadow_lp_max / kv_body_lp_max (rows before / from query position sink + win);
#   fit  step = context length: prefill_tps, decode_tps, kv_* drift vs the reference; step 0:
#        max_cap, loaded_cap, die_mib_max;
#   g2   step 0: qsa_decode_fail, qsa_prefill_pass, tiny_fail, forward_pass;  red  step 0: caught.
# Results: ROOT/out_kv/{build.log,<mode>[_<kv>].txt,...,KV_DONE|KV_FAILED}; every txt ends
# "RESULT ...".
# Usage (scheduler job, cwd ROOT): MODE=g2|red|g1|fit sh qwen4exp_kv_k80.sh [ROOT]
set -eu
ROOT=${1:-$(pwd)}
MODE=${MODE:-g2}
OUT=$ROOT/out_kv
DIES=${DIES:-0,1,2,3,4,5}
P=$ROOT/Pantheon
F=$ROOT/foundry
KVS=${KVS:-fp32 f16 q8 q4 q8w}
mkdir -p "$OUT"
rm -f "$OUT"/KV_DONE "$OUT"/KV_FAILED
trap 'rc=$?; [ -f "$OUT/KV_DONE" ] || { touch "$OUT/KV_FAILED"; echo "qwen4exp_kv_k80 $MODE FAILED (exit $rc)"; }' EXIT
echo "start $(date -u +%FT%TZ) MODE=$MODE CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}" > "$OUT/$MODE.env"

ptx() {   # ptx [nvcc extra flags]: the QSA modules (and every stale one) into cuda/fc_cuda_ptx.h
    rm -f "$F"/cuda_kernels/qsa_decode.ptx "$F"/cuda_kernels/qsa_prefill.ptx
    make -C "$F/cuda_kernels" NVCCFLAGS_EXTRA="${1:-}" >> "$OUT/build.log" 2>&1
}

foundry_gates() {   # foundry_gates <log prefix>: 0 when both pass
    rm -f "$F"/cuda/tests/test_qsa_decode "$F"/cuda/tests/test_qsa_prefill
    make -C "$F" USE_CUDA=1 cuda/tests/test_qsa_decode cuda/tests/test_qsa_prefill >> "$OUT/build.log" 2>&1
    r=0
    (cd "$F" && ./cuda/tests/test_qsa_decode) > "$OUT/$1_qsa_decode.txt" 2>&1 || r=1
    (cd "$F" && ./cuda/tests/test_qsa_prefill) > "$OUT/$1_qsa_prefill.txt" 2>&1 || r=1
    return $r
}

pantheon_tiny() {   # pantheon_tiny <log prefix>: 0 when the tiny K80 gates pass
    rm -f "$P"/tests/test_qwen4exp_prefill_cuda "$P"/tests/test_qwen4exp_forward_cuda
    find "$P/build" -name 'fc_cuda*.o' -exec rm -f {} + 2>/dev/null || true   # the new PTX header
    make -C "$P" USE_CUDA=1 FOUNDRY="$F" -j2 tests/test_qwen4exp_prefill_cuda tests/test_qwen4exp_forward_cuda \
        >> "$OUT/build.log" 2>&1
    r=0
    (cd "$P" && QWEN4EXP_G3_DEVICES="$DIES" ./tests/test_qwen4exp_prefill_cuda) > "$OUT/$1_prefill_cuda.txt" 2>&1 || r=1
    (cd "$P" && QWEN4EXP_G3_DEVICES="$DIES" ./tests/test_qwen4exp_forward_cuda) > "$OUT/$1_forward_cuda.txt" 2>&1 || r=1
    return $r
}

assay() { echo "@assay $*"; }
num() { sed -n "s/.*$1[= ]\([-0-9.e+]*\).*/\1/p" | head -1; }   # num <key> < text: its value

rc=0
case "$MODE" in
g2)
    assay config mode=g2 kv=all
    : > "$OUT/build.log"
    ptx
    cp "$F/cuda/fc_cuda_ptx.h" "$OUT/fc_cuda_ptx.h"
    md5sum "$F/cuda/fc_cuda_ptx.h" "$F"/cuda_kernels/*.ptx > "$OUT/ptx.md5"
    for k in qsa_decode qsa_prefill; do   # registers / stack / spills of the new kernels
        /usr/local/cuda-11.4/bin/ptxas -arch=sm_37 -v "$F/cuda_kernels/$k.ptx" -o /dev/null \
            > "$OUT/ptxas_$k.txt" 2>&1 || true
    done
    g=PASS
    foundry_gates g2 || g=FAIL
    pantheon_tiny g2 || g=FAIL
    { tail -n 2 "$OUT/g2_qsa_decode.txt"; tail -n 1 "$OUT/g2_qsa_prefill.txt"
      tail -n 3 "$OUT/g2_prefill_cuda.txt"; tail -n 2 "$OUT/g2_forward_cuda.txt"
      echo "RESULT $g"; } > "$OUT/g2.txt"
    dfail=$(sed -n 's/^[A-Z]*: \([0-9]*\) failing check.*/\1/p' "$OUT/g2_qsa_decode.txt" | tail -n 1)
    pp=0; grep -q 'RESULT gate=PASS red=FAIL' "$OUT/g2_qsa_prefill.txt" && pp=1
    tfail=$(grep -o '([0-9]* failing checks)' "$OUT/g2_prefill_cuda.txt" | tr -dc '0-9')
    fp=0; grep -q 'test_qwen4exp_forward_cuda: PASS' "$OUT/g2_forward_cuda.txt" && fp=1
    assay metric step=0 qsa_decode_fail=${dfail:-99} qsa_prefill_pass=$pp tiny_fail=${tfail:-99} forward_pass=$fp
    [ "$g" = PASS ] || rc=1
    ;;
red)
    assay config mode=red kv=all
    : > "$OUT/build.log"
    : > "$OUT/red.txt"
    all=PASS caught_n=0
    for flag in FC_QSA_RED_KV16_TRUNC FC_QSA_RED_KV8_BLOCK FC_KV_RED_Q8_UNSIGNED FC_QSA_RED_NO_SHADOW; do
        ptx "-D$flag"
        d=pass p=pass t=pass
        foundry_gates "red_$flag" || true
        grep -q '^PASS' "$OUT/red_${flag}_qsa_decode.txt" || d=FAIL
        grep -q 'RESULT gate=PASS' "$OUT/red_${flag}_qsa_prefill.txt" || p=FAIL
        pantheon_tiny "red_$flag" || t=FAIL
        caught=no
        [ "$d$p$t" = passpasspass ] || { caught=yes; caught_n=$((caught_n + 1)); }
        echo "$flag: test_qsa_decode $d, test_qsa_prefill $p, tiny K80 gates $t -> caught $caught" >> "$OUT/red.txt"
        [ $caught = yes ] || all=FAIL
    done
    ptx   # the clean PTX back
    cmp -s "$F/cuda/fc_cuda_ptx.h" "$OUT/fc_cuda_ptx.h" 2>/dev/null && echo "clean PTX restored (= g2's)" >> "$OUT/red.txt"
    (cd "$P" && QWEN4EXP_G3_DEVICES="$DIES" ONLY="kv8_append_short q4_append_short q8w_append_short" \
        bash tests/host/qwen4exp_prefill_cuda_red.sh "$F") > "$OUT/red_pantheon.txt" 2>&1 || all=FAIL
    grep -E '^(green|kv8_append_short|q4_append_short|q8w_append_short):' "$OUT/red_pantheon.txt" >> "$OUT/red.txt" || all=FAIL
    caught_n=$((caught_n + $(grep -cE '^(kv8_append_short|q4_append_short|q8w_append_short): .*expected FAIL\) OK' "$OUT/red_pantheon.txt" || true)))
    echo "RESULT red $all (every mutation caught)" >> "$OUT/red.txt"
    assay metric step=0 mutations=7 caught=$caught_n
    [ "$all" = PASS ] || rc=1
    ;;
g1)
    make -C "$P" USE_CUDA=1 FOUNDRY="$F" -j2 tests/qwen4exp_g3 tests/qwen4exp_kv_compare tests/qwen4exp_g3_compare \
        > "$OUT/build.log" 2>&1
    sha256sum "$P/tests/qwen4exp_g3" > "$OUT/g1_binary.sha256"
    for kv in $KVS; do
        assay config mode=g1 kv=$kv${TAG:-} prompts="${PROMPTS:-1 2 3 4 5 6 7 8}"
        log=$OUT/g1_$kv${TAG:-}.txt
        mkdir -p "$OUT/g1_$kv${TAG:-}"
        (cd "$P" && G3_LOGPROBS="$OUT/g1_$kv${TAG:-}" ./tests/qwen4exp_g3 -l 2,2,2 -k "$kv" \
            "$MODEL" "$ENGRAM" ref "$G1DIR" ${PROMPTS:-1 2 3 4 5 6 7 8}) > "$log" 2>&1 || rc=1
        ok=PASS
        for k in ${PROMPTS:-1 2 3 4 5 6 7 8}; do
            [ -f "$OUT/g1_$kv${TAG:-}/p$k.k80.tsv" ] || continue
            len=$(sed -n "s/^p$k  *prompt \([0-9]*\).*/\1/p" "$log" | head -1)
            m=
            if [ "$kv" != fp32 ] && [ -f "$OUT/g1_fp32/p$k.k80.tsv" ]; then
                split=   # Q4: rows reading only the fp16 shadow vs rows reading the body
                case $kv in q4|q8w) [ -n "$len" ] ;; *) false ;; esac && \
                    split="$len $(( ${QWEN35_KV_Q4_SINK:-4} + ${QWEN35_KV_Q4_WIN:-128} ))"
                "$P/tests/qwen4exp_kv_compare" "$OUT/g1_fp32/p$k.k80.tsv" "$OUT/g1_$kv${TAG:-}/p$k.k80.tsv" \
                    "p$k $kv${TAG:-}-vs-fp32" $split > "$OUT/kvcmp.tmp" 2>&1 || ok=FAIL
                cat "$OUT/kvcmp.tmp" >> "$log"
                st=$(grep '^KVSTAT' "$OUT/kvcmp.tmp" | sed 's/^KVSTAT //; s/\([a-z_]*\)=/kv_\1=/g')
                m="$m $st"
                sp=$(grep '^KVSPLIT' "$OUT/kvcmp.tmp" || true)
                [ -n "$sp" ] && m="$m kv_shadow_lp_max=$(echo "$sp" | sed -n 's/.*shadow-only rows [0-9]* |lp| max \([-0-9.e+]*\).*/\1/p')" \
                    && m="$m kv_body_lp_max=$(echo "$sp" | sed -n 's/.*body rows [0-9]* |lp| max \([-0-9.e+]*\).*/\1/p')"
            fi
            if [ -n "${CPU_DIR:-}" ] && [ -f "$CPU_DIR/p$k.cpu.txt" ]; then
                echo "p$k $kv vs the fp32 CPU reference:" >> "$log"
                top2=; [ -f "$CPU_DIR/p$k.top2.tsv" ] && top2=$CPU_DIR/p$k.top2.tsv
                "$P/tests/qwen4exp_g3_compare" "$CPU_DIR/p$k.cpu.txt" "$OUT/g1_$kv${TAG:-}/p$k.k80.tsv" $top2 \
                    > "$OUT/g3cmp.tmp" 2>&1 || true
                cat "$OUT/g3cmp.tmp" >> "$log"
                l=$(grep 'K80 vs fp32 CPU' "$OUT/g3cmp.tmp")
                m="$m lp_max=$(echo "$l" | num max) lp_mean=$(echo "$l" | num mean)"
                m="$m flips=$(echo "$l" | num differs) over_tol=$(echo "$l" | num tolerance)"
            fi
            [ -n "$m" ] && assay metric step=${len:-$k} prompt=$k$m
        done
        echo "RESULT g1 $kv $ok (vs fp32 KV: ids identical, |lp| <= 1e-4)" >> "$log"
    done
    ;;
fit)
    make -C "$P" USE_CUDA=1 FOUNDRY="$F" -j2 tests/qwen4exp_kv_long > "$OUT/build.log" 2>&1
    sha256sum "$P/tests/qwen4exp_kv_long" > "$OUT/fit_binary.sha256"
    if [ -z "${PROMPT:-}" ]; then
        PROMPT=$G1DIR/p8.prompt_ids
    fi
    lens=${LENS:-8192,32768,131072}
    [ "${LONG:-0}" = 1 ] && lens=${LENS:-8192,32768,131072,262144,524288,786432}
    kvs=$(echo $KVS | tr ' ' ',')
    tag=$(echo $KVS | tr ' ' '_')
    mkdir -p "$OUT/refs"
    assay config mode=fit kv=$kvs lens=$lens n_gen=${N_GEN:-32} chunk=${CHUNK:-256}
    echo "prompt $PROMPT lens $lens kvs $kvs" > "$OUT/fit_$tag.txt"
    REF_DIR="$OUT/refs" "$P/tests/qwen4exp_kv_long" "$MODEL" "$ENGRAM" "$PROMPT" "$lens" "${N_GEN:-32}" \
        "$DIES" "$kvs" "${CHUNK:-256}" >> "$OUT/fit_$tag.txt" 2>&1 || rc=1
    grep '^@assay ' "$OUT/fit_$tag.txt" || true
    ;;
*)
    echo "unknown MODE $MODE" >&2
    exit 2
    ;;
esac
assay done status=$([ $rc -eq 0 ] && echo ok || echo fail)
touch "$OUT/KV_DONE"
exit $rc
