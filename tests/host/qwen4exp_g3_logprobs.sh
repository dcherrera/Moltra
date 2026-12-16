#!/bin/sh
# Qwen4 plan 6.1: the K80's per-position logprobs on a G1 prompt (G3 ref mode with G3_LOGPROBS), to set
# beside the CPU numdiff table: if the K80 matches the fp32 CPU session, the gap to llama.cpp is numerics.
# One scheduler job on a K80 machine (--k80 6, 2 stages x TP2 + 2 engram dies). Inputs: ROOT/Pantheon (this branch, git archive), ROOT/foundry,
# env MODEL ENGRAM G1DIR (p<k>.prompt_ids / p<k>.gen_ids), K (prompt numbers, e.g. "3 5 7 8", default 6),
# F (optional indexer-key arms, e.g. "0 1": one run per arm with -f <arm>, 0 = fp32 like the CPU reference,
# 1 = f16 like llama.cpp; unset = the runner's default, f16), P (optional prompt arms, e.g. "0 256": one run per arm
# with -p <arm>, 256 = batched prefill calls of 256 tokens, 0 = one-token steps; unset = steps).
# Results: ROOT/out_lp/p<K>.k80.tsv (gen, id1, logprob1, id2, logprob2, logprob at the reference id), ref.txt;
# with F, ROOT/out_lp/f<arm>/ per arm (ref.txt has each prompt's prompt and decode time: the arms' speed); with P,
# ROOT/out_lp/f<F arm>p<P arm>/ (F unset: f-).
# Argus Assay (tag one F/P arm per job): each run's "@assay metric step=<prompt tokens>" lines go to stdout, then
# "@assay done status=ok|fail". With CPU (a dir of the fp32 CPU tables p<k>.cpu.txt, and p<k>.cpu_f16.txt for the f16
# indexer arms) each prompt is also compared here (tests/qwen4exp_g3_compare, ROOT/out_lp/<arm>/p<k>.compare.txt):
# lp_max, lp_mean, flips (argmax differs) and over_tol (rows over 1e-4) at the same step.
# G3 amended rule (spec 6.9), long prompts: DUMP=1 with ONE prompt in K writes the K80's QSA selections and MoE routings to
# ROOT/out_lp/p<K>.k80.idx and .rt (QWEN4EXP_IDX_DUMP / QWEN4EXP_ROUTER_DUMP, rank 0), for the G5's "cpureplay" mode
# (tests/host/qwen4exp_numdiff_g5.sh) with the run's p<K>.k80.tsv as its K80 table. Off unless DUMP is set; one-token steps (P unset or 0).
# Usage (scheduler job, cwd ROOT): sh qwen4exp_g3_logprobs.sh [ROOT]
set -eu
ROOT=${1:-$(pwd)}
K=${K:-6}
OUT=$ROOT/out_lp
mkdir -p "$OUT"
if [ -n "${DUMP:-}" ]; then
    case $K in *[!0-9]*) echo "DUMP=1 needs exactly one prompt in K (got: $K)"; exit 2;; esac
    export QWEN4EXP_IDX_DUMP="$OUT/p$K.k80.idx" QWEN4EXP_ROUTER_DUMP="$OUT/p$K.k80.rt"
fi
rm -f "$OUT"/LP_DONE "$OUT"/LP_FAILED
trap 'rc=$?; [ -f "$OUT/LP_DONE" ] || { touch "$OUT/LP_FAILED"; echo "g3_logprobs FAILED (exit $rc)"; }' EXIT
make -C "$ROOT/Pantheon" USE_CUDA=1 FOUNDRY="$ROOT/foundry" -j2 tests/qwen4exp_g3 tests/qwen4exp_g3_compare > "$OUT/build.log" 2>&1
sha256sum "$ROOT/Pantheon/tests/qwen4exp_g3" > "$OUT/binary.sha256"
ALL=0   # any run's exit code, for "@assay done"
# assay <dir> <f arm>: the run's @assay lines, then with CPU each prompt's comparison against the CPU table
assay() {
    grep '^@assay ' "$1/ref.txt" || true
    [ -n "${CPU:-}" ] || return 0
    sfx=.cpu_f16
    [ "$2" = 0 ] && sfx=.cpu
    for k in $K; do
        [ -f "$CPU/p$k$sfx.txt" ] && [ -f "$1/p$k.k80.tsv" ] || continue
        n=$(tr -cs "0-9" "\n" < "$G1DIR/p$k.prompt_ids" | grep -c . || true)
        "$ROOT/Pantheon/tests/qwen4exp_g3_compare" "$CPU/p$k$sfx.txt" "$1/p$k.k80.tsv" > "$1/p$k.compare.txt" 2>&1 || true
        sed -n 's/^K80 vs fp32 CPU: argmax differs \([0-9]*\), |logprob| max \([^ ]*\) mean \([^,]*\), over tolerance \([0-9]*\).*/\1 \2 \3 \4/p' \
            "$1/p$k.compare.txt" | while read -r fl mx mn ov; do
            echo "@assay metric step=$n lp_max=$mx lp_mean=$mn flips=$fl over_tol=$ov"
        done
    done
}
if [ -n "${P:-}" ]; then
    for f in ${F:--}; do
        for p in $P; do
            D=$OUT/f${f}p$p
            mkdir -p "$D"
            fa=
            [ "$f" = - ] || fa="-f $f"
            rc=0
            G3_LOGPROBS="$D" "$ROOT/Pantheon/tests/qwen4exp_g3" -l 2,2,2 -c 8192 $fa -p "$p" "$MODEL" "$ENGRAM" ref "$G1DIR" $K > "$D/ref.txt" 2>&1 || rc=$?
            echo "exit $rc" >> "$D/ref.txt"
            [ $rc -eq 0 ] || ALL=$rc
            assay "$D" "$f"
        done
    done
elif [ -z "${F:-}" ]; then
    rc=0
    G3_LOGPROBS="$OUT" "$ROOT/Pantheon/tests/qwen4exp_g3" -l 2,2,2 -c 8192 "$MODEL" "$ENGRAM" ref "$G1DIR" $K > "$OUT/ref.txt" 2>&1 || rc=$?
    echo "exit $rc" >> "$OUT/ref.txt"
    [ $rc -eq 0 ] || ALL=$rc
    assay "$OUT" -
else
    for f in $F; do
        D=$OUT/f$f
        mkdir -p "$D"
        rc=0
        G3_LOGPROBS="$D" "$ROOT/Pantheon/tests/qwen4exp_g3" -l 2,2,2 -c 8192 -f "$f" "$MODEL" "$ENGRAM" ref "$G1DIR" $K > "$D/ref.txt" 2>&1 || rc=$?
        echo "exit $rc" >> "$D/ref.txt"
        [ $rc -eq 0 ] || ALL=$rc
        assay "$D" "$f"
    done
fi
if [ $ALL -eq 0 ]; then echo "@assay done status=ok"; else echo "@assay done status=fail reason=exit_$ALL"; fi
touch "$OUT/LP_DONE"
