#!/bin/sh
# Qwen4 plan 6.1 follow-up on the G5 (CPU only): why the K80 differs from llama.cpp on the real model.
#   nan    the fp32 CPU session on the short 8-token prompt, built as G3's CPU reference is (fast-math) and
#          without it: finite logits and residuals at every layer, or the first non-finite position / layer
#   asan   the AddressSanitizer build of the tool on the same prompt (oracle crash on the real file)
#   cpu    the fp32 CPU table of G1 prompts k... (args: cpu ROOT -- k ...), one file per prompt
#   cpureplay the G3 amended rule (spec 6.9) on a long prompt: the CPU replays the K80's QSA selections and MoE
#          routings (O/in/p<k>.k80.idx and .rt from the K80 job's QWEN4EXP_IDX_DUMP / QWEN4EXP_ROUTER_DUMP) and
#          dumps its own choices; (a) the replay table must match O/in/p<k>.k80_f<ARM>.tsv to 1e-4 with ids
#          identical, (b) every choice that differs must be a near tie (tools -b 2). ARM=0 (default) is the fp32
#          indexer; ARM=1 adds -I (f16 keys, the K80 default). Prints G3 RULE PASS|FAIL and @assay metric lines.
#   cpuf16 the same with f16 indexer keys (-I, the K80 runner's idx_f16 = 1): p<k>.cpu_f16.txt
#   diff   tests/qwen4exp_numdiff on G1 t6 prompts <k...>: fp32 and ggml-rounding sessions against llama.cpp's
#          logprobs per gen position and per-layer residual difference fp32 vs ggml (-g = the K80's first divergence)
# Inputs: ROOT/oracle/pantheon/numdiff/in/pantheon.tar (git archive of qwen4-verify-g3), ROOT/oracle/pantheon/in/foundry.tar.
# Results: ROOT/oracle/pantheon/numdiff/<mode>/ (out.txt, build.txt, NUM_DONE / NUM_FAILED).
# Usage (scheduler job): sh qwen4exp_numdiff_g5.sh <nan|asan|plain|asanall|asan6|cpu|cpureplay|cpuf16|diff> [ROOT] [-- k:g ...]   e.g. diff ROOT -- 6:26 3:50
set -eu
MODE=$1
ROOT=${2:-/data/g5store/models/qwen4-35b-a3b}
[ $# -ge 3 ] && shift 3 || shift $#
O=$ROOT/oracle/pantheon/numdiff
OUT=$O/$MODE
Q=$ROOT/q8_own
T=$Q/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
E=$Q/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf
G1=$ROOT/oracle/g1/t6
SHORT=$ROOT/oracle/golden_real/short/run1/ids.txt
THR=${THREADS:-6}
mkdir -p "$OUT"
rm -f "$OUT/NUM_DONE" "$OUT/NUM_FAILED"
trap 'rc=$?; [ -f "$OUT/NUM_DONE" ] || { touch "$OUT/NUM_FAILED"; echo "numdiff $MODE FAILED (exit $rc)"; tail -n 8 "$OUT/build.txt" "$OUT/out.txt" 2>/dev/null; }' EXIT
test -f "$O/in/pantheon.tar" && test -f "$ROOT/oracle/pantheon/in/foundry.tar"
key=$(cat "$O/in/pantheon.tar" | sha256sum | cut -c1-12)
B=$O/build-$key
if [ ! -x "$B/Pantheon/tests/qwen4exp_numdiff_fm" ]; then
    rm -rf "$B"; mkdir -p "$B/Pantheon" "$B/foundry"
    tar -xf "$O/in/pantheon.tar" -C "$B/Pantheon"
    tar -xf "$ROOT/oracle/pantheon/in/foundry.tar" -C "$B/foundry"
    make -C "$B/Pantheon" FOUNDRY=../foundry -j"$THR" tests/qwen4exp_numdiff tests/qwen4exp_numdiff_fm tests/qwen4exp_numdiff_asan \
        tests/test_qwen4exp_finite tests/test_qwen4exp_sigmoid tests/test_qwen4exp_sigmoid_old > "$OUT/build.txt" 2>&1
fi
"$B/Pantheon/tests/test_qwen4exp_finite" > "$OUT/finite_unit.txt" 2>&1
# sigmoid: the fixed helper must PASS; the pre-fix formula is the red proof (expected FAIL on x86 gcc)
{ rc=0; "$B/Pantheon/tests/test_qwen4exp_sigmoid" || rc=$?; echo "fixed: exit $rc"
  rc=0; "$B/Pantheon/tests/test_qwen4exp_sigmoid_old" || rc=$?; echo "old formula (red proof): exit $rc"; } > "$OUT/sigmoid_unit.txt" 2>&1
N=$B/Pantheon/tests/qwen4exp_numdiff
NF=$B/Pantheon/tests/qwen4exp_numdiff_fm
case $MODE in
nan)
    D=$OUT/short_in; mkdir -p "$D"
    cp "$SHORT" "$D/p1.prompt_ids"; echo 1 > "$D/p1.gen_ids"
    export QWEN4EXP_TRACE_FINITE=1   # names the first stage of a layer with a NaN / Inf
    { echo "== fast-math build, fp32 only"; rc=0; "$NF" -F -t "$THR" -g 0 "$T" "$E" "$D" 1 || rc=$?; echo "exit $rc"
      echo "== no fast-math build, fp32 only"; rc=0; "$N" -F -t "$THR" -g 0 "$T" "$E" "$D" 1 || rc=$?; echo "exit $rc"; } > "$OUT/out.txt" 2>&1
    ;;
asan)
    # AddressSanitizer build, fp32 + ggml sessions on the 8-token prompt: names the oracle's real-model crash
    D=$OUT/short_in; mkdir -p "$D"
    cp "$SHORT" "$D/p1.prompt_ids"; echo 1 > "$D/p1.gen_ids"
    : > "$OUT/out.txt"
    for t in "$THR" 1; do   # the crashing runs used the job's thread count; also one thread
        echo "== threads $t" >> "$OUT/out.txt"
        rc=0; UBSAN_OPTIONS=print_stacktrace=1 ASAN_OPTIONS=detect_leaks=0 "$B/Pantheon/tests/qwen4exp_numdiff_asan" -t "$t" -g 0 "$T" "$E" "$D" 1 >> "$OUT/out.txt" 2>&1 || rc=$?
        echo "exit $rc" >> "$OUT/out.txt"
    done
    ;;
cpu)
    # the fp32 CPU reference table of G1 prompts, one file each (p<k>.cpu.txt): the K80 gate's reference
    # (tests/qwen4exp_g3_compare). fp32 session only, the fast-math build (finite since the sigmoid fix).
    for k in "$@"; do
        rc=0; "$NF" -F -t "$THR" -g 0 "$T" "$E" "$G1" "$k" > "$OUT/p$k.cpu.txt" 2>&1 || rc=$?
        echo "p$k exit $rc" >> "$OUT/exits.txt"
    done
    ;;
cpureplay)
    ARM=${ARM:-0}
    IARG=; [ "$ARM" = 1 ] && IARG=-I
    make -C "$B/Pantheon" FOUNDRY=../foundry tests/qwen4exp_g3_compare tests/qwen4exp_idx_dump_compare \
        tests/qwen4exp_router_dump_compare >> "$OUT/build.txt" 2>&1
    TB=$B/Pantheon/tests
    : > "$OUT/rule.txt"
    for k in "$@"; do
        for f in "p$k.k80.idx" "p$k.k80.rt" "p$k.k80_f$ARM.tsv"; do test -f "$O/in/$f"; done
        rc=0; QWEN4EXP_IDX_REPLAY="$O/in/p$k.k80.idx" QWEN4EXP_ROUTER_REPLAY="$O/in/p$k.k80.rt" \
            QWEN4EXP_IDX_DUMP="$OUT/p$k.cpu.idx" QWEN4EXP_ROUTER_DUMP="$OUT/p$k.cpu.rt" \
            "$NF" -F $IARG -t "$THR" -g 0 "$T" "$E" "$G1" "$k" > "$OUT/p$k.cpu_replay.txt" 2>&1 || rc=$?
        echo "p$k exit $rc" >> "$OUT/exits.txt"
        a=0; "$TB/qwen4exp_g3_compare" "$OUT/p$k.cpu_replay.txt" "$O/in/p$k.k80_f$ARM.tsv" > "$OUT/p$k.g3.txt" 2>&1 || a=1
        b=0; "$TB/qwen4exp_idx_dump_compare" -t -b 2 "$O/in/p$k.k80.idx" "$OUT/p$k.cpu.idx" > "$OUT/p$k.idx_compare.txt" 2>&1 || b=1
        c=0; "$TB/qwen4exp_router_dump_compare" -b 2 "$O/in/p$k.k80.rt" "$OUT/p$k.cpu.rt" > "$OUT/p$k.rt_compare.txt" 2>&1 || c=1
        verdict=PASS; [ $((rc + a + b + c)) -eq 0 ] || verdict=FAIL
        echo "p$k G3 RULE $verdict (replay table a=$a, selections near-tie b=$b, routings near-tie c=$c, cpu exit $rc)" | tee -a "$OUT/rule.txt"
        n=$(sed -n "s/^p$k prompt \([0-9]*\) .*/\1/p" "$OUT/p$k.cpu_replay.txt" | head -n 1)
        sed -n 's/.*argmax differs \([0-9]*\), |logprob| max \([0-9.e+-]*\) mean \([0-9.e+-]*\), over tolerance \([0-9]*\).*/\1 \2 \3 \4/p' "$OUT/p$k.g3.txt" |
            while read -r am mx mn ov; do
                echo "@assay metric step=$n lp_max=$mx lp_mean=$mn flips=$am over_tol=$ov"
            done
        echo "@assay metric step=$n g3_rule=$([ "$verdict" = PASS ] && echo 1 || echo 0)"
    done
    echo "@assay done"   # the verdict per prompt: rule.txt
    ;;
cpuf16)
    # the fp32 CPU table with the indexer keys rounded to f16 as stored, as the K80 runner keeps them by
    # default (idx_f16 = 1, llama.cpp's cache type): the K80 gate's reference for the f16 arm past the budget
    for k in "$@"; do
        rc=0; "$NF" -F -I -t "$THR" -g 0 "$T" "$E" "$G1" "$k" > "$OUT/p$k.cpu_f16.txt" 2>&1 || rc=$?
        echo "p$k exit $rc" >> "$OUT/exits.txt"
    done
    ;;
plain)
    # the plain -O3 build (what crashed) on the 8-token prompt, fp32 + ggml sessions; glibc's malloc
    # fill (MALLOC_PERTURB_) turns an uninitialised read, which ASan cannot see, into a different result
    D=$OUT/short_in; mkdir -p "$D"
    cp "$SHORT" "$D/p1.prompt_ids"; echo 1 > "$D/p1.gen_ids"
    : > "$OUT/out.txt"
    for pert in 0 165 90; do
        echo "== MALLOC_PERTURB_=$pert" >> "$OUT/out.txt"
        rc=0; MALLOC_PERTURB_=$pert "$N" -t 1 -g 0 "$T" "$E" "$D" 1 >> "$OUT/out.txt" 2>&1 || rc=$?
        echo "exit $rc" >> "$OUT/out.txt"
    done
    # a crash prints binary offsets (numdiff's SIGSEGV handler): resolve them to functions / lines
    grep -o '(+0x[0-9a-f]*)' "$OUT/out.txt" | tr -d '()+' | sort -u |
        while read -r a; do echo "$a $(addr2line -f -C -e "$N" "$a" | tr '\n' ' ')"; done > "$OUT/bt_resolved.txt" 2>&1 || true
    ;;
asanall)
    # ASan on the oracle archive too (it is built apart, -O2, un-instrumented, so heap overflows inside it
    # are invisible in the asan mode above and only the plain build crashes): rebuild both with ASan
    rm -f "$B/Pantheon/tests/qwen4exp_numdiff_asan"
    make -C "$B/Pantheon" FOUNDRY=../foundry -j"$THR" ORACLE_OBJDIR=build/oracle_asan \
        "ORACLE_CFLAGS=-std=c11 -O1 -g -fsanitize=address -fno-fast-math -ffp-contract=off -I../foundry -I." \
        tests/qwen4exp_numdiff_asan > "$OUT/build_asanall.txt" 2>&1
    D=$OUT/short_in; mkdir -p "$D"
    cp "$SHORT" "$D/p1.prompt_ids"; echo 1 > "$D/p1.gen_ids"
    rc=0; ASAN_OPTIONS=detect_leaks=0 "$B/Pantheon/tests/qwen4exp_numdiff_asan" -t 1 -g 0 "$T" "$E" "$D" 1 > "$OUT/out.txt" 2>&1 || rc=$?
    echo "exit $rc" >> "$OUT/out.txt"
    ;;
asan6)
    # the ASan + UBSan -O3 build on the crashing diff input: G1 t6 prompt 6 (87 tokens + 128 gen), one thread
    : > "$OUT/out.txt"
    rc=0; UBSAN_OPTIONS=print_stacktrace=1 ASAN_OPTIONS=detect_leaks=0 "$B/Pantheon/tests/qwen4exp_numdiff_asan" -t 1 -g 26 "$T" "$E" "$G1" 6 >> "$OUT/out.txt" 2>&1 || rc=$?
    echo "exit $rc" >> "$OUT/out.txt"
    ;;
diff)
    : > "$OUT/out.txt"
    for kg in "$@"; do
        k=${kg%%:*}; g=${kg##*:}
        "$N" -t "$THR" -g "$g" "$T" "$E" "$G1" "$k" >> "$OUT/out.txt" 2>&1
    done
    ;;
esac
# NUM_DONE = the job ran to the end; the tool's own verdict (DONE / FAIL / exit) is in out.txt
touch "$OUT/NUM_DONE"
