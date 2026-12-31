#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# kokoro_sessions_k80.sh: several Kokoro listeners at once on ONE K80 die, as one job.
#   1. tests/kokoro_sessions_check on the die: N_CHECK lines alone, then 4 at once: every line byte-identical
#      (and the red build, TTS_SESSIONS_RED=1, must differ); device bytes after load, peak alone, peak with 4.
#   2. `moltra serve` on the die per arm in ARMS (max sessions[@cache MiB]; default "4 1 4"; "4@512" serves with
#      PN_VOC_CUDA_CACHE_MB=512): tests/speech_sessions_bench with
#      1, 2 and 4 speakers at once, every line of LINES once per speaker count (after one warm-up request);
#      the serve's die memory (nvidia-smi, each second) and the die's SM clock logged per run.
#   W=<work dir> COMMIT=<Moltra sha> KOKORO=<kokoro .gguf.ingot> LINES=<id TAB text file> [N_CHECK=16]
#   [ARMS="4 1 4"] [PORT=18477] bash kokoro_sessions_k80.sh
# Builds Moltra at COMMIT (CUDA, the committed PTX) under $W/src; results in $W/out (summary.txt + one file per run).
# Needs one die (CUDA_VISIBLE_DEVICES set by the scheduler); for timing its board's other die idle (--whole-board).
set -uo pipefail
: "${W:?}" "${COMMIT:?}" "${KOKORO:?}" "${LINES:?}"
N_CHECK=${N_CHECK:-16}
ARMS=${ARMS:-4 1 4}
PORT=${PORT:-18477}
mkdir -p "$W" || exit 1
KOKORO=$(cd "$(dirname "$KOKORO")" && pwd)/$(basename "$KOKORO")
LINES=$(cd "$(dirname "$LINES")" && pwd)/$(basename "$LINES")
W=$(cd "$W" && pwd)
O=$W/out
cd "$W" || exit 1
rm -rf src "$O"
mkdir -p "$O"
note() { echo "$*" | tee -a "$O/summary.txt"; }
[ -s "$KOKORO" ] && [ -s "$LINES" ] || { note "missing model or lines"; exit 2; }
[ -z "$(ss -Htln "( sport = :$PORT )" 2>/dev/null)" ] || { note "port $PORT is in use"; exit 3; }
git clone -q --filter=blob:none https://github.com/dcherrera/Moltra.git src && git -C src checkout -q "$COMMIT" &&
    git -C src submodule update --init -q || { note "clone $COMMIT failed"; exit 4; }
MK="USE_CUDA=1 PORTABLE=1 PN_PTX_REGEN=0"
# shellcheck disable=SC2086
make -C src -j2 $MK moltra tests/kokoro_sessions_check tests/speech_sessions_bench > "$O/make.txt" 2>&1 ||
    { tail -20 "$O/make.txt"; exit 5; }
cp src/tests/kokoro_sessions_check "$O/check_plain" && rm -f src/tests/kokoro_sessions_check
# shellcheck disable=SC2086
make -C src -j2 $MK CC="cc -DTTS_SESSIONS_RED=1" tests/kokoro_sessions_check > "$O/make_red.txt" 2>&1 ||
    { tail -20 "$O/make_red.txt"; exit 5; }
cp src/tests/kokoro_sessions_check "$O/check_red"
note "moltra $(git -C src log --oneline -1 | cut -c1-70), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
clock() { nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=clocks.sm,temperature.gpu,utilization.gpu --format=csv,noheader 2>/dev/null; }

# 1. byte-identity on the die (plain must pass, red must fail)
"$O/check_plain" "$KOKORO" "$LINES" --n 4 --count "$N_CHECK" --die 0 > "$O/check_plain.txt" 2>&1
rc_plain=$?
"$O/check_red" "$KOKORO" "$LINES" --n 4 --count "$N_CHECK" --die 0 > "$O/check_red.txt" 2>&1
rc_red=$?
grep -E '^(loaded|alone|audio|with|PASS|FAIL)' "$O/check_plain.txt" | tee -a "$O/summary.txt"
note "identity: plain rc $rc_plain (0 = all identical), red rc $rc_red (must be 1): $(grep -E '^(PASS|FAIL)' "$O/check_red.txt")"

# 2. the serve, per arm
spid=0
mpid=0
stop() {
    [ "$mpid" -gt 0 ] && kill "$mpid" 2>/dev/null
    [ "$spid" -gt 0 ] && kill "$spid" 2>/dev/null
    wait 2>/dev/null
    mpid=0
    spid=0
}
trap stop EXIT
k=0
for arm in $ARMS; do
    k=$((k + 1))
    s=${arm%@*}
    cache=
    case "$arm" in *@*) cache=${arm#*@} ;; esac
    tag="arm${k}_sessions$s${cache:+_cache$cache}"
    env ${cache:+PN_VOC_CUDA_CACHE_MB=$cache} src/moltra serve --model "$KOKORO" --name kokoro --host 127.0.0.1 --port "$PORT" --max-sessions "$s" \
        > "$O/serve_$tag.log" 2>&1 &
    spid=$!
    up=0
    for _ in $(seq 1 120); do
        curl -fs -o /dev/null "http://127.0.0.1:$PORT/v1/models" && { up=1; break; }
        kill -0 "$spid" 2>/dev/null || break
        sleep 2
    done
    [ $up = 1 ] || { note "$tag: serve did not come up"; tail -20 "$O/serve_$tag.log"; stop; continue; }
    ( while kill -0 "$spid" 2>/dev/null; do
          m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
              awk -F', *' -v p="$spid" '$1 == p { print $2 }')
          echo "$(date +%s.%N) ${m:-0} $(clock)"
          sleep 1
      done ) > "$O/mem_$tag.txt" &
    mpid=$!
    sleep 2
    note "$tag: up, die memory after load $(tail -1 "$O/mem_$tag.txt" | awk '{ print $2 }') MiB"
    src/tests/speech_sessions_bench --port "$PORT" --lines "$LINES" --speakers 1 --rounds 1 > "$O/warm_$tag.jsonl"
    nl=$(grep -c . "$LINES")
    for n in 1 2 4; do
        t0=$(date +%s.%N)
        src/tests/speech_sessions_bench --port "$PORT" --lines "$LINES" --speakers "$n" --rounds $(( (nl + n - 1) / n )) \
            --seed 7 > "$O/bench_${tag}_n$n.jsonl"
        t1=$(date +%s.%N)
        peak=$(awk -v a="$t0" -v b="$t1" '$1 >= a && $1 <= b && $2 > p { p = $2 } END { print p + 0 }' "$O/mem_$tag.txt")
        clk=$(awk -v a="$t0" -v b="$t1" '$1 >= a && $1 <= b { print $3 }' "$O/mem_$tag.txt" | sort -n | uniq -c |
              sort -rn | head -3 | awk '{ printf "%s x%s ", $2, $1 }')
        note "$tag n=$n: $(tail -1 "$O/bench_${tag}_n$n.jsonl") die_mem_peak_mib=$peak sm_mhz=[${clk}]"
        echo "@assay metric step=$n ${tag}_ttfa_p95=$(tail -1 "$O/bench_${tag}_n$n.jsonl" | sed 's/.*"ttfa_p95":\([0-9.]*\).*/\1/')"
    done
    stop
done
note "done"
[ $rc_plain = 0 ] && [ $rc_red = 1 ]
