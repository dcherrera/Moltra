#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# qwen4exp_serve_pipe_red.sh — the red proof for Qwen4's pipelined decode in the serve: the
# adapter (pn_qwen4exp_decode_pipe, qwen4exp_serve.c) and the batch driver (driver_pipe_locked,
# batch_sched.c). Needs a CUDA host and six dies of three whole boards (seen as 0..5 unless DIES).
#
# green: tests/test_qwen4exp_slots on the tiny model with QWEN4EXP_SLOTS_DIES (the pipe on the K80
# layout vs twins through decode_slots) must PASS, and tests/local/serve_pipe_gate_k80.sh on the
# real model (pipe off vs on: greedy token hashes, liveness) must PASS. Then per mutation a copy of
# the build with one file changed and rebuilt; each must FAIL:
#   adapter_rows_swapped  the adapter hands each finished state the next row's logits (tiny test)
#   driver_rows_swapped   the driver deposits each finished slot the next row's logits (serve gate)
#   driver_no_skip        the driver's start set includes the slots in flight (serve gate)
#   driver_never_drain    the driver keeps the pipe going while a prefill waits (serve gate)
# Serve-gate mutations run the "on" arm only, against green's "off" hashes.
#
# usage: [ONLY="arm ..."] tests/host/qwen4exp_serve_pipe_red.sh <foundry dir> <split Qwen4 GGUF>
#   env ARGUS_BENCH (bench_stream, required), DIES (0,1,2,3,4,5), WORK (build/serve_pipe_red),
#   PRISTINE (an already built tree of the same sources), JOBS.
set -u
foundry="$(cd "${1:?foundry dir}" && pwd)"
model=${2:?model}
: "${ARGUS_BENCH:?ARGUS_BENCH=<bench_stream>}"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="${WORK:-$repo/build/serve_pipe_red}"
DIES=${DIES:-0,1,2,3,4,5}
ad=src/models/qwen4exp_serve.c
dr=src/serve/batch_sched.c

build() {
    make -C "$1" FOUNDRY="$foundry" USE_CUDA=1 pantheon tests/test_qwen4exp_slots -j"${JOBS:-2}" \
        > "$1/build.log" 2>&1
}

rm -rf "$work" && mkdir -p "$work/pristine"
if [ -n "${PRISTINE:-}" ]; then
    (cd "$PRISTINE" && tar -c --exclude=./build/serve_pipe_red .) | tar -x -C "$work/pristine"
else
    git -C "$repo" archive HEAD | tar -x -C "$work/pristine"
fi
if ! build "$work/pristine"; then echo "pristine build failed (see $work/pristine/build.log): BROKEN"; exit 1; fi

tiny() {  # tiny <tree> <log>: the tiny pipe test on the dies; PASS or FAIL
    (cd "$1" && QWEN4EXP_SLOTS_DIES=$DIES ./tests/test_qwen4exp_slots) > "$2" 2>&1
    grep -E '^  (K80|CPU reference):' "$2"
    grep -q '^  K80:' "$2" || { echo FAIL; return; }   # the K80 pass must have run
    grep -q 'test_qwen4exp_slots: PASS' "$2" && echo PASS || echo FAIL
}

gate() {  # gate <tree> <out> <arms> [ref hashes]: the serve gate; PASS or FAIL
    (cd "$1" && ARMS="$3" REF_HASHES="${4:-}" tests/local/serve_pipe_gate_k80.sh "$model" "$DIES" "$2") \
        > "$2.log" 2>&1
    grep -E '^(on|off):' "$2/gate.txt" 2>/dev/null
    grep -q '^GATE PASS' "$2/gate.txt" 2>/dev/null && echo PASS || echo FAIL
}

arm() {  # arm <name> <file> <perl substitution> <tiny|gate>: the mutation must FAIL
    case " ${ONLY:-$1} " in *" $1 "*) ;; *) return 0 ;; esac
    local name="$1" file="$2" sub="$3" how="$4" dir="$work/$1" v
    rm -rf "$dir" && cp -a "$work/pristine" "$dir"
    perl -0pi -e "$sub" "$dir/$file"
    if cmp -s "$work/pristine/$file" "$dir/$file"; then
        echo "$name: mutation did not apply: BROKEN"; return 1
    fi
    rm -f "$dir/${file%.c}.o" "$dir/pantheon" "$dir/tests/test_qwen4exp_slots"   # make 3.81
    if ! build "$dir"; then echo "$name: build failed (see $dir/build.log): BROKEN"; return 1; fi
    if [ "$how" = tiny ]; then
        v=$(tiny "$dir" "$work/$name.log" | tail -1)
    else
        v=$(gate "$dir" "$work/$name" on "$work/green/off/hashes.txt" | tail -1)
        grep -E '^(on|GATE)' "$work/$name/gate.txt" 2>/dev/null
    fi
    [ "$v" = FAIL ] && echo "$name: FAIL (expected FAIL) OK" || { echo "$name: $v (expected FAIL) WRONG"; return 1; }
}

fail=0
v=$(tiny "$work/pristine" "$work/green_tiny.log"); echo "$v" | sed '$d'
[ "$(echo "$v" | tail -1)" = PASS ] && echo "green tiny: PASS OK" || { echo "green tiny: FAIL WRONG"; fail=1; }
if [ "${ONLY:-}" != adapter_rows_swapped ]; then   # the gate mutations compare to green's hashes
    v=$(gate "$work/pristine" "$work/green" "off on"); echo "$v" | sed '$d'
    [ "$(echo "$v" | tail -1)" = PASS ] && echo "green gate: PASS OK" || { echo "green gate: FAIL WRONG"; fail=1; }
fi
arm adapter_rows_swapped $ad \
    's{logits_out\[k\] = e->logits \+ \(size_t\)fin\[k\] \* nv;}{logits_out[k] = e->logits + (size_t)fin[(k + 1) % nf] * nv;}' \
    tiny || fail=1
arm driver_rows_swapped $dr 's{dlo\[dn\+\+\] = lo\[j\];}{dlo[dn++] = lo[(j + 1) % nd];}' gate || fail=1
arm driver_no_skip $dr 's{n = driver_snapshot_locked\(sched, tok, st, map, busy\);}{n = driver_snapshot_locked(sched, tok, st, map, NULL);}' \
    gate || fail=1
arm driver_never_drain $dr 's{\} else if \(sched->shutdown \|\| driver_turn_wanted_locked\(sched\)\) \{}{\} else if (sched->shutdown) \{}' \
    gate || fail=1
echo "qwen4exp_serve_pipe_red: $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail
