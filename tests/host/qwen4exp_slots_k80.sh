#!/bin/sh
# Qwen4 batched decode (several sequences per 6-die instance) on the K80. One scheduler job on six
# dies of three whole boards (--k80 6 --whole-board; the lease seen as dies 0..5 unless DIES says
# otherwise). Builds this branch with CUDA.
#   MODE=gate: tests/test_qwen4exp_slots_cuda on the tiny model (no model files): batched rows = each
#     sequence alone, bit for bit, on one die and on 2 TP2 stages + 2 engram dies.
#   MODE=red: tests/host/qwen4exp_slots_cuda_red.sh (green + 8 mutations; one build each).
#   MODE=real: the real model, gate mode of tests/qwen4exp_slots_k80: N conversations of mixed prompt
#     lengths (LENS, default 517,2300,1031,4100: two past the 2,051-token dense edge) decoded together
#     in subsets of 2..N rows, each row vs that conversation alone (bits, flips, ties, |lp| max).
#   MODE=tput: aggregate and per-slot decode tok/s at SLOTS (default 1,2,4,8) sequences of L_TP tokens
#     (default 4096) each, plus the one-token step alone.
#   MODE=fit: for each cap in CAPS (default "8192 32768 65536 131072"): how many sequences fit.
#   MODE=serve: `pantheon serve` with --max-sessions SERVE_SLOTS (default 4) --ctx-cap SERVE_CAP (default
#     16384): the same SERVE_SLOTS greedy requests one at a time, then all at once; each concurrent reply
#     must equal its solo reply; wall time and tokens of both.
#   env MODEL ENGRAM (trunk and engram GGUFs; serve needs only MODEL, the engram shard beside it);
#   PROMPT (token-id file; default $G1DIR/p8.prompt_ids when G1DIR is set); N_GEN (default 32);
#   CHUNK (prefill rows per pass, default 256); CAP (default 8192 for real / tput).
#   QWEN4EXP_KV (real / tput / fit): the KV format, fp32 (default), f16, q8, q4 or q8w.
# Inputs: ROOT/Pantheon (this branch, git archive), ROOT/foundry (its PTX is regenerated first).
# Results: ROOT/out_slots/{build.log,<mode>.txt,SLOTS_DONE|SLOTS_FAILED}; <mode>.txt holds "RESULT PASS|FAIL"
# (red: "qwen4exp_slots_cuda_red: PASS|FAIL"). Every mode prints its "@assay" lines on stdout (tag the
# job with --exp qwen4-batch --arm <arm>) and "@assay done status=ok|fail".
# Usage (scheduler job, cwd ROOT): [MODE=...] sh qwen4exp_slots_k80.sh [ROOT]
set -eu
ROOT=${1:-$(pwd)}
MODE=${MODE:-gate}
OUT=$ROOT/out_slots
DIES=${DIES:-0,1,2,3,4,5}
N_GEN=${N_GEN:-32}
CHUNK=${CHUNK:-256}
mkdir -p "$OUT"
rm -f "$OUT"/SLOTS_DONE "$OUT"/SLOTS_FAILED
SERVE_PID=
trap 'rc=$?; [ -n "$SERVE_PID" ] && kill "$SERVE_PID" 2>/dev/null; [ -f "$OUT/SLOTS_DONE" ] || { touch "$OUT/SLOTS_FAILED"; echo "slots_k80 $MODE FAILED (exit $rc)"; }' EXIT
P=$ROOT/Pantheon
rc=0

# Foundry's PTX regenerated (nvcc), as qwen4exp_reclaim_k80.sh does: the archived header lacks the
# Q8_0 HC / moe_q80h modules, and without them the HC mixers are widened to F32 (474 MiB more per
# trunk die). No Pantheon object stays built on the old header.
ptx() {
    rm -f "$ROOT"/foundry/cuda_kernels/hyper_conn.ptx "$ROOT"/foundry/cuda_kernels/moe_expert_group.ptx \
        "$ROOT"/foundry/cuda_kernels/moe_q80h.ptx
    make -C "$ROOT/foundry/cuda_kernels" > "$OUT/ptx.log" 2>&1
    find "$P/build" -name 'fc_cuda*.o' -exec rm -f {} + 2>/dev/null || true
}
ptx

prompt_file() {
    if [ -n "${PROMPT:-}" ]; then echo "$PROMPT"; return; fi
    if [ -n "${G1DIR:-}" ] && [ -f "$G1DIR/p8.prompt_ids" ]; then echo "$G1DIR/p8.prompt_ids"; return; fi
    awk 'BEGIN { s = 12345; for (i = 0; i < 8192; i++) { s = (s * 1103515245 + 12345) % 2147483648; printf "%d ", s % 200000 } }' > "$OUT/prompt_ids"
    echo "$OUT/prompt_ids"
}

runner() {   # runner <mode> <cap> <lens> <slots> -> appends to $OUT/$MODE.txt
    "$P/tests/qwen4exp_slots_k80" "$MODEL" "$ENGRAM" "$(prompt_file)" "$1" "$2" "$3" "$N_GEN" "$4" \
        "$CHUNK" "$DIES" >> "$OUT/$MODE.txt" 2>&1
}

assay_close() {   # the job's @assay lines, then done
    grep '^@assay ' "$OUT/$MODE.txt" || true
    if [ $rc -eq 0 ]; then echo "@assay done status=ok"; else echo "@assay done status=fail reason=exit_$rc"; fi
}

# serve mode: one request body per prompt; reply = the "choices" part (no id / timestamps / usage)
ask() {   # ask <i> <tag>: request i, reply into $OUT/reply_<tag>_<i>.json
    printf '{"model":"qwen4","temperature":0,"max_tokens":%s,"stream":false,"messages":[{"role":"user","content":"%s"}]}' \
        "${SERVE_TOK:-128}" "$(sed -n "$(( $1 + 1 ))p" "$OUT/prompts.txt")" > "$OUT/req_$1.json"
    curl -s -m 3600 -H 'Content-Type: application/json' --data-binary @"$OUT/req_$1.json" \
        "http://127.0.0.1:${PORT:-8742}/v1/chat/completions" > "$OUT/reply_$2_$1.json"
}
choices() { sed -n 's/.*\("choices".*\)"usage".*/\1/p' "$1"; }
tokens() { t=$(sed -n 's/.*"completion_tokens":\([0-9]*\).*/\1/p' "$1" | head -1); echo "${t:-0}"; }

serve_check() {
    n=${SERVE_SLOTS:-4}
    make -C "$P" USE_CUDA=1 FOUNDRY="$ROOT/foundry" -j1 pantheon > "$OUT/build.log" 2>&1
    cat > "$OUT/prompts.txt" <<'EOF'
Write a C function that reverses a singly linked list, then explain it in two sentences.
List five prime numbers above 100 and say how you checked each one.
Summarise what a hyper-connection residual stream is in a transformer, in plain words.
Give a shell one-liner that counts the lines of every .c file under src and sorts them.
Explain the difference between a mutex and a condition variable with a short example.
Name three uses of a ring buffer in an operating system kernel.
Translate the sentence the cache holds one sequence per slot into French and Spanish.
Write a haiku about a GPU waiting on PCIe.
EOF
    env PN_THREADS=1 PN_DIE_RESERVE_BYTES=512M "$P/pantheon-cuda" serve --model "$MODEL" --name qwen4 \
        --dies "$DIES" --ctx-cap "${SERVE_CAP:-16384}" --max-sessions "$n" --host 127.0.0.1 \
        --port "${PORT:-8742}" > "$OUT/serve.log" 2>&1 &
    SERVE_PID=$!
    up=0
    for i in $(seq 1 720); do
        kill -0 "$SERVE_PID" 2>/dev/null || break
        curl -s -m 5 -o /dev/null "http://127.0.0.1:${PORT:-8742}/v1/models" && { up=1; break; }
        sleep 10
    done
    [ $up = 1 ] || { echo "serve did not come up" >> "$OUT/serve.txt"; echo "RESULT FAIL" >> "$OUT/serve.txt"; return 1; }
    grep -E 'batch_sched|qwen4exp|registry' "$OUT/serve.log" >> "$OUT/serve.txt" || true
    t0=$(date +%s.%N); solo_tok=0
    for i in $(seq 0 $(( n - 1 ))); do ask "$i" solo; solo_tok=$(( solo_tok + $(tokens "$OUT/reply_solo_$i.json") )); done
    t1=$(date +%s.%N)
    pids=
    for i in $(seq 0 $(( n - 1 ))); do ask "$i" conc & pids="$pids $!"; done
    for p in $pids; do wait "$p" || true; done
    t2=$(date +%s.%N); conc_tok=0; same=0
    for i in $(seq 0 $(( n - 1 ))); do
        conc_tok=$(( conc_tok + $(tokens "$OUT/reply_conc_$i.json") ))
        if [ -n "$(choices "$OUT/reply_solo_$i.json")" ] && [ "$(choices "$OUT/reply_solo_$i.json")" = "$(choices "$OUT/reply_conc_$i.json")" ]; then
            same=$(( same + 1 ))
        else
            echo "request $i: concurrent reply differs from solo (or empty)" >> "$OUT/serve.txt"
        fi
    done
    awk -v n="$n" -v a="$t0" -v b="$t1" -v c="$t2" -v st="$solo_tok" -v ct="$conc_tok" -v same="$same" 'BEGIN {
        printf "SERVE n=%d solo: %d tokens in %.1f s (%.2f tok/s); concurrent: %d tokens in %.1f s (%.2f tok/s); same=%d/%d\n", n, st, b - a, st / (b - a), ct, c - b, ct / (c - b), same, n
        printf "@assay metric step=%d serve_solo_tps=%.3f serve_conc_tps=%.3f serve_same=%d\n", n, st / (b - a), ct / (c - b), same
    }' >> "$OUT/serve.txt"
    [ "$same" = "$n" ] && echo "RESULT PASS" >> "$OUT/serve.txt" || { echo "RESULT FAIL" >> "$OUT/serve.txt"; return 1; }
}

case "$MODE" in
gate)
    make -C "$P" USE_CUDA=1 FOUNDRY="$ROOT/foundry" -j2 tests/test_qwen4exp_slots_cuda > "$OUT/build.log" 2>&1
    (cd "$P" && QWEN4EXP_G3_DEVICES="$DIES" ./tests/test_qwen4exp_slots_cuda) > "$OUT/gate.txt" 2>&1 || rc=$?
    echo "exit $rc" >> "$OUT/gate.txt"
    echo "@assay result tiny_gate_pass=$([ $rc -eq 0 ] && echo 1 || echo 0)" >> "$OUT/gate.txt"
    assay_close
    ;;
red)
    QWEN4EXP_G3_DEVICES="$DIES" JOBS=2 bash "$P/tests/host/qwen4exp_slots_cuda_red.sh" "$ROOT/foundry" \
        > "$OUT/red.txt" 2>&1 || rc=$?
    echo "exit $rc" >> "$OUT/red.txt"
    echo "@assay result red_pass=$([ $rc -eq 0 ] && echo 1 || echo 0)" >> "$OUT/red.txt"
    assay_close
    ;;
real|tput|fit)
    make -C "$P" USE_CUDA=1 FOUNDRY="$ROOT/foundry" -j2 tests/qwen4exp_slots_k80 > "$OUT/build.log" 2>&1
    sha256sum "$P/tests/qwen4exp_slots_k80" > "$OUT/binary.sha256"
    : > "$OUT/$MODE.txt"
    case "$MODE" in
    real) runner gate "${CAP:-8192}" "${LENS:-517,2300,1031,4100}" 1 || rc=$? ;;
    tput) runner tput "${CAP:-8192}" "${L_TP:-4096}" "${SLOTS:-1,2,4,8}" || rc=$? ;;
    fit)
        for cap in ${CAPS:-8192 32768 65536 131072}; do
            echo "== cap $cap" >> "$OUT/fit.txt"
            runner fit "$cap" 1 1 || rc=$?
        done
        ;;
    esac
    echo "exit $rc" >> "$OUT/$MODE.txt"
    assay_close
    ;;
serve)
    : > "$OUT/serve.txt"
    serve_check || rc=$?
    kill "$SERVE_PID" 2>/dev/null || true
    wait "$SERVE_PID" 2>/dev/null || true
    SERVE_PID=
    echo "exit $rc" >> "$OUT/serve.txt"
    assay_close
    ;;
*)
    echo "unknown MODE $MODE" >&2
    exit 2
    ;;
esac
touch "$OUT/SLOTS_DONE"
exit $rc
