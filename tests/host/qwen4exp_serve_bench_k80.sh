#!/bin/sh
# Qwen4 plan 6.5 (gate G5): `pantheon serve` with the Qwen4 profile on SIX dies = 3 whole boards, then
#   1. bench_stream (Argus's real client): TTFT, prefill tok/s and decode tok/s at 8k / 32k / 128k, tools on;
#   2. the four reasoning-effort levels (xhigh high low off) on an 8k prompt, by curl (bench_stream cannot send
#      reasoning_effort yet: plan 6.4). TTFT = time of a 1-token request, decode = d(tokens)/d(time) between a
#      1-token and a long request, so prefill cancels;
#   3. ctx_cap: one serve load per cap in CAPS (ascending); each must load and answer a needle question.
#      The largest cap that loads and answers is ctx_cap. Per-die memory is sampled with nvidia-smi.
# One scheduler job: --k80 6 --whole-board. Inputs: ROOT/Pantheon (this branch or main, git archive), ROOT/foundry,
# ROOT/Argus (git archive; bench_stream is built from it), env MODEL (trunk GGUF; the -00002-of-00002 engram shard
# must sit beside it, the serve finds it).
# Optional env: DIES (default 0,1,2,3,4,5: the lease's own numbering), CAPS (default "131072 262144 524288 786432"),
# N_GEN (decode tokens per bench, default 256), PORT (default 8741), PROBE_TOK (needle prompt size at each cap,
# default 8000), PROBE_FULL=1 (also answer a prompt of cap-3000 tokens at the LAST cap that loaded; slow),
# SIZES (default "8192 32768 126000"; prompt tokens for the bench; the first cap must hold the largest + N_GEN).
# Results: ROOT/out_serve/{build.log,summary.txt,bench_*.txt,effort.txt,cap_*.txt,serve_*.log,mem_*.csv},
# SERVE_DONE | SERVE_FAILED. summary.txt ends "RESULT DONE" (numbers are what is measured; nothing to pass).
# Assay: the job prints "@assay" lines (Argus docs/assay.md): `metric step=<prompt tokens | cap | effort index> ...`
# for every number (decode_tps, prefill_tps, ttft_s, load_s, needle_ok, peak_mib_max), `result decode_tps` (the 8k
# bench, the experiment's metric) and `result ctx_cap_max`, then `done`. Submit with --exp qwen4-serve-bench --arm <arm>.
# SELFTEST=1: the tiny model on the CPU (any machine, no CUDA), small sizes: proves the script, not the speeds.
# Usage (scheduler job, cwd ROOT): sh qwen4exp_serve_bench_k80.sh [ROOT]
set -eu
ROOT=${1:-$(pwd)}
OUT=$ROOT/out_serve
DIES=${DIES:-0,1,2,3,4,5}
CAPS=${CAPS:-131072 163840 196608 229376 262144}
N_GEN=${N_GEN:-256}
PORT=${PORT:-8741}
PROBE_TOK=${PROBE_TOK:-8000}
PROBE_FULL=${PROBE_FULL:-0}
SIZES=${SIZES:-8192 32768 126000}
EFF_TOK=${EFF_TOK:-8192}
BIG_TOK=${BIG_TOK:-60000}      # sizes at or above this go by curl (no 3600 s client ceiling); TTFT only
BIG_MAX=${BIG_MAX:-14400}
IDLE_MAX=${IDLE_MAX:-14400}    # seconds to wait for the serve to finish an abandoned generation
BASE=http://127.0.0.1:$PORT/v1
NAME=qwen4
mkdir -p "$OUT"
rm -f "$OUT"/SERVE_DONE "$OUT"/SERVE_FAILED "$OUT"/summary.txt
SERVE_PID=
SMI_PID=
stop_serve() {
    [ -n "$SMI_PID" ] && { kill "$SMI_PID" 2>/dev/null || true; wait "$SMI_PID" 2>/dev/null || true; }
    SMI_PID=
    [ -n "$SERVE_PID" ] && { kill "$SERVE_PID" 2>/dev/null || true; wait "$SERVE_PID" 2>/dev/null || true; }
    SERVE_PID=
}
trap 'rc=$?; stop_serve; [ -f "$OUT/SERVE_DONE" ] || { touch "$OUT/SERVE_FAILED"; echo "qwen4exp_serve_bench FAILED (exit $rc)"; }' EXIT
say() { echo "$*" | tee -a "$OUT/summary.txt"; }
# mline <int step> name value ...: one "@assay metric" line; pairs whose value is not a number are dropped
mline() {
    st=$1; shift; l="@assay metric step=$st"
    while [ $# -ge 2 ]; do
        case $2 in ''|*[!0-9.eE+-]*) ;; *) l="$l $1=$2" ;; esac
        shift 2
    done
    case $l in *=*=*) echo "$l" | tee -a "$OUT/assay.txt" ;; esac
}
# bfield KEY line: the KEY=value of a bench_stream result line, without a trailing "s"
bfield() { echo "$2" | sed -n "s/.*$1=\([^ ]*\).*/\1/p" | sed 's/s$//' | head -1; }
rm -f "$OUT/assay.txt"
echo "@assay expect decode_tps" | tee -a "$OUT/assay.txt"

if [ "${SELFTEST:-0}" = 1 ]; then
    make -C "$ROOT/Pantheon" FOUNDRY="$ROOT/foundry" pantheon tests/gen_qwen4exp_tiny > "$OUT/build.log" 2>&1
    (cd "$ROOT/Pantheon" && ./tests/gen_qwen4exp_tiny "$OUT/tiny") >> "$OUT/build.log" 2>&1
    MODEL=$OUT/tiny/qwen4exp-tiny-00001-of-00002.gguf
    PANTHEON=$ROOT/Pantheon/pantheon
    SERVE_EXTRA=--cpu
    DIES=
    CAPS=${CAPS_SELF:-"16384 32768"}; SIZES="300 1500 2200"; BIG_TOK=2000; BIG_MAX=600; EFF_TOK=800; N_GEN=16; PROBE_TOK=1000
    NSMI=0
else
    make -C "$ROOT/Pantheon" USE_CUDA=1 FOUNDRY="$ROOT/foundry" -j1 pantheon > "$OUT/build.log" 2>&1
    PANTHEON=$ROOT/Pantheon/pantheon-cuda
    SERVE_EXTRA="--dies $DIES"
    NSMI=1
fi
make -C "$ROOT/Argus" WARN="-Wall -Wextra" BUILD="$ROOT/argus_build" "$ROOT/argus_build/tests/bench_stream" >> "$OUT/build.log" 2>&1
BENCH=$ROOT/argus_build/tests/bench_stream
say "pantheon $("$PANTHEON" --version 2>&1 | head -1) | bench_stream $(sha256sum "$BENCH" 2>/dev/null | cut -c1-12 || shasum -a 256 "$BENCH" | cut -c1-12)"

TOOLS=$OUT/tools.json
cat > "$TOOLS" <<'EOF'
[{"type":"function","function":{"name":"read_file","description":"Read a file and return its text.","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},
 {"type":"function","function":{"name":"run_command","description":"Run a shell command and return its output.","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}]
EOF

# ask <outfile> <max_tokens> <effort|-> <promptfile> -> prints curl's total seconds. The JSON body is built
# in a file so a 500 KB prompt never rides on a command line.
ask() {
    out=$1; mt=$2; eff=$3; pf=$4
    body=$OUT/req_$$.json
    {
        printf '{"model":"%s","temperature":0,"max_tokens":%s,"stream":false,' "$NAME" "$mt"
        [ "$eff" = "-" ] || printf '"reasoning_effort":"%s",' "$eff"
        printf '"messages":[{"role":"user","content":"'
        sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' "$pf" | awk 'BEGIN{ORS="\\n"} {print}'
        printf '"}]}'
    } > "$body"
    curl -s -m "${CURL_MAX:-7200}" -o "$out" -w '%{time_total}' -H 'Content-Type: application/json' --data-binary @"$body" "$BASE/chat/completions"
}
# wait_idle: a client that gave up does not cancel the serve's generation (j-0766: server_busy for
# everything after the 126k timeout). Poll a 1-token request until the serve takes it.
wait_idle() {
    printf 'ping' > "$OUT/ping.txt"
    t0=$(date +%s)
    while :; do
        ask "$OUT/ping.json" 1 - "$OUT/ping.txt" > /dev/null || true
        grep -q server_busy "$OUT/ping.json" 2>/dev/null || break
        [ $(( $(date +%s) - t0 )) -lt "$IDLE_MAX" ] || { say "wait_idle: serve still busy after ${IDLE_MAX}s"; return 1; }
        sleep 30
    done
    waited=$(( $(date +%s) - t0 ))
    [ "$waited" -lt 5 ] || say "wait_idle: serve busy for ${waited}s (an earlier request outlived its client)"
    return 0
}
json_num() { sed -n "s/.*\"$2\":\([0-9]*\).*/\1/p" "$1" | head -1; }

# filler <bytes> <needle yes|no> <outfile>: deterministic text; the needle sits at the start.
filler() {
    awk -v n="$1" -v needle="$2" 'BEGIN {
        if (needle == "yes") s = "Note for later: the vault code is 7391.\n"; else s = "";
        i = 0
        while (length(s) < n) { i++; s = s sprintf("Entry %d: the survey crew logged %d samples near mile marker %d and moved on.\n", i, (i*37)%991, (i*13)%517) }
        printf "%s", substr(s, 1, n)
    }' > "$3"
}
# bytes_per_token: measured on this tokenizer with a 4000-byte probe
BPT=4
calibrate() {
    filler 4000 no "$OUT/cal.txt"
    ask "$OUT/cal.json" 1 - "$OUT/cal.txt" > /dev/null || return 0
    pt=$(json_num "$OUT/cal.json" prompt_tokens)
    [ -n "$pt" ] && [ "$pt" -gt 100 ] && BPT=$(awk -v b=4000 -v t="$pt" 'BEGIN{printf "%.3f", b/t}')
    say "calibration: $BPT bytes/token"
}

# start_serve <cap>: load and wait. The memory sampler writes mem_<cap>.csv (index,MiB each 5 s).
start_serve() {
    cap=$1
    : > "$OUT/serve_$cap.log"
    env PN_THREADS=${PN_THREADS:-1} PN_DIE_RESERVE_BYTES=512M PANTHEON_TOOL_GRAMMAR=1 \
        "$PANTHEON" serve --model "$MODEL" --name "$NAME" $SERVE_EXTRA --ctx-cap "$cap" --max-sessions 1 \
        --reasoning-budget 8000 --host 127.0.0.1 --port "$PORT" > "$OUT/serve_$cap.log" 2>&1 &
    SERVE_PID=$!
    if [ "$NSMI" = 1 ]; then
        ( while :; do nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits >> "$OUT/mem_$cap.csv"; sleep 5; done ) &
        SMI_PID=$!
    fi
    t0=$(date +%s)
    for i in $(seq 1 720); do   # up to 2 h for the load
        kill -0 "$SERVE_PID" 2>/dev/null || { SERVE_PID=; return 1; }
        curl -s -m 5 -o /dev/null "$BASE/models" && { LOAD_S=$(( $(date +%s) - t0 )); return 0; }
        sleep 10
    done
    return 1
}
# peak_mem <cap>: per-die peak MiB from the sampler (all dies that rose above 1 GiB)
peak_mem() {
    [ -s "$OUT/mem_$1.csv" ] || { echo "n/a"; return; }
    awk -F', *' '{ if (!($1 in f)) f[$1] = $2; if ($2 > p[$1]) p[$1] = $2 } END { for (k in p) if (f[k] < 1024 && p[k] > 1024) printf "die%s=%d ", k, p[k] }' "$OUT/mem_$1.csv" | tr ' ' '\n' | sort | tr '\n' ' '
}

FIRST=1
rm -f "$OUT/last_loaded"
for cap in $CAPS; do
    if ! start_serve "$cap"; then
        mline "$cap" cap_loaded 0
        say "cap $cap: LOAD FAILED (see serve_$cap.log: $(tail -1 "$OUT/serve_$cap.log" | cut -c1-160))"
        stop_serve
        continue   # a refusal at one cap says nothing about the others: try each and report each
    fi
    say "cap $cap: loaded in ${LOAD_S}s"
    if [ "$FIRST" = 1 ]; then
        calibrate
        ask "$OUT/warm.json" 8 - "$OUT/cal.txt" > /dev/null || true
        for tok in $SIZES; do
            filler "$(awk -v t="$tok" -v b="$BPT" 'BEGIN{printf "%d", t*b}')" no "$OUT/prompt_$tok.txt"
            printf '\nWrite a detailed numbered list of 40 distinct facts about rivers.\n' >> "$OUT/prompt_$tok.txt"
            if [ "$tok" -ge "$BIG_TOK" ]; then
                # too long for the client's own 3600 s prefill ceiling: TTFT by a 1-token curl request
                tb=$(CURL_MAX=$BIG_MAX ask "$OUT/big_$tok.json" 1 - "$OUT/prompt_$tok.txt" || true)
                say "bench ~$tok tok (curl, tools off): TTFT ${tb}s, prompt $(json_num "$OUT/big_$tok.json" prompt_tokens) tok, $(awk -v t="$(json_num "$OUT/big_$tok.json" prompt_tokens)" -v s="$tb" 'BEGIN{if (t>0 && s>0) printf "prefill %.2f tok/s", t/s; else printf "prefill n/a"}')"
                pt=$(json_num "$OUT/big_$tok.json" prompt_tokens)
                [ -z "$pt" ] || mline "$pt" ttft_s "$tb" prefill_tps "$(awk -v t="$pt" -v s="$tb" 'BEGIN{if (t>0 && s>0) printf "%.4f", t/s}')"
            else
                ARGUS_BASE=$BASE ARGUS_MODEL=$NAME ARGUS_MAX_TOKENS=$N_GEN ARGUS_BENCH_TOOLS=$TOOLS \
                    ARGUS_BENCH_TOKLOG="$OUT/toklog_$tok.txt" "$BENCH" "$OUT/prompt_$tok.txt" > "$OUT/bench_$tok.txt" 2>&1 || true
                say "bench ~$tok tok, tools on: $(cat "$OUT/bench_$tok.txt")"
                bl=$(cat "$OUT/bench_$tok.txt")
                if [ "$(bfield FINISH "$bl")" != ERROR ]; then
                    pt=$(bfield PROMPT_TOK "$bl")
                    case $pt in ''|*[!0-9]*) pt=$tok ;; esac
                    mline "$pt" decode_tps "$(bfield DECODE_TPS "$bl")" prefill_tps "$(bfield PREFILL_TPS "$bl")" ttft_s "$(bfield TTFT "$bl")"
                    [ -n "${DECODE_8K:-}" ] || { DECODE_8K=$(bfield DECODE_TPS "$bl"); echo "@assay result decode_tps=$DECODE_8K" | tee -a "$OUT/assay.txt"; }
                fi
            fi
            wait_idle || true
        done
        # effort sweep, 8k prompt, same text for all four
        wait_idle || true
        filler "$(awk -v t="$EFF_TOK" -v b="$BPT" 'BEGIN{printf "%d", t*b}')" no "$OUT/prompt_eff.txt"
        printf '\nWrite a detailed numbered list of 40 distinct facts about rivers.\n' >> "$OUT/prompt_eff.txt"
        : > "$OUT/effort.txt"
        for eff in xhigh high low off; do
            t1=$(ask "$OUT/eff_${eff}_1.json" 1 "$eff" "$OUT/prompt_eff.txt")
            tn=$(ask "$OUT/eff_${eff}_n.json" "$N_GEN" "$eff" "$OUT/prompt_eff.txt")
            c1=$(json_num "$OUT/eff_${eff}_1.json" completion_tokens); cn=$(json_num "$OUT/eff_${eff}_n.json" completion_tokens)
            pt=$(json_num "$OUT/eff_${eff}_n.json" prompt_tokens)
            [ -n "$cn" ] || { say "effort $eff: ERROR $(head -c 200 "$OUT/eff_${eff}_n.json")"; continue; }
            mline "${pt:-0}" "ttft_s_$eff" "$t1" "decode_tps_$eff" "$(echo "${tn:-0} ${t1:-0} ${cn:-0} ${c1:-0}" | awk '{d=$1-$2; if (d>0 && $3>$4) printf "%.4f", ($3-$4)/d}')"
            echo "effort $eff: prompt $pt tok, TTFT(1-token request) ${t1}s, completion ${cn:-?} tok, decode $(echo "${tn:-0} ${t1:-0} ${cn:-0} ${c1:-0}" | awk '{d=$1-$2; if (d>0 && $3>$4) printf "%.2f tok/s", ($3-$4)/d; else printf "n/a (no decode window)"}')" | tee -a "$OUT/effort.txt" | tee -a "$OUT/summary.txt"
        done
    fi
    wait_idle || true
    # needle: does a prompt of PROBE_TOK tokens, with the code at its start, get answered with 7391?
    filler "$(awk -v t="$PROBE_TOK" -v b="$BPT" 'BEGIN{printf "%d", t*b}')" yes "$OUT/probe.txt"
    printf '\nWhat is the vault code? Answer with the number only.\n' >> "$OUT/probe.txt"
    ts=$(ask "$OUT/cap_${cap}_probe.json" 512 low "$OUT/probe.txt")
    hit=no; grep -q 7391 "$OUT/cap_${cap}_probe.json" && hit=yes
    [ -n "$(json_num "$OUT/cap_${cap}_probe.json" prompt_tokens)" ] || say "cap $cap: probe ERROR $(head -c 200 "$OUT/cap_${cap}_probe.json")"
    say "cap $cap: needle at $PROBE_TOK tok answered ${ts}s, found code: $hit, prompt $(json_num "$OUT/cap_${cap}_probe.json" prompt_tokens) tok"
    [ "$hit" = yes ] && echo "$cap" > "$OUT/last_loaded"
    mline "$cap" load_s "$LOAD_S" needle_ok "$([ "$hit" = yes ] && echo 1 || echo 0)" cap_loaded 1 \
        peak_mib_max "$(peak_mem "$cap" | tr ' ' '\n' | sed -n 's/.*=//p' | sort -n | tail -1)"
    say "cap $cap: per-die peak MiB (nvidia-smi physical index; only dies idle at load start, i.e. this job): $(peak_mem "$cap")"
    FIRST=0
    nxt=$(echo "$CAPS" | awk -v c="$cap" '{for (i=1;i<=NF;i++) if ($i==c) print $(i+1)}')
    if [ -z "$nxt" ] && [ "$PROBE_FULL" = 1 ]; then
        filler "$(awk -v t="$((cap - 3000))" -v b="$BPT" 'BEGIN{printf "%d", t*b}')" yes "$OUT/probe_full.txt"
        printf '\nWhat is the vault code? Answer with the number only.\n' >> "$OUT/probe_full.txt"
        ts=$(ask "$OUT/cap_${cap}_full.json" 512 low "$OUT/probe_full.txt")
        hit=no; grep -q 7391 "$OUT/cap_${cap}_full.json" && hit=yes
        say "cap $cap: FULL needle answered ${ts}s, found code: $hit, prompt $(json_num "$OUT/cap_${cap}_full.json" prompt_tokens) tok"
    fi
    stop_serve
done
say "ctx_cap (largest cap that loaded and answered): $(cat "$OUT/last_loaded" 2>/dev/null || echo none)"
[ "$FIRST" = 1 ] && say "NOTE: no cap loaded, so no bench numbers"
echo "@assay result ctx_cap_max=$(cat "$OUT/last_loaded" 2>/dev/null || echo 0)" | tee -a "$OUT/assay.txt"
if [ "$FIRST" = 1 ]; then echo "@assay done status=fail reason=no_cap_loaded" | tee -a "$OUT/assay.txt"; else echo "@assay done" | tee -a "$OUT/assay.txt"; fi
say "RESULT DONE"
touch "$OUT/SERVE_DONE"
