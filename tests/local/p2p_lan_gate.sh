#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# tests/local/p2p_lan_gate.sh seed|get|stop — TensorSwarm Phase 7 gate across two machines on
# one LAN (the one-machine version is tests/test_local_p2p.c).
#   seed  (machine A) a fixture "HF" + a `pantheon local --p2p` that installs the model of
#         tests/local/fixtures/catalog_p2p.json from it, then seeds it; stays up
#   get   (machine B) a `pantheon local --p2p` with HF unreachable installs the model; prints
#         the tswarm byte counts and GATE PASS / GATE FAIL; stops its box
#   stop  stops what `seed` started (by the PIDs it saved)
# Both boxes use the real local discovery port (BEP 14, 6771) on the LAN. Build the box with
# `make LOCAL_TEST_CATALOG_KEY=1 pantheon` (it must trust the TEST catalog key).
# Env: PANTHEON (default ./pantheon), TSWARM (default: on PATH), WORK (default build/p2p_lan),
#      PORT (box, 18490), HF_PORT (fixture, 18491), P2P_PORT (seeding, 16881).
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
W=${WORK:-$ROOT/build/p2p_lan}
PANTHEON=${PANTHEON:-$ROOT/pantheon}
TSWARM=${TSWARM:-$(command -v tswarm)}
PORT=${PORT:-18490}
HF_PORT=${HF_PORT:-18491}
P2P_PORT=${P2P_PORT:-16881}
CAT="file://$ROOT/tests/local/fixtures/catalog_p2p.json"
REV=0123456789abcdef0123456789abcdef01234567
ID=p2p-mini
BOX="http://127.0.0.1:$PORT"

# blob <path> <size> <salt>: byte i = i * 31 + salt * 7 (the catalog pins the sha256).
blob() {
    LC_ALL=C awk -v n="$2" -v s="$3" 'BEGIN { for (i = 0; i < n; i++) printf "%c", (i * 31 + s * 7) % 256 }' > "$1"
}

wait_up() {
    for _ in $(seq 1 120); do
        curl -s -o /dev/null "$1" && return 0
        sleep 0.5
    done
    return 1
}

# start_box <dir> <hf base url>
start_box() {
    mkdir -p "$1/store"
    nohup "$PANTHEON" local --host 127.0.0.1 --port "$PORT" --state-dir "$1/state" --store "$1/store" \
        --no-mdns --allow-http --catalog-url "$CAT" --hf-base-url "$2" \
        --p2p --tswarm "$TSWARM" --p2p-port "$P2P_PORT" > "$1/serve.log" 2>&1 < /dev/null &
    echo $! > "$1/box.pid"
    wait_up "$BOX/" || { echo "box did not come up (see $1/serve.log)"; return 1; }
}

# install_model <dir>: pair, install, wait. Prints the final install state.
install_model() {
    code=$(tr -d '\n' < "$1/state/pair_code")
    key=$(curl -s -X POST "$BOX/local/pair" -d "{\"code\":\"$code\",\"label\":\"gate\"}" |
          sed -n 's/.*"key":"\([^"]*\)".*/\1/p')
    for _ in $(seq 1 60); do
        curl -s -H "Authorization: Bearer $key" "$BOX/local/catalog" | grep -q '"version":1' && break
        sleep 0.5
    done
    curl -s -o /dev/null -H "Authorization: Bearer $key" -X POST "$BOX/local/models/install" \
        -d "{\"catalog_id\":\"$ID\"}"
    state=unknown
    for _ in $(seq 1 600); do
        state=$(curl -s -H "Authorization: Bearer $key" "$BOX/local/models/install/$ID" |
                sed -n 's/.*"state":"\([a-z]*\)".*/\1/p')
        [ "$state" = done ] || [ "$state" = failed ] && break
        sleep 1
    done
    echo "$state"
}

stop_pid_file() {
    [ -f "$1" ] || return 0
    kill "$(cat "$1")" 2>/dev/null
    rm -f "$1"
}

case "${1:-}" in
seed)
    rm -rf "$W/a" "$W/www"
    mkdir -p "$W/www/teamide/test-fixtures/resolve/$REV"
    blob "$W/www/teamide/test-fixtures/resolve/$REV/p2p-mini.gguf" 9437307 5
    blob "$W/www/teamide/test-fixtures/resolve/$REV/p2p-mini.extra.json" 4096 6
    (cd "$ROOT" && make build/fixture_httpd > /dev/null) || exit 1
    nohup "$ROOT/build/fixture_httpd" "$HF_PORT" "$W/www" > "$W/httpd.log" 2>&1 < /dev/null &
    echo $! > "$W/httpd.pid"
    start_box "$W/a" "http://127.0.0.1:$HF_PORT" || exit 1
    echo "install: $(install_model "$W/a")"
    grep "tensorswarm:" "$W/a/serve.log"
    for _ in $(seq 1 60); do
        grep -q "seeding 2 installed file" "$W/a/serve.log" && break
        sleep 1
    done
    grep "seeding" "$W/a/serve.log" && echo "SEEDING on port $P2P_PORT; stop with: $0 stop"
    ;;
get)
    rm -rf "$W/b"
    start_box "$W/b" "http://127.0.0.1:1" || exit 1
    state=$(install_model "$W/b")
    echo "install: $state"
    grep "tensorswarm:\|tswarm get\|falling back" "$W/b/serve.log"
    peers=$(grep -c "tensorswarm: [1-9][0-9]* bytes from peers, 0 from web seeds" "$W/b/serve.log")
    stop_pid_file "$W/b/box.pid"
    if [ "$state" = done ] && [ "$peers" -eq 2 ]; then echo "GATE PASS"; else echo "GATE FAIL"; fi
    ;;
stop)
    stop_pid_file "$W/a/box.pid"
    stop_pid_file "$W/httpd.pid"
    ;;
*)
    echo "usage: $0 seed|get|stop" >&2
    exit 2
    ;;
esac
