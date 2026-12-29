#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# dc_gateway_mutations.sh
#   Mutation reds for datacenter gateway serving: each mutation puts back one pre-fix
#   behaviour (or breaks one guard) and must turn its host test red. A mutation whose
#   text is not found exactly once fails the run (a stale anchor proves nothing). Every
#   file is restored byte for byte (cmp) from the copy taken before mutating, given a
#   new mtime and its object deleted, so no mutant object survives into a later build.
#
#   Run from anywhere: bash tests/mutations/dc_gateway_mutations.sh
#   The non-streaming disconnect test loads a model: set PANTHEON_TEST_MODEL (and on
#   macOS run this through foundry's metal/run_guarded.sh) to include it.
#
#   Output: build/dc-gateway-mutants/ (per-mutant logs). Exit 0 = every mutation applied
#   and red, every restored test green; 1 otherwise; 2 setup error.
#
#   Status: port of the former dc_gateway_mutations.py.
#   Issues: None
#   Todo:   None
#
set -u

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT" || exit 2
OUT=$ROOT/build/dc-gateway-mutants
mkdir -p "$OUT/orig" || exit 2

OC=src/serve/openai_chat.c
TC=src/serve/tool_calling.c
BS=src/serve/batch_sched.c
GM=src/serve/gateway_mode.c
GA=src/serve/gateway_auth.c
T_CHAT=tests/test_chat_request
T_GW=tests/test_gateway_mode
T_BS=tests/test_prefix_cache_sys
T_DISC=tests/test_serve_nonstream_disconnect

survivors=0
TESTS_USED=()
SAVED=()  # "original|copy" pairs, restored on exit whatever happens

restore_all() {
    local pair
    for pair in "${SAVED[@]+"${SAVED[@]}"}"; do
        cp "${pair#*|}" "${pair%%|*}"
        rm -f "build/lib/${pair%%|*}.o"
    done
}
trap restore_all EXIT

# Replace MUT_OLD with MUT_NEW in $1, literally. Exit 3 unless MUT_OLD occurs exactly once.
replace_once() {
    perl -e '
        my ($f) = @ARGV;
        my ($old, $new) = @ENV{qw(MUT_OLD MUT_NEW)};
        open(my $h, "<", $f) or exit 2;
        my $s = do { local $/; <$h> };
        close($h);
        my ($n, $at) = (0, 0);
        while (($at = index($s, $old, $at)) >= 0) { $n++; $at += length($old); }
        exit 3 unless $n == 1;
        substr($s, index($s, $old), length($old)) = $new;
        open($h, ">", $f) or exit 2;
        print $h $s;
        close($h) or exit 2;
    ' "$1"
}

# run <test> <log>: build from scratch and run. 0 = green, 1 = red, 2 = skipped, 3 = no build.
run() {
    local test=$1 log=$2
    rm -f "$test"
    make -s USE_BLAS=1 USE_THREADS=1 "$test" > "$log.build" 2>&1 || return 3
    "./$test" > "$log" 2>&1
    local rc=$?
    grep -q SKIP "$log" && return 2
    [ "$rc" = 0 ] && return 0
    return 1
}

# The last non-blank line of a test log, colours stripped.
last_line() {
    sed $'s/\x1b\[[0-9;]*m//g' "$1" | grep -v '^[[:space:]]*$' | tail -1 | cut -c1-120
}

# mutant <name> <file> <old> <new> <test>
mutant() {
    local name=$1 file=$2 old=$3 new=$4 test=$5 saved log rc
    if [ "$test" = "$T_DISC" ] && [ -z "${PANTHEON_TEST_MODEL:-}" ]; then
        printf '%-36s SKIPPED (set PANTHEON_TEST_MODEL)\n' "$name"
        return
    fi
    case " ${TESTS_USED[*]-} " in *" $test "*) ;; *) TESTS_USED+=("$test") ;; esac
    saved=$OUT/orig/${file//\//_}
    log=$OUT/$(printf '%s' "$name" | tr -c 'A-Za-z0-9_-' '_').log
    cp -p "$file" "$saved" || exit 2
    SAVED+=("$file|$saved")
    MUT_OLD=$old MUT_NEW=$new replace_once "$file"
    rc=$?
    if [ "$rc" != 0 ]; then
        printf '%-36s PATTERN NOT FOUND (exactly once) in %s\n' "$name" "$file"
        survivors=$((survivors + 1))
        return
    fi
    rm -f "build/lib/$file.o"
    run "$test" "$log"
    rc=$?
    cp "$saved" "$file"
    cmp -s "$file" "$saved" || { echo "restore of $file failed" >&2; exit 2; }
    rm -f "build/lib/$file.o"
    case $rc in
        1) printf '%-36s RED      %s\n' "$name" "$(last_line "$log")" ;;
        0) printf '%-36s NOT RED  %s\n' "$name" "$(last_line "$log")"
           survivors=$((survivors + 1)) ;;
        2) printf '%-36s SKIPPED (no model)\n' "$name" ;;
        *) printf '%-36s BUILD FAIL (%s.build)\n' "$name" "$log"
           survivors=$((survivors + 1)) ;;
    esac
}

mutant "completion id from rand()" "$OC" \
    'pn_request_id_new("chatcmpl-", buf, len);' \
    'snprintf(buf, len, "chatcmpl-%08x", (unsigned)rand());' "$T_CHAT"
mutant "tool-call id from rand()" "$TC" \
    'pn_request_id_new("call_", buf, len);' \
    'snprintf(buf, len, "call_%08x", (unsigned)rand());' "$T_GW"
mutant "usage chunk per choice" "$OC" \
    $'    stream_finish_choice(sc, req, res, rc);\n    if (rc != 0)' \
    $'    stream_finish_choice(sc, req, res, rc);\n    if (req->include_usage)\n        send_usage_chunk(sc, res);\n    if (rc != 0)' \
    "$T_CHAT"
mutant "no usage before unload error" "$OC" \
    $'        sc->end_reason = "model_unloaded";\n        if (req->include_usage)\n            stream_send_usage_once(sc);\n' \
    $'        sc->end_reason = "model_unloaded";\n' "$T_CHAT"
mutant "second [DONE] on over-budget" "$OC" \
    $'             kv_used, kv_cap);\n    hs_send_sse(client_fd, json);\n}' \
    $'             kv_used, kv_cap);\n    hs_send_sse(client_fd, json);\n    hs_end_sse(client_fd);\n}' \
    "$T_CHAT"
mutant "json_schema not refused" "$OC" \
    '    if (req->wants_json_schema) {' '    if (0) {' "$T_CHAT"
mutant "media parts not flagged" "$OC" \
    $'                req->has_media_parts = true;\n' '' "$T_CHAT"
mutant "seats not evictable" "$BS" \
    $'    if (!sched->sessions_evictable)\n        return false;\n    pthread_mutex_unlock' \
    $'    if (1)\n        return false;\n    pthread_mutex_unlock' "$T_BS"
mutant "queued waiter ignores its client" "$BS" \
    '        if (alive && !alive(alive_ud)) {' '        if (0) {' "$T_BS"
mutant "gateway routes every POST" "$GM" \
    '        return path_is(path, "/v1/chat/completions") || path_is(path, "/v1/embeddings");' \
    '        return true;' "$T_GW"
mutant "gateway routes every GET" "$GM" \
    $'        return path_is(path, "/v1/models") || path_is(path, "/health/live") ||\n               path_is(path, "/health/ready");' \
    '        return true;' "$T_GW"
mutant "key matches a prefix" "$GA" \
    '    return diff == 0 && plen == key->len;' '    return diff == 0;' "$T_GW"
mutant "tenant ':' allowed" "$GM" \
    "c == '.' || c == '_' || c == '-';" "c == '.' || c == '_' || c == '-' || c == ':';" "$T_GW"
mutant "non-stream turn ignores its client" "$OC" \
    'oai_turn_abort_ctx turn_abort = { .client_fd = &client_fd, .entry = entry };' \
    'oai_turn_abort_ctx turn_abort = { .client_fd = NULL, .entry = entry };' "$T_DISC"

restore_all
trap - EXIT
for t in "${TESTS_USED[@]}"; do
    run "$t" "$OUT/restored_${t##*/}.log"
    rc=$?
    if [ "$rc" = 0 ]; then
        printf 'restored %s: GREEN  %s\n' "$t" "$(last_line "$OUT/restored_${t##*/}.log")"
    else
        printf 'restored %s: NOT GREEN (rc %s, %s)\n' "$t" "$rc" "$OUT/restored_${t##*/}.log"
        survivors=$((survivors + 1))
    fi
done
[ "$survivors" = 0 ] && echo "ALL MUTANTS RED, RESTORED GREEN"
exit $((survivors ? 1 : 0))
