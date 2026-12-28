#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# run_http_chunked_mutants.sh
#   Mutation reds for tests/test_http_chunked.c: break one piece of request-body reading at
#   a time (chunked decoding, the cap, the read timeout, 100-continue, framing checks, the
#   cap settings), rebuild the test (binary deleted first) and require it RED, naming the
#   checks that caught it. A run that hangs past 60 s is stopped by its own PID and counts
#   as not red. Every mutated file is restored byte for byte (checked with cmp) on exit,
#   whatever happens. Then the clean build must be GREEN again.
#
#   bash tests/run_http_chunked_mutants.sh [make args, e.g. FOUNDRY=../foundry]
#
#   Output: build/http_chunked_mutants/ (originals, per-mutant logs). Exit 0 = every
#   mutant red and the clean build green; 1 otherwise; 2 setup error.
#
#   Status: added with chunked request bodies.
#   Issues: None
#   Todo:   None
set -u

cd "$(dirname "$0")/.." || exit 2
OUT=build/http_chunked_mutants
FILES="src/serve/http_body.c src/serve/http_server.c"
mkdir -p "$OUT" || exit 2
for f in $FILES; do cp "$f" "$OUT/$(basename "$f").orig" || exit 2; done
restore() {
    for f in $FILES; do
        o="$OUT/$(basename "$f").orig"
        cmp -s "$f" "$o" || { cp "$o" "$f"; touch "$f"; }
    done
}
trap restore EXIT

build() {
    rm -f tests/test_http_chunked
    make -s "$@" tests/test_http_chunked >"$OUT/build.log" 2>&1
}

# Run the test, at most 60 s. Prints its exit code (124 = hung and stopped).
run_test() {
    ./tests/test_http_chunked >"$OUT/run.log" 2>&1 &
    local pid=$! i
    for i in $(seq 1 600); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.1
    done
    if kill -0 "$pid" 2>/dev/null; then
        [ "$pid" -gt 0 ] && kill "$pid"
        wait "$pid" 2>/dev/null
        echo 124
        return
    fi
    wait "$pid"
    echo $?
}

NOT_RED=0
N=0
mutant() {   # mutant FILE SED-EXPR
    local f="$1" expr="$2" o rc
    o="$OUT/$(basename "$f").orig"
    N=$((N + 1))
    sed -e "$expr" "$o" >"$f"
    if cmp -s "$f" "$o"; then
        echo "mutant $N NOT APPLIED: $expr"
        NOT_RED=$((NOT_RED + 1))
        return
    fi
    if ! build "${MAKE_ARGS[@]}"; then
        echo "mutant $N BUILD FAILED: $expr"
        NOT_RED=$((NOT_RED + 1))
    else
        rc=$(run_test)
        if [ "$rc" = "1" ]; then
            echo "mutant $N red: $(grep 'FAIL:' "$OUT/run.log" | sed 's/ (.*//;s/^ *FAIL: //' | tr '\n' '|')"
        else
            echo "mutant $N NOT RED (exit $rc): $expr"
            NOT_RED=$((NOT_RED + 1))
        fi
    fi
    cp "$o" "$f"
    touch "$f"
}

MAKE_ARGS=("$@")
B=src/serve/http_body.c
S=src/serve/http_server.c
mutant $S 's/int coding = te ? hs_transfer_coding(te) : 0;/int coding = 0;/'
mutant $B 's/if (size > max - total) { rc = HS_RD_BIG; goto fail; }/;/'
mutant $B 's/        if (timeout_ms > 0) {/        if (0) {/'
mutant $S 's/if (expect_continue \&\& len == body_offset)/if (0)/'
mutant $S 's/    header_end\[2\] = .\\0.;//'
mutant $B 's/if (c1 != .\\r. || c2 != .\\n.) {/if (0) {/'
mutant $B 's/ || !strchr(line, .:.)) { rc = HS_RD_BAD/) { rc = HS_RD_BAD/'
mutant $B 's/    if (\*p \&\& \*p != .;.) return -1;//'
mutant $B 's/    return codings == 1 ? 1 : -2;/    return 1;/'
mutant $B 's/            if (c != .\\n.) return HS_RD_BAD;//'
mutant $B 's/    if (p == line) return -1;//'
mutant $B 's/    v = HS_DEFAULT_MAX_BODY_BYTES;$/    v = 64 << 20;/'
mutant $B 's/    const char \*e = pn_env("MAX_BODY_MB");/    const char *e = NULL;/'
mutant $S 's/ssize_t n = hs_read_timed(client_fd, req->body + got, content_length - got,$/ssize_t n = hs_read_timed(client_fd, req->body + got, content_length - got, 0) + 0 * (/'
mutant $S 's/    if (content_length > max_body) {/    if (0) {/'

restore
for f in $FILES; do
    cmp -s "$f" "$OUT/$(basename "$f").orig" || { echo "RESTORE FAILED: $f"; exit 1; }
done
if ! build "${MAKE_ARGS[@]}" || [ "$(run_test)" != "0" ]; then
    echo "clean build NOT GREEN (see $OUT/run.log)"
    exit 1
fi
echo "clean build green; $((N - NOT_RED)) of $N mutants red"
[ "$NOT_RED" -eq 0 ]
