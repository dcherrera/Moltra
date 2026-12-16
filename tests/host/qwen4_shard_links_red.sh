#!/bin/sh
# Red proof for test_qwen4_shard_links in tests/test_local_download.c: each mutation of the shard /
# MTP companion rules and the engram lookup (src/local/model_store.c) must make the test FAIL.
# Restores the file on exit; deletes the binary before each build (make 3.81 skips same-second edits).
# Usage: sh tests/host/qwen4_shard_links_red.sh [make vars...]
set -eu
MAKEVARS="$*"
FILE=src/local/model_store.c
BACKUP=build/qwen4_shard_links_red.c
mkdir -p build
cp -p "$FILE" "$BACKUP"
restore() { cp -p "$BACKUP" "$FILE"; rm -f tests/test_local_download; }
trap restore EXIT

fails=0
run_mutation() {   # name perl-expression
    name=$1; expr=$2
    restore
    perl -0pi -e "$expr" "$FILE"
    if cmp -s "$FILE" "$BACKUP"; then echo "red: $name: MUTATION DID NOT APPLY" >&2; exit 2; fi
    rm -f tests/test_local_download
    make -s $MAKEVARS tests/test_local_download >/dev/null 2>&1 || { echo "red: $name: build failed" >&2; exit 2; }
    if ./tests/test_local_download >/dev/null 2>&1; then
        echo "red: $name: STILL GREEN"; fails=$((fails + 1))
    else
        echo "red: $name: fails as it should"
    fi
}

run_mutation "the engram shard is not linked"        's/fk > 1 &&/fk > 9 \&\&/'
run_mutation "a shard of another split is linked"    's/fn == wn &&/1 \&\&/'
run_mutation "the MTP file is not linked"            's/return strcmp\(file, fbase\) == 0 \? "\.mtp\.gguf" : NULL;/return NULL;/'
run_mutation "the engram path ignores a missing file" 's/ \|\| access\(out, R_OK\) != 0\) \? -1 : 0;/) ? -1 : 0;/'
run_mutation "the engram link uses the wrong suffix" 's/\.shard00002\.gguf", \(int\)/.shard00009.gguf", (int)/'
restore
trap - EXIT
rm -f tests/test_local_download
make -s $MAKEVARS tests/test_local_download >/dev/null 2>&1
./tests/test_local_download >/dev/null 2>&1 || { echo "red: restored tree is NOT green" >&2; exit 1; }
test "$fails" -eq 0 && echo "qwen4_shard_links_red: PASS: every mutation fails the test" || { echo "qwen4_shard_links_red: FAIL: $fails mutations stayed green" >&2; exit 1; }
