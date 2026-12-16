#!/bin/sh
# Red proof for tests/test_qwen4exp_engine.c: each mutation of the engine glue must make it FAIL.
# Mutates src/models/qwen4exp_serve.c in place, restores it on exit, and deletes the test binary
# before every build (make 3.81 skips an edit made in the same second as the last build).
# Usage: sh tests/host/qwen4exp_engine_red.sh [make vars...]
set -eu
MAKEVARS="$*"
FILE=src/models/qwen4exp_serve.c
BACKUP=build/qwen4exp_engine_red.c
mkdir -p build
cp -p "$FILE" "$BACKUP"
restore() { cp -p "$BACKUP" "$FILE"; rm -f tests/test_qwen4exp_engine; }
trap restore EXIT

fails=0
run_mutation() {   # name perl-expression
    name=$1; expr=$2
    restore
    perl -0pi -e "$expr" "$FILE"
    if cmp -s "$FILE" "$BACKUP"; then echo "red: $name: MUTATION DID NOT APPLY" >&2; exit 2; fi
    rm -f tests/test_qwen4exp_engine
    make -s $MAKEVARS tests/test_qwen4exp_engine >/dev/null 2>&1 || { echo "red: $name: build failed" >&2; exit 2; }
    if ./tests/test_qwen4exp_engine >/dev/null 2>&1; then
        echo "red: $name: STILL GREEN"; fails=$((fails + 1))
    else
        echo "red: $name: fails as it should"
    fi
}

run_mutation "a second state may take the sequence" 's/if \(e->owner\) \{/if (0) {/'
run_mutation "reset does not start over"           's/e->pos = 0;\n#ifdef USE_CUDA\n    if \(e->cuda\)\n        return pn_qwen4exp_cuda_reset\(e->cuda\);\n#endif\n    pn_qwen4exp_session_free\(e->cpu\);\n    e->cpu = pn_qwen4exp_session_new\(e->model, e->cap\);\n    return e->cpu \? 0 : -1;/e->pos = 0;\n    return 0;/'
run_mutation "forward ignores a drifted position"  's/if \(state->pos != e->pos\) \{/if (0) {/'
run_mutation "forward does not advance the state"  's/    e->pos\+\+;\n    state->pos\+\+;/    e->pos++;/'
run_mutation "forward accepts a foreign state"     's/state->kv_cache != e \|\| e->owner != state/0/'
restore
trap - EXIT
rm -f tests/test_qwen4exp_engine
make -s $MAKEVARS tests/test_qwen4exp_engine >/dev/null 2>&1
./tests/test_qwen4exp_engine >/dev/null 2>&1 || { echo "red: restored tree is NOT green" >&2; exit 1; }
test "$fails" -eq 0 && echo "qwen4exp_engine_red: PASS: every mutation fails the test" || { echo "qwen4exp_engine_red: FAIL: $fails mutations stayed green" >&2; exit 1; }
