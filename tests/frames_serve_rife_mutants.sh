#!/bin/bash
# Red-proof for tests/test_frames_serve_rife: each mutant breaks a copy of src/serve/frames_engine.c (the
# engine's frames backend), built in its place (FRAMES_ENGINE_SRC); the test must fail on every one (the
# control mutant changes nothing and must pass). Run from the repo root (same make variables as the build):
#   FOUNDRY=<foundry> bash tests/frames_serve_rife_mutants.sh
set -u
ulimit -u $(($(ps -A | wc -l) + 200))
F=${FOUNDRY:-foundry}
D=build/scratch/frames_serve_rife_mutants
T=test_frames_serve_rife
mkdir -p "$D"
fail=0
mut() {  # name sed-expression expect(pass|fail)
    sed "$2" src/serve/frames_engine.c > "$D/frames_engine.c"
    if [ "$3" = fail ] && cmp -s src/serve/frames_engine.c "$D/frames_engine.c"; then echo "$1: not applied"; fail=1; return; fi
    rm -f "tests/$T"
    make -s FOUNDRY="$F" FRAMES_ENGINE_SRC="$D/frames_engine.c" "tests/$T" > "$D/make.txt" 2>&1 \
        || { echo "$1: does not build"; tail -5 "$D/make.txt"; fail=1; return; }
    if "./tests/$T" > "$D/run.txt" 2>&1; then got=pass; else got=fail; fi
    if [ "$got" = "$3" ]; then echo "$1: $got (ok)"; else echo "$1: $got, expected $3"; fail=1; fi
}
mut control 's/x/x/' pass
mut caps    's/(pn_model_caps(model) \& PN_CAP_INTERPOLATE) != 0/0/' fail
mut order   's/{ opts->rgb0, opts->rgb1,/{ opts->rgb1, opts->rgb0,/' fail
mut times   's/opts->times, opts->n_times,/opts->times + 1, opts->n_times - 1,/' fail
mut scale   's/^                         opts->scale };/                         1.0f };/' fail
rm -f "tests/$T"
make -s FOUNDRY="$F" "tests/$T" > /dev/null 2>&1 || { echo "clean rebuild failed"; fail=1; }
rm -rf "$D"
[ "$fail" = 0 ] && echo "all mutants behaved" || { echo "MUTANTS FAILED"; exit 1; }
