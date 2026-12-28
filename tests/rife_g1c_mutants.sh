#!/bin/bash
# Red-proof for tests/rife_g1c_check.sh: each mutant removes one check from tests/rife_g1c.c; the test must fail on
# every one (the control mutant changes nothing and must pass). Same environment as the test (RIFE_GGUF, RIFE_A,
# RIFE_B); make variables of the build go after the script name. Run from the repo root after `make moltra`:
#   bash tests/rife_g1c_mutants.sh [USE_BLAS=1] [FOUNDRY=path]
set -u
[ -n "${RIFE_GGUF:-}" ] && [ -n "${RIFE_A:-}" ] && [ -n "${RIFE_B:-}" ] ||
    { echo "RIFE_GGUF / RIFE_A / RIFE_B unset"; exit 2; }
D=build/scratch/g1c_mutants
mkdir -p "$D"
fail=0
mut() {  # name sed-expression expect(pass|fail)
    sed "$2" tests/rife_g1c.c > "$D/rife_g1c.c"
    if [ "$3" = fail ] && cmp -s tests/rife_g1c.c "$D/rife_g1c.c"; then echo "$1: not applied"; fail=1; return; fi
    rm -f "$D/rife_g1c"
    make -s ${MAKE_VARS[@]+"${MAKE_VARS[@]}"} G1C_SRC="$D/rife_g1c.c" G1C_BIN="$D/rife_g1c" "$D/rife_g1c" \
        > "$D/make.txt" 2>&1 || { echo "$1: does not build"; tail -5 "$D/make.txt"; fail=1; return; }
    if G1C="$D/rife_g1c" bash tests/rife_g1c_check.sh > "$D/test.txt" 2>&1; then got=pass; else got=fail; fi
    if [ "$got" = "$3" ]; then echo "$1: $got (ok)"; else echo "$1: $got, expected $3"; fail=1; fi
}
MAKE_VARS=("$@")
mut control   's/x/x/' pass
mut ok_always 's/int ok = !s.bad\[k\] && s.psnr\[k\] >= min;/int ok = 1;/' fail
mut min_fixed 's/int ok = !s.bad\[k\] && s.psnr\[k\] >= min;/int ok = !s.bad[k] \&\& s.psnr[k] >= 50.0;/' fail
mut psnr_999  's/return se == 0.0 ? 999.0 :/return 1 ? 999.0 :/' fail
mut time_name 's/(int)lroundf(s->times\[i\] \* 100.0f)/(int)lroundf(s->times[0] * 100.0f)/' fail
mut exit_ok   's/return cases > 0 \&\& passed == cases ? 0 : 1;/return 0;/' fail
mut gt_time   's/fabsf(s->times\[i\] - 0.5f) < 1e-6f/fabsf(s->times[i] - 0.25f) < 1e-6f/' fail
mut gt_kind   's/const int large = strcmp(kind, "large") == 0;/const int large = 1;/' fail
mut gt_off    's/s.gtp\[k\] = -1.0;/s.gtp[k] = 0.0;/' fail
rm -rf "$D"
[ "$fail" = 0 ] && echo "all mutants behaved" || { echo "MUTANTS FAILED"; exit 1; }
