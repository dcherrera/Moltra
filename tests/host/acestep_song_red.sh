#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Red proof for tests/test_acestep_song.c: each mutation, applied to a copy under build/acestep_song_red/, must make
# the test fail; the unmutated copy must pass.
# Usage: sh tests/host/acestep_song_red.sh [make flags, e.g. PORTABLE=1 USE_BLAS=1]
set -u
D=build/acestep_song_red
MUTANTS='
src/models/acestep_cli.c|s/r->codes = \*codes, r->plan = 0;/r->codes = *codes;/
src/models/acestep_cli.c|s/v >= PN_ACE_LM_CODES_ALLOWED/v > PN_ACE_LM_CODES_ALLOWED/
src/models/acestep_cli.c|s/e == p \|\| v < 0 \|\|/e == p ||/
src/models/acestep_cli.c|s/if \(e == p \|\| /if (/
src/models/acestep_cli.c|s/ \|\| \(\*e && \*e != .,.\)\)/)/
src/models/acestep_cli.c|s/c\[k\+\+\] = \(int\)v;/c[0] = (int)v, k++;/
src/models/acestep_cli.c|s/"audio_codes"/"codes"/
src/models/acestep_cli.c|s/if \(s && pn_acestep_dcw_mode_parse/if (s \&\& 0 \&\& pn_acestep_dcw_mode_parse/
src/models/acestep_cli.c|s/"dcw_scaler"/"dcw_scale"/
src/models/acestep_cli.c|s/"dcw_high_scaler"/"dcw_scaler"/
src/models/acestep_cli.c|s/\{ "off", "low", "high", "double", "pix" \}/{ "off", "high", "low", "double", "pix" }/
src/models/acestep_cli.c|s/r->lm\.seed = r->sample\.seed = \(uint64_t\)/r->sample.seed = (uint64_t)/
'
copy_tree() {
    rm -rf "$D" && mkdir -p "$D"
    cp -R src tests include tools Makefile "$D/"
    ln -s "$(pwd)/foundry" "$D/foundry"
    ln -s "$(pwd)/third_party" "$D/third_party"
    rm -f "$D/tests/test_acestep_song"   # never reuse a binary: make 3.81 skips same-second edits
}
build_and_run() {
    (cd "$D" && make -s -j4 "$@" tests/test_acestep_song >/dev/null 2>&1 && ./tests/test_acestep_song >/dev/null 2>&1)
}
copy_tree
if ! build_and_run "$@"; then echo "FAIL: the unmutated copy does not pass"; exit 1; fi
echo "ok:    unmutated copy passes"
fails=0
n=0
mkdir -p build
printf '%s\n' "$MUTANTS" > build/acestep_song_red.list
while IFS='|' read -r file sub; do
    [ -n "$file" ] || continue
    n=$((n + 1))
    copy_tree
    perl -0pi -e "$sub" "$D/$file"
    if cmp -s "$file" "$D/$file"; then echo "FAIL: mutant $n did not apply ($file)"; fails=$((fails + 1)); continue; fi
    if build_and_run "$@"; then echo "FAIL: mutant $n SURVIVED ($file: $sub)"; fails=$((fails + 1)); else echo "ok:    mutant $n killed ($file)"; fi
done < build/acestep_song_red.list
rm -rf "$D" build/acestep_song_red.list
[ "$fails" -eq 0 ] && echo "acestep_song_red: all $n mutants killed" || { echo "acestep_song_red: $fails FAILED"; exit 1; }
