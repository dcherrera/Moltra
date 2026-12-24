#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Red proof for tests/test_acestep_sample.c: each mutation of the ACE-Step sampler, applied to a copy
# under build/acestep_sample_red/, must make the test fail; the unmutated copy must pass.
# Usage: sh tests/host/acestep_sample_red.sh
set -u
D=build/acestep_sample_red
MUTANTS='
src/models/acestep_sample.c|s/o->context_after && i >= o->switch_step/o->context_after \&\& i > o->switch_step/
src/models/acestep_sample.c|s/pn_diff_rng_randn\(&g, x, n, 1\);/pn_diff_rng_randn(\&g, x, n, 0);/
src/models/acestep_sample.c|s/memcpy\(xin \+ \(size_t\)f \* w, context/memcpy(xin + (size_t)f * w + oc, context/
src/models/acestep_sample.c|s/pn_diff_flow_x0\(den, x, v, n, t\);/pn_diff_flow_x0(den, x, v, n, s.sigma[i + 1]);/
src/models/acestep_sample.c|s/pn_ace_dcw_apply\(&o->dcw, x, den, T, oc, t, scratch\)/pn_ace_dcw_apply(\&o->dcw, x, den, T, oc, s.sigma[i + 1], scratch)/
src/models/acestep_sample.c|s/pn_diff_flow_x0\(x0, x, v, n, t\);/memcpy(x0, x, sizeof(float) * n);/
src/models/acestep_sample.c|s/o->shift = 3\.0f;/o->shift = 1.0f;/
src/models/acestep_sample.c|s/on_step\(i \+ 1, s.n, user\) != 0/on_step(i, s.n, user) != 0/
'
copy_tree() {
    rm -rf "$D" && mkdir -p "$D"
    cp -R src tests Makefile "$D/"
    ln -s "$(pwd)/foundry" "$D/foundry"
    rm -f "$D/tests/test_acestep_sample"   # never reuse a binary: make 3.81 skips same-second edits
}
build_and_run() {
    (cd "$D" && make -s tests/test_acestep_sample >/dev/null 2>&1 && ./tests/test_acestep_sample >/dev/null 2>&1)
}
copy_tree
if ! build_and_run; then echo "FAIL: the unmutated copy does not pass"; exit 1; fi
echo "ok:    unmutated copy passes"
fails=0
n=0
mkdir -p build
printf '%s\n' "$MUTANTS" > build/acestep_sample_red.list
while IFS='|' read -r file sub; do
    [ -n "$file" ] || continue
    n=$((n + 1))
    copy_tree
    perl -0pi -e "$sub" "$D/$file"
    if cmp -s "$file" "$D/$file"; then echo "FAIL: mutant $n did not apply ($file)"; fails=$((fails + 1)); continue; fi
    if build_and_run; then echo "FAIL: mutant $n SURVIVED ($file: $sub)"; fails=$((fails + 1)); else echo "ok:    mutant $n killed ($file)"; fi
done < build/acestep_sample_red.list
rm -rf "$D" build/acestep_sample_red.list
[ "$fails" -eq 0 ] && echo "acestep_sample_red: all $n mutants killed" || { echo "acestep_sample_red: $fails FAILED"; exit 1; }
