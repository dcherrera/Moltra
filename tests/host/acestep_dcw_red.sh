#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Red proof for tests/test_acestep_dcw.c: each mutation of the ACE-Step DCW correction, applied to a copy
# under build/acestep_dcw_red/, must make the test fail; the unmutated copy must pass.
# Usage: sh tests/host/acestep_dcw_red.sh
set -u
D=build/acestep_dcw_red
MUTANTS='
src/models/acestep_dcw.c|s/        s_low = t \* d->scaler;\n        s_high = \(1\.0f - t\) \* d->high_scaler;/        s_low = (1.0f - t) * d->scaler;\n        s_high = (1.0f - t) * d->high_scaler;/
src/models/acestep_dcw.c|s/s_high = \(1\.0f - t\) \* d->high_scaler;/s_high = (1.0f - t) * d->scaler;/
src/models/acestep_dcw.c|s/l\[c\] = h\[c\] = a\[c\] \* INV_SQRT2;/l[c] = a[c] * INV_SQRT2, h[c] = 0;/
src/models/acestep_dcw.c|s/a\[C \+ c\] = \(l\[c\] - h\[c\]\)/a[C + c] = (l[c] + h[c])/
src/models/acestep_dcw.c|s/h\[c\] = \(a\[c\] - b\[c\]\)/h[c] = (b[c] - a[c])/
src/models/acestep_dcw.c|s/xb\[i\] \+ s \* \(xb\[i\] - yb\[i\]\)/xb[i] - s * (xb[i] - yb[i])/
src/models/acestep_dcw.c|s/d->high_scaler = 0\.02f;/d->high_scaler = 0.05f;/
src/models/acestep_dcw.c|s/d->on_final = 1;/d->on_final = 0;/
'
copy_tree() {
    rm -rf "$D" && mkdir -p "$D"
    cp -R src tests Makefile "$D/"
    ln -s "$(pwd)/foundry" "$D/foundry"
    rm -f "$D/tests/test_acestep_dcw"   # never reuse a binary: make 3.81 skips same-second edits
}
build_and_run() {
    (cd "$D" && make -s tests/test_acestep_dcw >/dev/null 2>&1 && ./tests/test_acestep_dcw >/dev/null 2>&1)
}
copy_tree
if ! build_and_run; then echo "FAIL: the unmutated copy does not pass"; exit 1; fi
echo "ok:    unmutated copy passes"
fails=0
n=0
mkdir -p build
printf '%s\n' "$MUTANTS" > build/acestep_dcw_red.list
while IFS='|' read -r file sub; do
    [ -n "$file" ] || continue
    n=$((n + 1))
    copy_tree
    perl -0pi -e "$sub" "$D/$file"
    if cmp -s "$file" "$D/$file"; then echo "FAIL: mutant $n did not apply ($file)"; fails=$((fails + 1)); continue; fi
    if build_and_run; then echo "FAIL: mutant $n SURVIVED ($file: $sub)"; fails=$((fails + 1)); else echo "ok:    mutant $n killed ($file)"; fi
done < build/acestep_dcw_red.list
rm -rf "$D" build/acestep_dcw_red.list
[ "$fails" -eq 0 ] && echo "acestep_dcw_red: all $n mutants killed" || { echo "acestep_dcw_red: $fails FAILED"; exit 1; }
