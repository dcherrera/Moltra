#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Red proof for tests/test_acestep_lm.c: each mutation, applied to a copy under build/acestep_lm_red/, must make
# the test fail; the unmutated copy must pass.
# Usage: sh tests/host/acestep_lm_red.sh
set -u
D=build/acestep_lm_red
MUTANTS='
src/models/acestep_lm.c|s/const uint32_t u = \(uint32_t\)w\[j\] << 16;/const uint32_t u = (uint32_t)w[j] << 15;/
src/models/acestep_lm.c|s/out\[i\] = \(acc\[0\] \+ acc\[1\]\) \+ \(acc\[2\] \+ acc\[3\]\);/out[i] = (acc[0] + acc[1]) + acc[2];/
src/models/acestep_lm.c|s/rows\[1 \+ i\] = PN_ACE_TOK_CODE0 \+ i;/rows[1 + i] = PN_ACE_TOK_CODE0 + i + 1;/
src/models/acestep_lm.c|s/\(int\)\(meta->duration_s \* PN_ACE_LM_CODES_PER_SECOND\)/(int)(meta->duration_s * PN_ACE_LM_CODES_PER_SECOND) + 1/
src/models/acestep_lm.c|s/pn_ace_rng_seed\(&rng, o->seed\);\n    const int use_cfg/pn_ace_rng_seed(\&rng, 1);\n    const int use_cfg/
src/models/acestep_lm.c|s/if \(!has_all_metas\(meta\)\)/if (0)/
src/models/acestep_lm.c|s/if \(cancel && cancel\(user\)\) \{\n            rc = -2;/if (0) {\n            rc = -2;/g
src/models/acestep_lm.c|s/out\[i\] = k > 0 \? k - 1 : 0;/out[i] = k > 0 ? k : 0;/
'
copy_tree() {
    rm -rf "$D" && mkdir -p "$D"
    cp -R src tests Makefile "$D/"
    ln -s "$(pwd)/foundry" "$D/foundry"
    rm -f "$D/tests/test_acestep_lm"   # never reuse a binary: make 3.81 skips same-second edits
}
build_and_run() {
    (cd "$D" && make -s tests/test_acestep_lm >/dev/null 2>&1 && ./tests/test_acestep_lm >/dev/null 2>&1)
}
copy_tree
if ! build_and_run; then echo "FAIL: the unmutated copy does not pass"; exit 1; fi
echo "ok:    unmutated copy passes"
fails=0
n=0
mkdir -p build
printf '%s\n' "$MUTANTS" > build/acestep_lm_red.list
while IFS='|' read -r file sub; do
    [ -n "$file" ] || continue
    n=$((n + 1))
    copy_tree
    perl -0pi -e "$sub" "$D/$file"
    if cmp -s "$file" "$D/$file"; then echo "FAIL: mutant $n did not apply ($file)"; fails=$((fails + 1)); continue; fi
    if build_and_run; then echo "FAIL: mutant $n SURVIVED ($file: $sub)"; fails=$((fails + 1)); else echo "ok:    mutant $n killed ($file)"; fi
done < build/acestep_lm_red.list
rm -rf "$D" build/acestep_lm_red.list
[ "$fails" -eq 0 ] && echo "acestep_lm_red: all $n mutants killed" || { echo "acestep_lm_red: $fails FAILED"; exit 1; }
