#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Red proof for tests/test_acestep_lm_fsm.c: each mutation, applied to a copy under build/acestep_lm_fsm_red/, must make
# the test fail; the unmutated copy must pass.
# Usage: sh tests/host/acestep_lm_fsm_red.sh
set -u
D=build/acestep_lm_fsm_red
MUTANTS='
src/models/acestep_lm_fsm.c|s/"%s %s\\n", FIELD_NAME\[f\], value/"%s%s\\n", FIELD_NAME[f], value/
src/models/acestep_lm_fsm.c|s/f == PN_ACE_F_BPM \? 300 : 600/f == PN_ACE_F_BPM ? 999 : 600/
src/models/acestep_lm_fsm.c|s/f == PN_ACE_F_BPM \? 30 : 10/f == PN_ACE_F_BPM ? 30 : 1/
src/models/acestep_lm_fsm.c|s/v < PN_ACE_TOK_CODE0 \+ PN_ACE_TOK_CODES && v < m->vocab; v\+\+\)/v < PN_ACE_TOK_CODE0; v++)/
src/models/acestep_lm_fsm.c|s/t\[0\] == . . \|\| t\[0\] == /t[0] == /
src/models/acestep_lm_fsm.c|s/if \(f == PN_ACE_F_BPM && m->skip_caption\)/if (0)/
src/models/acestep_lm_fsm.c|s/if \(m->inject_pos < m->inject\.n\) \{\n        only\(/if (0) {\n        only(/
src/models/acestep_lm_fsm.c|s/only\(m, logits, PN_ACE_TOK_THINK_END\);/only(m, logits, PN_ACE_TOK_IM_END);/
src/models/acestep_lm_prompt.c|s/"user\\n" PN_ACE_LM_NEGATIVE/"user\\n"/
src/models/acestep_lm_prompt.c|s/: strdup\("\\n"\);/: strdup("");/
src/models/acestep_lm_prompt.c|s/\? k - 2 : k\)/? k : k)/
src/models/acestep_lm_prompt.c|s/if \(col > 80\)/if (col > 60)/
src/models/acestep_lm_prompt.c|s/instrumental \? "unknown" : in->language/in->language/
src/models/acestep_lm_prompt.c|s/\(!out->language \|\| strcmp\(out->language, "unknown"\) == 0\)/(!out->language)/
src/models/acestep_lm_prompt.c|s/if \(v && \*v && !\*dst\)/if (v \&\& *v)/
src/models/acestep_lm.c|s/if \(i > 0 && cum >= top_p\)/if (i > 1 \&\& cum >= top_p)/
src/models/acestep_lm.c|s/if \(lg\[i\] < thr\)/if (lg[i] < thr - 10.0f)/
'
copy_tree() {
    rm -rf "$D" && mkdir -p "$D"
    cp -R src tests Makefile "$D/"
    ln -s "$(pwd)/foundry" "$D/foundry"
    rm -f "$D/tests/test_acestep_lm_fsm"   # never reuse a binary: make 3.81 skips same-second edits
}
build_and_run() {
    (cd "$D" && make -s tests/test_acestep_lm_fsm >/dev/null 2>&1 && ./tests/test_acestep_lm_fsm >/dev/null 2>&1)
}
copy_tree
if ! build_and_run; then echo "FAIL: the unmutated copy does not pass"; exit 1; fi
echo "ok:    unmutated copy passes"
fails=0
n=0
mkdir -p build
printf '%s\n' "$MUTANTS" > build/acestep_lm_fsm_red.list
while IFS='|' read -r file sub; do
    [ -n "$file" ] || continue
    n=$((n + 1))
    copy_tree
    perl -0pi -e "$sub" "$D/$file"
    if cmp -s "$file" "$D/$file"; then echo "FAIL: mutant $n did not apply ($file)"; fails=$((fails + 1)); continue; fi
    if build_and_run; then echo "FAIL: mutant $n SURVIVED ($file: $sub)"; fails=$((fails + 1)); else echo "ok:    mutant $n killed ($file)"; fi
done < build/acestep_lm_fsm_red.list
rm -rf "$D" build/acestep_lm_fsm_red.list
[ "$fails" -eq 0 ] && echo "acestep_lm_fsm_red: all $n mutants killed" || { echo "acestep_lm_fsm_red: $fails FAILED"; exit 1; }
