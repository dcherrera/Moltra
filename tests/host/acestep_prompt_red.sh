#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Red proof for tests/test_acestep_prompt.c: each mutation of the ACE-Step prompt / FSQ code, applied to a copy
# under build/acestep_prompt_red/, must make the test fail; the unmutated copy must pass.
# Usage: sh tests/host/acestep_prompt_red.sh
set -u
D=build/acestep_prompt_red
MUTANTS='
src/models/acestep_prompt.c|s/in->from_codes \? PN_ACE_INSTR_FROM_CODES : PN_ACE_INSTR_TEXT2MUSIC/in->from_codes ? PN_ACE_INSTR_TEXT2MUSIC : PN_ACE_INSTR_FROM_CODES/
src/models/acestep_prompt.c|s/inst \|\| !in->language/!in->language/
src/models/acestep_prompt.c|s/\(int\)in->duration_s\)/(int)(in->duration_s + 0.5))/
src/models/acestep_prompt.c|s/<\|endoftext\|>\\n",/<|endoftext|>",/
src/models/acestep_fsq.c|s/0\.142857194f/0.142857134f/
src/models/acestep_fsq.c|s/digit = \(code \/ stride\) % levels/digit = (code \/ (64000 \/ stride \/ levels)) % levels/
src/models/acestep_fsq.c|s/code >= 0 && code < PN_ACE_FSQ_CODES \? code/code >= 0 \&\& code < 65535 ? code/
'
copy_tree() {
    rm -rf "$D" && mkdir -p "$D"
    cp -R src tests Makefile "$D/"
    ln -s "$(pwd)/foundry" "$D/foundry"
    rm -f "$D/tests/test_acestep_prompt"   # never reuse a binary: make 3.81 skips same-second edits
}
build_and_run() {
    (cd "$D" && make -s tests/test_acestep_prompt >/dev/null 2>&1 && ./tests/test_acestep_prompt >/dev/null 2>&1)
}
copy_tree
if ! build_and_run; then echo "FAIL: the unmutated copy does not pass"; exit 1; fi
echo "ok:    unmutated copy passes"
fails=0
n=0
mkdir -p build
printf '%s\n' "$MUTANTS" > build/acestep_prompt_red.list
while IFS='|' read -r file sub; do
    [ -n "$file" ] || continue
    n=$((n + 1))
    copy_tree
    perl -0pi -e "$sub" "$D/$file"
    if cmp -s "$file" "$D/$file"; then echo "FAIL: mutant $n did not apply ($file)"; fails=$((fails + 1)); continue; fi
    if build_and_run; then echo "FAIL: mutant $n SURVIVED ($file: $sub)"; fails=$((fails + 1)); else echo "ok:    mutant $n killed ($file)"; fi
done < build/acestep_prompt_red.list
rm -rf "$D" build/acestep_prompt_red.list
[ "$fails" -eq 0 ] && echo "acestep_prompt_red: all $n mutants killed" || { echo "acestep_prompt_red: $fails FAILED"; exit 1; }
