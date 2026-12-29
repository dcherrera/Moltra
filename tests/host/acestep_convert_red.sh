#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Red proof for tests/test_acestep_convert.c: each mutation of the ACE-Step converter, applied to a copy of
# the sources under build/acestep_convert_red/, must make the test fail; the unmutated copy must pass.
# Usage: sh tests/host/acestep_convert_red.sh
set -u
D=build/acestep_convert_red
MUTANTS='
src/convert/acestep_convert_dit.c|s/out\[ti \* SILENCE_CH \+ ch\] = src\[ch \* SILENCE_T \+ ti\]/out[ti * SILENCE_CH + ch] = src[ti * SILENCE_CH + ch]/
src/convert/acestep_convert_dit.c|s/info->dtype == FS_DTYPE_BF16 && info->ndim >= 1/info->ndim >= 1/
src/convert/acestep_convert_vae.c|s/\/ sqrt\(ss\)/\/ ss/
src/convert/acestep_convert_vae.c|s/        if \(ends_with\(name, "weight_g"\)\)\n            continue;\n//
src/convert/acestep_convert_qwen3.c|s/\{"mlp.down_proj.weight", "ffn_down.weight"\}/{"mlp.down_proj.weight", "ffn_up.weight"}/
src/convert/acestep_convert_qwen3.c|s/ \|\|\n        !jr_as_bool\(jr_object_get\(p->cfg, "tie_word_embeddings"\), false\)\)/)/
src/convert/acestep_convert.c|s/info->shape\[info->ndim - 1 - d\]/info->shape[d]/
src/convert/acestep_convert.c|s/"moltra.source.sha256", sums, \(uint64_t\)s->n\)/"moltra.source.sha256", sums, (uint64_t)s->n - 1)/
'
copy_tree() {
    rm -rf "$D" && mkdir -p "$D/build"
    cp -R src tests Makefile "$D/"
    ln -s "$(pwd)/foundry" "$D/foundry"
    rm -f "$D/tests/test_acestep_convert"   # never reuse a binary: make 3.81 skips same-second edits
}
build_and_run() {   # 0 when the test passes
    (cd "$D" && make -s tests/test_acestep_convert >/dev/null 2>&1 && ./tests/test_acestep_convert >/dev/null 2>&1)
}
copy_tree
if ! build_and_run; then echo "FAIL: the unmutated copy does not pass"; exit 1; fi
echo "ok:    unmutated copy passes"
fails=0
n=0
printf '%s\n' "$MUTANTS" > build/acestep_convert_red.list
while IFS='|' read -r file sub; do
    [ -n "$file" ] || continue
    n=$((n + 1))
    copy_tree
    perl -0pi -e "$sub" "$D/$file"
    if cmp -s "$file" "$D/$file"; then echo "FAIL: mutant $n did not apply ($file)"; fails=$((fails + 1)); continue; fi
    if build_and_run; then echo "FAIL: mutant $n SURVIVED ($file: $sub)"; fails=$((fails + 1)); else echo "ok:    mutant $n killed ($file)"; fi
done < build/acestep_convert_red.list
rm -rf "$D" build/acestep_convert_red.list
[ "$fails" -eq 0 ] && echo "acestep_convert_red: all $n mutants killed" || { echo "acestep_convert_red: $fails FAILED"; exit 1; }
