#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Red proof for tests/test_acestep_te.c: each mutation of the ACE-Step text encoder, applied to a copy
# under build/acestep_te_red/, must make the test fail; the unmutated copy must pass.
# Usage: sh tests/host/acestep_te_red.sh [make vars, e.g. PORTABLE=1 USE_BLAS=1]
set -u
D=build/acestep_te_red
MUTANTS='
src/models/llama_view.c|s/const int bf16 = o->format == PN_LLAMA_VIEW_BF16 && matrix && t->type == GGUF_QUANT_BF16;/const int bf16 = 0;/
src/models/llama_view.c|s/memcpy\(dst, data, \(size_t\)n \* 2\);/memcpy(dst, data, (size_t)(n - 1) * 2);/
src/models/llama.c|s/        case GGUF_QUANT_BF16:   \/\*/        \/*/
src/models/acestep_te.c|s/for \(int r = 0; !rc && r < n; r\+\+\)/for (int r = 0; !rc \&\& r < 0; r++)/
src/models/acestep_te.c|s/out\[nt\] = \(uint32_t\)te->end_id;/out[nt] = 0;/
src/models/acestep_te.c|s/nt = max - 1;/nt = max;/
src/models/acestep_te.c|s/pn_llama_hidden_rows\(te->model, ids, n, 0, st, out\)/pn_llama_hidden_rows(te->model, ids, n, 1, st, out)/
src/models/acestep_te.c|s/x\[i\] = x\[i\] \* k \* te->out_norm\[i\];/x[i] = x[i] * k;/
'
copy_tree() {
    rm -rf "$D" && mkdir -p "$D"
    cp -R src tests include tools Makefile "$D/"
    ln -s "$(pwd)/foundry" "$D/foundry"
    ln -s "$(pwd)/third_party" "$D/third_party"
    rm -f "$D/tests/test_acestep_te"   # never reuse a binary: make 3.81 skips same-second edits
}
build_and_run() {
    (cd "$D" && make -s -j4 "$@" tests/test_acestep_te >/dev/null 2>&1 && ./tests/test_acestep_te >/dev/null 2>&1)
}
copy_tree
if ! build_and_run "$@"; then echo "FAIL: the unmutated copy does not pass"; exit 1; fi
echo "ok:    unmutated copy passes"
fails=0
n=0
mkdir -p build
printf '%s\n' "$MUTANTS" > build/acestep_te_red.list
while IFS='|' read -r file sub; do
    [ -n "$file" ] || continue
    n=$((n + 1))
    copy_tree
    perl -0pi -e "$sub" "$D/$file"
    if cmp -s "$file" "$D/$file"; then echo "FAIL: mutant $n did not apply ($file)"; fails=$((fails + 1)); continue; fi
    if build_and_run "$@"; then echo "FAIL: mutant $n SURVIVED ($file: $sub)"; fails=$((fails + 1)); else echo "ok:    mutant $n killed ($file)"; fi
done < build/acestep_te_red.list
rm -rf "$D" build/acestep_te_red.list
[ "$fails" -eq 0 ] && echo "acestep_te_red: all $n mutants killed" || { echo "acestep_te_red: $fails FAILED"; exit 1; }
