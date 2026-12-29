#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Red proof for tests/test_acestep_dit.c: each mutation of the ACE-Step DiT, applied to a copy
# under build/acestep_dit_red/, must make the test fail; the unmutated copy must pass.
# Usage: sh tests/host/acestep_dit_red.sh
set -u
D=build/acestep_dit_red
MUTANTS='
src/models/acestep_dit.c|s/o->modulate\(BE, r->n, r->vec\[0\], base \+ H, r->vec\[0\], base, 1, S, H\)/o->modulate(BE, r->n, r->vec[0], base, r->vec[0], base + H, 1, S, H)/
src/models/acestep_dit.c|s/r->vec\[0\], base \+ 2 \* \(size_t\)H, 0, S, H/r->vec[0], base + 5 * (size_t)H, 0, S, H/
src/models/acestep_dit.c|s/m->layer\[l\]\.sliding \? m->window : -1/-1/
src/models/acestep_dit_load.c|s/w\[\(\(size_t\)h \* P \+ p\) \* C \+ c\]/w[((size_t)h * C + c) * P + p]/
src/models/acestep_dit_load.c|s/w\[\(\(size_t\)p \* C \+ c\) \* H \+ h\]/w[((size_t)c * P + p) * H + h]/
src/models/acestep_dit.c|s/o->rope\(BE, r->q, r->cos_t, r->sin_t, S, m->heads, hd, PN_DIT_ROPE_NEOX\)/o->rope(BE, r->q, r->cos_t, r->sin_t, S, m->heads, hd, PN_DIT_ROPE_INTERLEAVED)/
src/models/acestep_dit.c|s/ \|\|\n             o->head_rms_norm\(BE, c->k\[l\], a->k_norm, rows, m->kv_heads, m->head_dim, m->eps\)//
src/models/acestep_dit.c|s/temb\[j\] \+= m->temb_r\[j\];/temb[j] += 0.0f;/
src/models/acestep_dit.c|s/t \* 1000\.0f, 256/t * 100.0f, 256/
src/models/acestep_dit.c|s/o->modulate\(BE, r->n, r->vec\[1\], H, r->vec\[1\], 0, 1, S, H\)/o->modulate(BE, r->n, r->vec[1], 0, r->vec[1], H, 1, S, H)/
src/models/acestep_dit.c|s/o->swiglu\(BE, r->g, r->g, r->u, n_ff\)/o->swiglu(BE, r->g, r->u, r->g, n_ff)/
src/models/acestep_dit_load.c|s/L->sliding = sliding\[i\] != 0;/L->sliding = sliding[i] == 0;/
src/models/acestep_dit.c|s/o->download\(BE, temb, e, 0, H\) \|\|\n             o->silu\(BE, e, H\) \|\|/o->download(BE, temb, e, 0, H) ||/
src/models/acestep_dit.c|s/m->head_dim, -1, NULL, 0\.0f \};\n    return o->rms_norm/m->head_dim, m->window, NULL, 0.0f };\n    return o->rms_norm/
src/models/acestep_wload.c|s/pn_gguf_open_any\(path\)/pn_gguf_open(path)/
src/models/acestep_wload.c|s/f && pn_gguf_is_coded\(f\) && pn_gguf_acquire/f \&\& 0 \&\& pn_gguf_acquire/
'
copy_tree() {
    rm -rf "$D" && mkdir -p "$D"
    cp -R src tests Makefile "$D/"
    ln -s "$(pwd)/foundry" "$D/foundry"
    rm -f "$D/tests/test_acestep_dit"   # never reuse a binary: make 3.81 skips same-second edits
}
build_and_run() {
    (cd "$D" && make -s tests/test_acestep_dit >/dev/null 2>&1 && ./tests/test_acestep_dit >/dev/null 2>&1)
}
copy_tree
if ! build_and_run; then echo "FAIL: the unmutated copy does not pass"; exit 1; fi
echo "ok:    unmutated copy passes"
fails=0
n=0
mkdir -p build
printf '%s\n' "$MUTANTS" > build/acestep_dit_red.list
while IFS='|' read -r file sub; do
    [ -n "$file" ] || continue
    n=$((n + 1))
    copy_tree
    perl -0pi -e "$sub" "$D/$file"
    if cmp -s "$file" "$D/$file"; then echo "FAIL: mutant $n did not apply ($file)"; fails=$((fails + 1)); continue; fi
    if build_and_run; then echo "FAIL: mutant $n SURVIVED ($file: $sub)"; fails=$((fails + 1)); else echo "ok:    mutant $n killed ($file)"; fi
done < build/acestep_dit_red.list
rm -rf "$D" build/acestep_dit_red.list
[ "$fails" -eq 0 ] && echo "acestep_dit_red: all $n mutants killed" || { echo "acestep_dit_red: $fails FAILED"; exit 1; }
