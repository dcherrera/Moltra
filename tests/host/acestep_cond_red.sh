#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Red proof for tests/test_acestep_cond.c: each mutation of the ACE-Step condition encoder, applied to a copy
# under build/acestep_cond_red/, must make the test fail; the unmutated copy must pass.
# Usage: sh tests/host/acestep_cond_red.sh
set -u
D=build/acestep_cond_red
MUTANTS='
src/models/acestep_modes.c|s/\(in_region \? 1\.0f : 0\.0f\)/1.0f/
src/models/acestep_modes.c|s/in_region \|\| t >= n_src \?/t >= n_src ?/
src/models/acestep_modes.c|s/            memcpy\(cover, rt, sizeof\(float\) \* \(size_t\)keep \* L\);\n//
src/models/acestep_modes.c|s/        if \(t < t0 \|\| t >= t1\)/        if (t < t0)/
src/models/acestep_modes.c|s/            if \(i < s0 \|\| i >= s1\)/            if (i >= s1)/
src/models/acestep_modes.c|s/\(st < 0\.0f \? lpad : dur \+ lpad\)/(dur + lpad)/
src/models/acestep_modes.c|s/memcpy\(p \+ \(size_t\)c \* total \+ ls,/memcpy(p + (size_t)c * total,/
src/models/acestep_fsq.c|s/\(float\)\(levels - 1\) \* \(tanhf\(raw\[d\]\) \+ 1\.0f\) \/ 2\.0f \+ 0\.5f\);/(float)(levels - 1) * (raw[d] + 1.0f) \/ 2.0f + 0.5f);/
src/models/acestep_fsq.c|s/\(tanhf\(raw\[d\]\) \+ 1\.0f\) \/ 2\.0f \+ 0\.5f\);/(tanhf(raw[d]) + 1.0f) \/ 2.0f);/
src/models/acestep_detok.c|s/memcpy\(x \+ \(size_t\)g \* S \* H, c->tok_cls, sizeof\(float\) \* H\);/memset(x + (size_t)g * S * H, 0, sizeof(float) * H);/
src/models/acestep_detok.c|s/memcpy\(emb \+ \(size_t\)g \* H, x \+ \(size_t\)g \* S \* H, sizeof\(float\) \* H\);/memcpy(emb + (size_t)g * H, x + ((size_t)g * S + 1) * H, sizeof(float) * H);/
src/models/acestep_detok.c|s/memcpy\(in \+ \(size_t\)T \* L, c->silence,/memset(in + (size_t)T * L, 0,/
src/models/acestep_detok.c|s/pn_ace_cond_layers\(c, &c->tok, h, \(int\)rows, S, x\)/pn_ace_cond_layers(c, \&c->tok, h, (int)rows, P, x)/
src/models/acestep_detok.c|s/o->gemm\(BE, be, bp, &c->tok\.embed, \(int\)frames\) \|\| o->download\(BE, emb, be,/o->download(BE, emb, bp,/
src/models/acestep_cond.c|s/float \*lyr = out, \*tim = out \+ \(size_t\)n_lyric \* H, \*txt = tim \+ H;/float *tim = out, *lyr = out + H, *txt = lyr + (size_t)n_lyric * H;/
src/models/acestep_cond.c|s/memcpy\(tim, tim_all, H \* sizeof\(float\)\);/memcpy(tim, tim_all + (size_t)(n_timbre - 1) * H, H * sizeof(float));/
src/models/acestep_cond.c|s/L->sliding = i % 2 == 0;/L->sliding = i % 2 == 1;/
src/models/acestep_cond.c|s/rc = o->rms_norm\(BE, n, h, e->norm, rows, \(int\)H, c->eps\) \|\| o->download\(BE, out, n, 0, R \* H\);/rc = o->download(BE, out, h, 0, R * H);/
src/models/acestep_cond.c|s/n_timbre = c->timbre_frames;/n_timbre = c->silence_frames;/
src/models/acestep_cond.c|s/o->rope\(BE, q, cs, sn, rows, c->heads, c->head_dim, PN_DIT_ROPE_NEOX\) \|\|//
src/models/acestep_cond.c|s/o->rms_norm\(BE, n, h, L->post_norm, rows/o->rms_norm(BE, n, h, L->in_norm, rows/
src/models/acestep_cond.c|s/\(size_t\)ids\[i\] \* dim \+ j/(size_t)ids[i] + j/
src/models/acestep_cond.c|s/L->sliding \? c->window : -1/-1/
src/models/acestep_detok.c|s/pn_ace_cond_layers\(c, &c->detok, h, \(int\)rows, c->pool, x\)/pn_ace_cond_layers(c, \&c->detok, h, (int)rows, 0, x)/
src/models/acestep_detok.c|s/c->special\[\(r % c->pool\) \* H \+ j\]/c->special[(r \/ c->pool % c->pool) * H + j]/
src/models/acestep_detok.c|s/ctx\[\(size_t\)t \* 2 \* L \+ L \+ j\] = 1\.0f;/ctx[(size_t)t * 2 * L + L + j] = 0.0f;/
src/models/acestep_detok.c|s/hints && t < n_hints/hints \&\& t <= n_hints/
src/models/acestep_cond.c|s/o->copy\(BE, att, g0 \* qd, s\[3\], 0, n \* qd\)/o->copy(BE, att, 0, s[3], 0, n * qd)/
'
copy_tree() {
    rm -rf "$D" && mkdir -p "$D"
    cp -R src tests Makefile "$D/"
    ln -s "$(pwd)/foundry" "$D/foundry"
    rm -f "$D/tests/test_acestep_cond"   # never reuse a binary: make 3.81 skips same-second edits
}
build_and_run() {
    (cd "$D" && make -s tests/test_acestep_cond >/dev/null 2>&1 && ./tests/test_acestep_cond >/dev/null 2>&1)
}
copy_tree
if ! build_and_run; then echo "FAIL: the unmutated copy does not pass"; exit 1; fi
echo "ok:    unmutated copy passes"
fails=0
n=0
mkdir -p build
printf '%s\n' "$MUTANTS" > build/acestep_cond_red.list
while IFS='|' read -r file sub; do
    [ -n "$file" ] || continue
    n=$((n + 1))
    copy_tree
    perl -0pi -e "$sub" "$D/$file"
    if cmp -s "$file" "$D/$file"; then echo "FAIL: mutant $n did not apply ($file)"; fails=$((fails + 1)); continue; fi
    if build_and_run; then echo "FAIL: mutant $n SURVIVED ($file: $sub)"; fails=$((fails + 1)); else echo "ok:    mutant $n killed ($file)"; fi
done < build/acestep_cond_red.list
rm -rf "$D" build/acestep_cond_red.list
[ "$fails" -eq 0 ] && echo "acestep_cond_red: all $n mutants killed" || { echo "acestep_cond_red: $fails FAILED"; exit 1; }
