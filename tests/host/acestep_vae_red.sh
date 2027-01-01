#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Red proof for tests/test_acestep_vae.c: each mutation of the ACE-Step Oobleck VAE decoder, applied to a copy
# under build/acestep_vae_red/, must make the test fail; the unmutated copy must pass.
# Usage: sh tests/host/acestep_vae_red.sh  (USE_BLAS=1 PORTABLE=1 in the environment: the CI build)
set -u
D=build/acestep_vae_red
MUTANTS='
src/models/acestep_vae.c|s/const int pad = \(b->stride \+ 1\) \/ 2, k = 2 \* b->stride/const int pad = b->stride \/ 2 + 1, k = 2 * b->stride/
src/models/acestep_vae.c|s/latent\[\(size_t\)t \* v->latent_ch \+ c\] = out\[\(size_t\)c \* T \+ t\];/latent[(size_t)t * v->latent_ch + c] = out[(size_t)(c + v->latent_ch) * T + t];/
src/models/acestep_vae.c|s/b->c_in = dc \* \(i == 0 \? 1 : m\[i - 1\]\);/b->c_in = dc * m[i];/
src/models/acestep_vae.c|s/o->axpbz\(\(size_t\)ch \* len, 1\.0f, &x, 1\.0f, &y, &x\);\n            \}\n            snake\(v, ch, len, &b->alpha, &b->beta, &x, &y\);/o->axpbz((size_t)ch * len, 1.0f, \&x, 0.0f, \&y, \&x);\n            }\n            snake(v, ch, len, \&b->alpha, \&b->beta, \&x, \&y);/
src/models/acestep_vae.c|s/const int trim0 = \(int\)lroundf\(\(float\)\(core - w0\) \* \(float\)per_sample\);/const int trim0 = 0;/
src/models/acestep_vae.c|s/conv1d\(v, ch, 2 \* v->latent_ch, len, 3, 1,/conv1d(v, ch, 2 * v->latent_ch, len, 1, 1,/
src/models/acestep_vae.c|s/snake\(v, ch, len, &e->alpha, &e->beta, &x, &y\);/o->axpbz((size_t)ch * len, 1.0f, \&x, 0.0f, NULL, \&y);/
src/models/acestep_vae.c|s/if \(pn_gguf_find_tensor\(f, "encoder\.conv1\.weight"\) && load_encoder/if (0 \&\& load_encoder/
src/models/acestep_vae.c|s/const pn_voc_snake p = \{ 1, c, t, 1, 1, 1e-9f \};/const pn_voc_snake p = { 1, c, t, 1, 0, 1e-9f };/
src/models/acestep_vae.c|s/const pn_voc_snake p = \{ 1, c, t, 1, 1, 1e-9f \};/const pn_voc_snake p = { 1, c, t, 0, 1, 1e-9f };/
src/models/acestep_vae.c|s/b->stride, 1, b->stride \/ 2,/b->stride, 1, 0,/
src/models/acestep_vae.c|s/dil\[3\] = \{ 1, 3, 9 \}/dil[3] = { 1, 3, 3 }/
src/models/acestep_vae.c|s/\(k - 1\) \/ 2 \* dil, t \}/(k - 1) \/ 2, t }/
src/models/acestep_vae.c|s/o->axpbz\(\(size_t\)ch \* len, 1\.0f, &x, 1\.0f, &y, &x\)/o->axpbz((size_t)ch * len, 0.0f, \&x, 1.0f, \&y, \&x)/
src/models/acestep_vae.c|s/b->stride = s\[n - 1 - i\];/b->stride = s[i];/
src/models/acestep_vae.c|s/keep0 = \(size_t\)\(core - w0\) \* hop;/keep0 = 0;/
src/models/acestep_vae.c|s/core_end \+ overlap < T \? core_end \+ overlap : T/core_end + overlap \/ 2 < T ? core_end + overlap \/ 2 : T/
src/models/acestep_vae.c|s/w1 = core_end \+ a_ov < n \? core_end \+ a_ov : n/w1 = core_end + a_ov \/ 2 < n ? core_end + a_ov \/ 2 : n/
src/models/acestep_vae.c|s/in\[\(size_t\)c \* T \+ i\] = latent\[\(size_t\)i \* v->latent_ch \+ c\];/in[(size_t)c * T + i] = latent[(size_t)c * T + i];/
src/models/acestep_vae.c|s/reach \+= 3\.0 \* \(1 \+ 3 \+ 9\) \/ rate;/reach += (1 + 3 + 9) \/ rate;/
src/models/acestep_vae.c|s/snake\(v, ch, len, &v->alpha, &v->beta, &x, &y\);/o->axpbz((size_t)ch * len, 1.0f, \&x, 0.0f, NULL, \&y);/
src/models/acestep_vae.c|s/b->c_out = dc \* \(i == n - 1 \? 1 : m\[n - 2 - i\]\);/b->c_out = dc * (i == n - 1 ? 2 : m[n - 2 - i]);/
src/models/acestep_audio.c|s/a->vae.audio_ch, \(int\)pn_acestep_samples\(a, T\)/(int)pn_acestep_samples(a, T), a->vae.audio_ch/
src/models/acestep_audio.c|s/a->be.vae_chunk : PN_ACE_VAE_CHUNK;/a->be.vae_chunk : 8;/
src/models/acestep_audio.c|s/ \|\| a->vae.latent_ch != a->cond.latent_ch//
src/models/acestep_audio.c|s/= audio\[\(size_t\)c \* frames \+ i\]/= audio[i * (size_t)channels + (size_t)c]/
src/models/acestep_audio.c|s/frames \* \(size_t\)channels, PN_ACE_PEAK_DBFS/frames * (size_t)channels, 0.0/
src/models/acestep_audio.c|s/\(size_t\)T \* \(size_t\)a->vae.hop/(size_t)T * (size_t)a->vae.hop \/ 2/
src/models/acestep_audio.c|s/    a->vae_f = NULL;\n    memset/    memset/
src/models/acestep_audio.c|s/return rc \? rc : -1;/return rc;/
src/models/acestep_audio.c|s/rc = pn_acestep_be_check\(a, "VAE decode", rc\);/pn_acestep_be_check(a, "VAE decode", rc);/
'
copy_tree() {
    rm -rf "$D" && mkdir -p "$D"
    cp -R src tests include tools Makefile "$D/"
    ln -s "$(pwd)/foundry" "$D/foundry"
    ln -s "$(pwd)/third_party" "$D/third_party"
    rm -f "$D/tests/test_acestep_vae"   # never reuse a binary: make 3.81 skips same-second edits
}
build_and_run() {
    (cd "$D" && make -s tests/test_acestep_vae >/dev/null 2>&1 && ./tests/test_acestep_vae >/dev/null 2>&1)
}
copy_tree
if ! build_and_run; then echo "FAIL: the unmutated copy does not pass"; exit 1; fi
echo "ok:    unmutated copy passes"
fails=0
n=0
mkdir -p build
printf '%s\n' "$MUTANTS" > build/acestep_vae_red.list
while IFS='|' read -r file sub; do
    [ -n "$file" ] || continue
    n=$((n + 1))
    copy_tree
    perl -0pi -e "$sub" "$D/$file"
    if cmp -s "$file" "$D/$file"; then echo "FAIL: mutant $n did not apply ($file)"; fails=$((fails + 1)); continue; fi
    if build_and_run; then echo "FAIL: mutant $n SURVIVED ($file: $sub)"; fails=$((fails + 1)); else echo "ok:    mutant $n killed ($file)"; fi
done < build/acestep_vae_red.list
rm -rf "$D" build/acestep_vae_red.list
[ "$fails" -eq 0 ] && echo "acestep_vae_red: all $n mutants killed" || { echo "acestep_vae_red: $fails FAILED"; exit 1; }
