#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Red proof for tests/test_acestep_engine.c: each mutation, applied to a copy under build/acestep_engine_red/, must
# make the test fail; the unmutated copy must pass.
# Usage: sh tests/host/acestep_engine_red.sh
set -u
D=build/acestep_engine_red
MUTANTS='
src/models/acestep_engine.c|s/part_bytes\(path, PN_ACE_DIT_FILE\) > 0/part_bytes(path, PN_ACE_DIT_FILE) >= 0/
src/models/acestep_engine.c|s/"%s\/%s\.ingot", dir, name\);\n    return stat/"%s\/%s.ingotx", dir, name);\n    return stat/
src/core/lib_api.c|s/        return PN_CAP_MUSIC;/        return PN_CAP_CHAT;/
src/core/lib_api.c|s/out->arch = "acestep";/out->arch = "qwen3";/
src/models/acestep_engine.c|s/q->duration_s < 10 \|\|/q->duration_s < 9 ||/
src/models/acestep_engine.c|s/q->bpm > 300/q->bpm > 301/
src/models/acestep_engine.c|s/if \(q->time_sig != 0 && /if (0 \&\& /
src/models/acestep_engine.c|s/q->steps > 20/q->steps > 21/
src/models/acestep_engine.c|s/ \|\| q->shift < 0\)/)/
src/models/acestep_engine.c|s/model->config\.arch != PN_ARCH_ACESTEP \|\| //
src/core/engine.c|s/    if \(pn_acestep_is_model_dir\(path\)\)\n        return pn_acestep_engine_load\(path, 0\);\n//
src/models/acestep_backend.c|s/return model && model->config\.arch == PN_ARCH_ACESTEP;/return model != NULL;/
src/models/acestep_backend.c|s/PN_MUSIC_GEN_INVALID \? PN_MUSIC_EINVALID/PN_MUSIC_GEN_INVALID ? PN_MUSIC_ESERVER/
src/models/acestep_backend.c|s/format == PN_MU_FMT_WAV \? PN_AUDIO_WAV/format == PN_MU_FMT_WAV ? PN_AUDIO_FLAC/
src/models/acestep_backend.c|s/: format == PN_MU_FMT_FLAC \? PN_AUDIO_FLAC : \(pn_audio_fmt\)-1;/: PN_AUDIO_FLAC;/
src/models/acestep_backend.c|s/pn_audio_enc_opts eo = \{ 16,/pn_audio_enc_opts eo = { 24,/
src/models/acestep_engine.c|s/    if \(!e \|\| !lyrics\)/    if (!lyrics)/
'
copy_tree() {
    rm -rf "$D" && mkdir -p "$D"
    cp -R src tests Makefile "$D/"
    ln -s "$(pwd)/foundry" "$D/foundry"
    rm -f "$D/tests/test_acestep_engine"   # never reuse a binary: make 3.81 skips same-second edits
}
build_and_run() {
    (cd "$D" && make -s tests/test_acestep_engine >/dev/null 2>&1 && ./tests/test_acestep_engine >/dev/null 2>&1)
}
copy_tree
if ! build_and_run; then echo "FAIL: the unmutated copy does not pass"; exit 1; fi
echo "ok:    unmutated copy passes"
fails=0
n=0
mkdir -p build
printf '%s\n' "$MUTANTS" > build/acestep_engine_red.list
while IFS='|' read -r file sub; do
    [ -n "$file" ] || continue
    n=$((n + 1))
    copy_tree
    perl -0pi -e "$sub" "$D/$file"
    if cmp -s "$file" "$D/$file"; then echo "FAIL: mutant $n did not apply ($file)"; fails=$((fails + 1)); continue; fi
    if build_and_run; then echo "FAIL: mutant $n SURVIVED ($file: $sub)"; fails=$((fails + 1)); else echo "ok:    mutant $n killed ($file)"; fi
done < build/acestep_engine_red.list
rm -rf "$D" build/acestep_engine_red.list
[ "$fails" -eq 0 ] && echo "acestep_engine_red: all $n mutants killed" || { echo "acestep_engine_red: $fails FAILED"; exit 1; }
