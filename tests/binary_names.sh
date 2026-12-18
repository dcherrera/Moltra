#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# The binary is moltra-<backend>; ./moltra, ./pantheon and ./pantheon-<backend> are
# symlinks to it, so installs and scripts that call the old names keep working.
# Run after `make moltra` (or `make pantheon`) in the repo root:
#   - every name resolves to the same file, and --backend / --version agree;
#   - run under an old name it says so once on stderr; stdout is the same;
#   - --backend and --version print nothing on stderr under any name.
set -u
cd "$(dirname "$0")/.." || exit 1
fail=0
ok()  { echo "ok   $1"; }
bad() { echo "FAIL: $1"; fail=1; }
out=build/binary_names
mkdir -p "$out"

bin=$(readlink moltra 2>/dev/null)
case "$bin" in moltra-*) ok "./moltra -> $bin" ;; *) bad "./moltra is not a link to moltra-<backend> ($bin)"; exit 1 ;; esac
[ -f "$bin" ] && [ ! -L "$bin" ] && ok "$bin is the binary" || bad "$bin is not a regular file"
old=pantheon${bin#moltra}
for n in pantheon "$old"; do
    [ "$(readlink "$n")" = "$bin" ] && ok "./$n -> $bin" || bad "./$n does not point at $bin"
done

want=$(./moltra --backend)
for n in moltra pantheon "$old" "$bin"; do
    got=$(./"$n" --backend 2>"$out/err")
    [ "$got" = "$want" ] && [ ! -s "$out/err" ] && ok "./$n --backend = $want, stderr empty" ||
        bad "./$n --backend = '$got' (stderr: $(cat "$out/err"))"
    ./"$n" --version >"$out/ver" 2>"$out/err"
    head -1 "$out/ver" | grep -q '^Moltra v.* (formerly Pantheon)$' && [ ! -s "$out/err" ] &&
        ok "./$n --version: $(head -1 "$out/ver")" || bad "./$n --version: $(head -1 "$out/ver") / $(cat "$out/err")"
done

./moltra >"$out/new.out" 2>"$out/new.err"
./pantheon >"$out/old.out" 2>"$out/old.err"
cmp -s "$out/new.out" "$out/old.out" && ok "same stdout under both names" || bad "stdout differs"
grep -q 'pantheon is now moltra' "$out/old.err" && [ "$(grep -c 'pantheon is now moltra' "$out/old.err")" = 1 ] &&
    ok "old name: one note on stderr" || bad "old name: no single note ($(cat "$out/old.err"))"
grep -q 'pantheon is now moltra' "$out/new.err" && bad "new name: a note" || ok "new name: no note"

[ $fail = 0 ] && echo "binary_names: passed" || echo "binary_names: FAILED"
exit $fail
