#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# The library is libmoltra.a and the public header include/moltra.h; libpantheon.a is a
# symlink to the library and include/pantheon.h a shim that includes moltra.h, so programs
# built against the old names keep building. Run after `make libmoltra.a libpantheon.a`:
#   - libmoltra.a is the archive, libpantheon.a points at it;
#   - moltra.h compiles quietly; pantheon.h compiles, says once that it is now moltra.h,
#     and declares the same API; both together compile (one include guard);
#   - built in the tree (-DMOLTRA_IN_TREE, from the Makefile) pantheon.h says nothing.
set -u
cd "$(dirname "$0")/.." || exit 1
fail=0
ok()  { echo "ok   $1"; }
bad() { echo "FAIL: $1"; fail=1; }
out=build/lib_names
mkdir -p "$out"
CC=${CC:-cc}

[ -f libmoltra.a ] && [ ! -L libmoltra.a ] && ar t libmoltra.a >/dev/null 2>&1 &&
    ok "libmoltra.a is the archive" || bad "libmoltra.a is not an archive"
[ "$(readlink libpantheon.a 2>/dev/null)" = libmoltra.a ] &&
    ok "libpantheon.a -> libmoltra.a" || bad "libpantheon.a does not point at libmoltra.a"

probe() { # probe NAME [-DFLAG] HEADER... : a translation unit that includes each header and uses the API
    name=$1; shift
    flag=; case ${1:-} in -D*) flag=$1; shift ;; esac
    : >"$out/$name.c"
    for h in "$@"; do echo "#include \"$h\"" >>"$out/$name.c"; done
    echo 'int main(void) { pn_model *m = 0; (void)m; return (int)PN_OUT_LOGITS; }' >>"$out/$name.c"
    $CC -Iinclude $flag -fsyntax-only "$out/$name.c" 2>"$out/$name.err"
}
probe new moltra.h && [ ! -s "$out/new.err" ] &&
    ok "moltra.h: compiles, no messages" || bad "moltra.h: $(cat "$out/new.err")"
probe old pantheon.h && [ "$(grep -c -E '(warning|note):.*pantheon\.h is now moltra\.h' "$out/old.err")" = 1 ] &&
    ok "pantheon.h: compiles, one note" || bad "pantheon.h: $(cat "$out/old.err")"
probe both moltra.h pantheon.h &&
    ok "both headers in one unit compile" || bad "both headers: $(cat "$out/both.err")"

probe tree -DMOLTRA_IN_TREE pantheon.h && [ ! -s "$out/tree.err" ] &&
    ok "pantheon.h in the tree (-DMOLTRA_IN_TREE): compiles, no messages" || bad "in the tree: $(cat "$out/tree.err")"
log=build/lib_build.log   # CI writes it; locally: make libmoltra.a >build/lib_build.log 2>&1
if [ -s "$log" ]; then
    grep -q 'pantheon\.h is now moltra\.h' "$log" && bad "the library build printed the pantheon.h note" ||
        ok "the library build printed no pantheon.h note"
else
    echo "skip no $log (the in-tree build check)"
fi

[ $fail = 0 ] && echo "lib_names: passed" || echo "lib_names: FAILED"
exit $fail
