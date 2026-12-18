#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# tools/local/sign_catalog.sh picks its key from MOLTRA_CATALOG_KEY, else the old
# PANTHEON_CATALOG_KEY, else the default path (unchanged: ~/.minisign/pantheon-catalog*.key).
# Tested on the script's own function; no key file is read or created.
set -u
cd "$(dirname "$0")/.." || exit 1
fail=0
ok()  { echo "ok   $1"; }
bad() { echo "FAIL: $1"; fail=1; }
out=build/catalog_key_names
mkdir -p "$out"

sed -n '/^catalog_key()/,/^}/p' tools/local/sign_catalog.sh >"$out/key.sh"
key() { # key <--backup|""> <env assignments...>
    which=$1; shift
    env -i HOME=/h "$@" bash -c ". $out/key.sh && catalog_key '$which'"
}
k() { want=$1; shift; got=$(key "$@"); [ "$got" = "$want" ] && ok "$* -> $got" || bad "$* -> '$got', want $want"; }
k /h/.minisign/pantheon-catalog.key ""
k /h/.minisign/pantheon-catalog-backup.key --backup
k /old "" PANTHEON_CATALOG_KEY=/old
k /new "" MOLTRA_CATALOG_KEY=/new
k /new "" MOLTRA_CATALOG_KEY=/new PANTHEON_CATALOG_KEY=/old
k /new --backup MOLTRA_CATALOG_KEY=/new PANTHEON_CATALOG_KEY=/old

[ $fail = 0 ] && echo "catalog_key_names: passed" || echo "catalog_key_names: FAILED"
exit $fail
