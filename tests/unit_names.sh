#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# The service is deploy/local/moltra-local.service; pantheon-local.service stays, marked
# legacy, so a box installed before the rename keeps its unit. The new unit:
#   - runs `moltra local` as the same user (its state stays in that user's home);
#   - reads MOLTRA_LOCAL_ARGS, else PANTHEON_LOCAL_ARGS (an empty new one still wins);
#   - conflicts with the old unit (one port, one state dir).
# tools/box/update_box.sh: BOX_ENGINE_REF, else BOX_PANTHEON_REF, else origin/main.
set -u
cd "$(dirname "$0")/.." || exit 1
fail=0
ok()  { echo "ok   $1"; }
bad() { echo "FAIL: $1"; fail=1; }
out=build/unit_names
mkdir -p "$out"
new=deploy/local/moltra-local.service
old=deploy/local/pantheon-local.service

[ -f "$new" ] && ok "$new exists" || { bad "no $new"; echo "unit_names: FAILED"; exit 1; }
grep -q '^User=pantheon$' "$new" && grep -q '^Group=pantheon$' "$new" &&
    ok "same user and group as the old unit" || bad "user/group changed"
grep -q '^Conflicts=pantheon-local.service$' "$new" && ok "conflicts with the old unit" || bad "no Conflicts="
grep -q -i '^# legacy' "$old" && ok "$old marked legacy" || bad "$old not marked legacy"
[ "$(grep -c -E '^EnvironmentFile=-/etc/default/(pantheon|moltra)-local$' "$new")" = 2 ] &&
    ok "reads both /etc/default files" || bad "EnvironmentFile lines"

# ExecStart is /bin/sh -c '<script>'; the script as sh sees it (systemd turns $$ into $), with
# a stub that prints its arguments in place of the binary.
printf '#!/bin/sh\necho "$*"\n' >"$out/moltra"
chmod +x "$out/moltra"
script=$(sed -n "s|^ExecStart=/bin/sh -c '\(.*\)'\$|\1|p" "$new" |
    sed -e 's/\$\$/$/g' -e "s|/usr/local/bin/moltra|$out/moltra|")
[ -n "$script" ] && ok "ExecStart is /bin/sh -c '...'" || bad "ExecStart is not /bin/sh -c '...'"
args() { # args <env assignments...>: what the unit passes to moltra
    env -i "$@" sh -c "$script"
}
check() { want=$1; shift; got=$(args "$@"); [ "$got" = "$want" ] && ok "$* -> '$got'" || bad "$* -> '$got', want '$want'"; }
check "local" PATH=/usr/bin:/bin
check "local --port 1" PATH=/usr/bin:/bin PANTHEON_LOCAL_ARGS="--port 1"
check "local --port 2 --store /s" PATH=/usr/bin:/bin MOLTRA_LOCAL_ARGS="--port 2 --store /s"
check "local --port 2" PATH=/usr/bin:/bin MOLTRA_LOCAL_ARGS="--port 2" PANTHEON_LOCAL_ARGS="--port 1"
check "local" PATH=/usr/bin:/bin MOLTRA_LOCAL_ARGS="" PANTHEON_LOCAL_ARGS="--port 1"

# update_box.sh's ref choice, from its own function.
sed -n '/^box_engine_ref()/,/^}/p' tools/box/update_box.sh >"$out/ref.sh"
ref() { env -i "$@" bash -c ". $out/ref.sh && box_engine_ref"; }
r() { want=$1; shift; got=$(ref "$@"); [ "$got" = "$want" ] && ok "update_box $* -> $got" || bad "update_box $* -> '$got', want $want"; }
r origin/main
r origin/old BOX_PANTHEON_REF=origin/old
r origin/new BOX_ENGINE_REF=origin/new
r origin/new BOX_ENGINE_REF=origin/new BOX_PANTHEON_REF=origin/old

[ $fail = 0 ] && echo "unit_names: passed" || echo "unit_names: FAILED"
exit $fail
