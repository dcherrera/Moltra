#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# tests/local/p2p_bank_build.sh <pantheon bundle> <foundry bundle> <tensorswarm bundle> <branch>
# On the bank host (no remotes there), for the two-machine P2P gate (p2p_lan_gate.sh): checks
# the bundled branch out in ~/tsw/p2p/{Pantheon,foundry} (cloned from the blessed checkouts
# $PANTHEON_SRC and $FOUNDRY_SRC, default ~/Pantheon and ~/foundry, which stay untouched),
# updates ~/tsw/tensorswarm to the bundled main, builds tswarm, a CPU
# `pantheon` that trusts the TEST catalog key, and runs test_local_p2p_unit. Low priority;
# run detached (setsid nohup ... &) and wait for BUILD_DONE.
set -u
T=$HOME/tsw/p2p
mkdir -p "$T"
[ -d "$T/foundry" ] || git clone -q "${FOUNDRY_SRC:-$HOME/foundry}" "$T/foundry"
git -C "$T/foundry" fetch -q "$2" HEAD && git -C "$T/foundry" checkout -q --detach FETCH_HEAD
[ -d "$T/Pantheon" ] || git clone -q "${PANTHEON_SRC:-$HOME/Pantheon}" "$T/Pantheon"
git -C "$T/Pantheon" fetch -q "$1" "$4" && git -C "$T/Pantheon" checkout -q -B "$4" FETCH_HEAD
cd "$HOME/tsw/tensorswarm" || exit 1
git fetch -q "$3" main && git checkout -q -B main FETCH_HEAD
rm -rf third_party/foundry && git clone -q "$T/foundry" third_party/foundry
nice -n 10 make -j2 > "$T/tswarm_build.log" 2>&1
echo "tswarm=$?"
cd "$T/Pantheon" || exit 1
nice -n 10 make -j2 FOUNDRY="$T/foundry" LOCAL_TEST_CATALOG_KEY=1 pantheon > "$T/pantheon_build.log" 2>&1
echo "pantheon=$?"
nice -n 10 make -j2 FOUNDRY="$T/foundry" tests/test_local_p2p_unit > "$T/unit_build.log" 2>&1
./tests/test_local_p2p_unit 2>&1 | tail -3
echo BUILD_DONE
