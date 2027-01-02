#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# gcc 15 (Ubuntu 26.04's compiler) over everything the build job builds: the binary, with the
# build job's make variables (PORTABLE=1 ...), and every host test, with the Makefile's flags.
# Compile only (scripts/gcc_shadow_cc.sh, SHADOW_ONLY=1), every source once (make -B -k), judged
# by the refusal log. Exit 1 when gcc refuses a file (printed), or when make stops for another
# reason, since the targets past that step went unchecked. Compile objects are written empty
# (gcc_shadow_cc.sh), so TREE is a scratch checkout, never one you build in.
#
#   scripts/gcc15_check.sh TREE        # TREE: the scratch checkout to compile (CI: its own, .)
#
# Env: SHADOW_GCC (default gcc-15), GCC_WERROR=1 (warnings refuse a file; CI sets it),
#      FOUNDRY, INGOT_ROOT (as for make; a scratch checkout has no submodules), LOG_DIR (default TREE/build/gcc15: refusals.log, make.log, the pass
#      cache), JOBS (default: the cores). scripts/pre_pr_check.sh step 5 and CI run it.

set -eu

[ $# = 1 ] || { echo "usage: scripts/gcc15_check.sh TREE (a scratch checkout: objects are written empty)" >&2; exit 2; }
tree=$(cd "$1" && pwd)
logs=${LOG_DIR:-$tree/build/gcc15}
gcc=${SHADOW_GCC:-gcc-15}
command -v "$gcc" >/dev/null || { echo "gcc15_check: no $gcc (macOS: brew install gcc)" >&2; exit 2; }
foundry=${FOUNDRY:-$(if [ -f "$tree/foundry/tensor/tensor.h" ]; then echo "$tree/foundry"; else echo "$tree/../foundry"; fi)}
ingot=${INGOT_ROOT:-$tree/third_party/ingot}
mkdir -p "$logs"
log=$logs/refusals.log
: >"$log"

cmds=$(sed -n 's/^[[:space:]]*run:[[:space:]]*\(make .*\)$/\1/p' "$tree/.github/workflows/build.yml")
[ -n "$cmds" ] || { echo "gcc15_check: no make steps in .github/workflows/build.yml" >&2; exit 2; }
# The build job's first step: its make variables and targets (the binary).
first=$(printf '%s\n' "$cmds" | head -1 | tr ' ' '\n' | sed 1d)
vars=$(printf '%s\n' "$first" | grep '^[A-Z_][A-Z0-9_]*=' | tr '\n' ' ')
bins=$(printf '%s\n' "$first" | grep -v -e '^-' -e '=' | tr '\n' ' ')
targets=$(printf 'pre-pr-targets:\n\t@echo $(HOST_TESTS)\n' |
	make -s -C "$tree" -f Makefile -f - FOUNDRY="$foundry" INGOT_ROOT="$ingot" pre-pr-targets)
# shellcheck disable=SC2086 # one make variable or target per word
(cd "$tree" && SHADOW_GCC="$gcc" SHADOW_ONLY=1 SHADOW_LOG="$log" SHADOW_CACHE="$logs/shadow" \
	SHADOW_EXTRA="${GCC_WERROR:+-Werror}" \
	make -B -k -j"${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)}" CC="$tree/scripts/gcc_shadow_cc.sh" \
	FOUNDRY="$foundry" INGOT_ROOT="$ingot" $vars $bins $targets) >"$logs/make.log" 2>&1 || true
if [ -s "$log" ]; then
	cat "$log"
	echo "gcc15_check: gcc 15 refuses the files above (log: $logs/make.log)" >&2
	exit 1
fi
# No refusal, yet make stopped somewhere: the targets past that step were never compiled.
if grep -E 'not remade because of errors|\*\*\* ' "$logs/make.log" >"$logs/unchecked.log"; then
	cat "$logs/unchecked.log"
	echo "gcc15_check: make failed outside gcc, so these targets went unchecked (log: $logs/make.log)" >&2
	exit 1
fi
calls=$(grep -c 'gcc_shadow_cc.sh' "$logs/make.log" || true)
[ "${calls:-0}" -gt 0 ] || { echo "gcc15_check: make ran no compiler (log: $logs/make.log)" >&2; exit 1; }
echo "gcc15_check: ok, $calls compiler calls ($("$gcc" --version | head -1))"
