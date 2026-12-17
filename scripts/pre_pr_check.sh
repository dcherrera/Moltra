#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# What a pull request is checked for, run locally before opening or updating one. Green here = CI
# green, plus gcc 15 (Ubuntu 26.04's compiler), which refuses some code clang and CI's gcc pass:
#
#   1. HEAD merges into BASE without conflicts
#   2. the contributions job: scripts/check-dco.sh, check-cla.sh, check-headers.sh over BASE..HEAD
#   3. the public-scan job: scripts/check-public.sh over merge-base..HEAD with the maintainer's
#      pattern files (the ones this clone's guardrail pre-push hook uses, plus the clone's
#      guardrails.extraPatterns); refuses to pass without them
#   4. the build job: the `run: make ...` lines of .github/workflows/build.yml
#   5. gcc 15 over everything 4 builds, with the Makefile's flags (GCC_WERROR=1 adds -Werror; its
#      warnings are in build/gcc15/make.log the first time a file is compiled):
#      scripts/gcc_shadow_cc.sh in a scratch checkout of HEAD, build/gcc15/tree
#
#   scripts/pre_pr_check.sh [BASE]     # BASE default origin/main, fetched first
#
# Env: SHADOW_GCC (default gcc-15; macOS: brew install gcc), SKIP_BUILD=1 (1-3 only), SKIP_TESTS=1 (no 4),
#      GUARDRAILS_DIR (the folder holding public_patterns.txt; default: the pre-push hook's),
#      FOUNDRY (as for make). Exit 0 = every step green; the failing step is named.

set -eu

cd "$(git rev-parse --show-toplevel)"
ROOT=$PWD
BASE="${1:-origin/main}"

step() { printf '\n== pre-pr: %s\n' "$*"; }
fail() { printf '\npre-pr: FAILED: %s\n' "$*" >&2; exit 1; }

case $BASE in
origin/*) git fetch -q --no-tags origin "${BASE#origin/}" || echo "pre-pr: fetch failed; checking against the local $BASE" ;;
esac
git rev-parse --verify -q "$BASE^{commit}" >/dev/null || fail "no such base: $BASE"
[ -z "$(git status --porcelain --untracked-files=no)" ] ||
	echo "pre-pr: uncommitted changes: steps 1-3 and 5 check HEAD; 4 builds the working tree"

step "1. merges into $BASE"
git merge-tree --write-tree --name-only "$BASE" HEAD >/dev/null 2>&1 ||
	fail "HEAD conflicts with $BASE: rebase or merge it first"

step "2. DCO, CLA, file headers over $BASE..HEAD"
scripts/check-dco.sh "$BASE..HEAD" || fail "DCO sign-off (git commit -s; amend with git rebase --signoff)"
scripts/check-cla.sh "$BASE..HEAD" || fail "CLA roster"
scripts/check-headers.sh "$BASE..HEAD" || fail "file headers (scripts/add-file-headers.sh)"

step "3. public scan over merge-base..HEAD"
guard=${GUARDRAILS_DIR:-}
if [ -z "$guard" ]; then
	hook="$(git rev-parse --path-format=absolute --git-common-dir)/hooks/pre-push"
	[ -f "$hook" ] && guard=$(sed -n 's/^exec sh "\(.*\)\/pre_push\.sh".*/\1/p' "$hook")
fi
pub=$(git config --get guardrails.patterns || echo "$guard/public_patterns.txt")
[ -r "$pub" ] || fail "no pattern file (CI scans with it): set GUARDRAILS_DIR or install the pre-push hook"
mkdir -p build
pats="$ROOT/build/pre-pr-patterns.txt"
cat "$pub" >"$pats"
for x in $(git config --get-all guardrails.extraPatterns || true); do
	case $x in /*) cat "$x" ;; *) cat "$guard/$x" ;; esac >>"$pats"
done
scripts/check-public.sh -p "$pats" range "$(git merge-base "$BASE" HEAD)" HEAD ||
	fail "public scan (fix the hit; never push it)"

[ "${SKIP_BUILD:-}" = 1 ] && { printf '\npre-pr: ok (build skipped)\n'; exit 0; }

cmds=$(sed -n 's/^[[:space:]]*run:[[:space:]]*\(make .*\)$/\1/p' .github/workflows/build.yml)
[ -n "$cmds" ] || fail "no make steps found in .github/workflows/build.yml"
if [ "${SKIP_TESTS:-}" != 1 ]; then
	step "4. build and host tests (.github/workflows/build.yml)"
	printf '%s\n' "$cmds" | while IFS= read -r c; do
		echo "+ $c"
		sh -c "$c" || exit 1
	done || fail "build or host tests"
fi

step "5. gcc 15 over the build and the host tests"
gcc=${SHADOW_GCC:-gcc-15}
command -v "$gcc" >/dev/null || fail "no $gcc (macOS: brew install gcc)"
foundry=${FOUNDRY:-$(if [ -f foundry/tensor/tensor.h ]; then echo "$ROOT/foundry"; else echo "$ROOT/../foundry"; fi)}
tree="$ROOT/build/gcc15/tree"
if [ -d "$tree" ]; then
	git -C "$tree" checkout -q --detach "$(git rev-parse HEAD)"
else
	git worktree add -q --detach "$tree" HEAD
fi
log="$ROOT/build/gcc15/refusals.log"
: >"$log"
# The build job's first step: its make variables (PORTABLE=1 ...) and targets (the binary).
first=$(printf '%s\n' "$cmds" | head -1 | tr ' ' '\n' | sed 1d)
vars=$(printf '%s\n' "$first" | grep '^[A-Z_][A-Z0-9_]*=' | tr '\n' ' ')
bins=$(printf '%s\n' "$first" | grep -v -e '^-' -e '=' | tr '\n' ' ')
targets=$(printf 'pre-pr-targets:\n\t@echo $(HOST_TESTS)\n' |
	make -s -C "$tree" -f Makefile -f - FOUNDRY="$foundry" pre-pr-targets)
# shellcheck disable=SC2086 # one make variable or target per word
(cd "$tree" && SHADOW_ONLY=1 SHADOW_LOG="$log" SHADOW_CACHE="$ROOT/build/gcc15/shadow" \
	SHADOW_EXTRA="${GCC_WERROR:+-Werror}" \
	make -B -k -j"$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)" CC="$tree/scripts/gcc_shadow_cc.sh" \
	FOUNDRY="$foundry" $vars $bins $targets) >"$ROOT/build/gcc15/make.log" 2>&1 || true
if [ -s "$log" ]; then
	cat "$log"
	fail "gcc 15 refuses the files above (log: build/gcc15/make.log)"
fi
echo "pre-pr: gcc 15 ok ($($gcc --version | head -1))"

printf '\npre-pr: ok\n'
