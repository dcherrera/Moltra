#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# Make a same-module combination candidate: apply existing variant patches in order to a copy of
# their (common) kernel file, then write the result as one variant through mkvariant.sh --from.
# Refuses patches of different modules or files, and any patch that does not apply cleanly
# (no fuzz).
#   tests/kernel_search/stackvariant.sh <name> "<desc>" <variant>... [-- '<perl s///>'...]
# Perl edits after "--" are applied (-0 slurp mode) after the patches; each must change the file.
set -eu
cd "$(dirname "$0")/../.."
FOUNDRY=${FOUNDRY:-$HOME/TeamIDE/dcherrera/foundry-aimath-ks}
name=$1 desc=$2
shift 2
V=tests/kernel_search/variants
mod=$(sed -n '1s/^# module //p' "$V/$1.patch")
file=$(sed -n 's|^+++ b/cuda_kernels/\([^[:space:]]*\).*|\1|p' "$V/$1.patch" | head -1)
S=build/ks/gen/$name-stack
rm -rf "$S" && mkdir -p "$S/cuda_kernels"
cp "$FOUNDRY/cuda_kernels/$file" "$S/cuda_kernels/$file"
pats=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do pats+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
for v in "${pats[@]}"; do
    p=$V/$v.patch
    [ "$(sed -n '1s/^# module //p' "$p")" = "$mod" ] || { echo "stack: $v is not module $mod" >&2; exit 1; }
    f=$(sed -n 's|^+++ b/cuda_kernels/\([^[:space:]]*\).*|\1|p' "$p" | sort -u)
    [ "$f" = "$file" ] || { echo "stack: $v changes $f, not $file" >&2; exit 1; }
    (cd "$S" && patch -p1 -s -F0 --no-backup-if-mismatch < "$OLDPWD/$p") ||
        { echo "stack: $v does not apply on top of the earlier ones" >&2; exit 1; }
done
for e in "$@"; do
    cp "$S/cuda_kernels/$file" "$S/prev"
    perl -0pi -e "$e" "$S/cuda_kernels/$file"
    cmp -s "$S/prev" "$S/cuda_kernels/$file" && { echo "stack: edit changed nothing: $e" >&2; exit 1; }
done
exec tests/kernel_search/mkvariant.sh "$name" "$file" "$mod" "$desc" --from "$S/cuda_kernels/$file"
