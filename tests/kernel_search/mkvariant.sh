#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# Make one kernel-search candidate: apply a perl substitution (-0 slurp mode) to a copy of one
# foundry kernel file and write the diff as tests/kernel_search/variants/<name>.patch, headed
#   # module <module>
#   # desc <what it changes>
# Refuses an edit that changed nothing. FOUNDRY = the checkout the bank stages (same commit).
#   tests/kernel_search/mkvariant.sh <name> <file.cu|.cuh> <module> "<desc>" '<perl s///>'...
#   tests/kernel_search/mkvariant.sh <name> <file> <module> "<desc>" --from <hand-edited copy>
set -eu
cd "$(dirname "$0")/../.."
FOUNDRY=${FOUNDRY:-$HOME/TeamIDE/dcherrera/foundry-aimath-ks}
name=$1 file=$2 mod=$3 desc=$4
shift 4
G=build/ks/gen/$name
rm -rf "$G" && mkdir -p "$G/a/cuda_kernels" "$G/b/cuda_kernels"
cp "$FOUNDRY/cuda_kernels/$file" "$G/a/cuda_kernels/$file"
cp "$FOUNDRY/cuda_kernels/$file" "$G/b/cuda_kernels/$file"
if [ "${1:-}" = "--from" ]; then
    cp "$2" "$G/b/cuda_kernels/$file"
else
for e in "$@"; do
    perl -0pi -e "$e" "$G/b/cuda_kernels/$file"
done
fi
if cmp -s "$G/a/cuda_kernels/$file" "$G/b/cuda_kernels/$file"; then
    echo "mkvariant $name: the edit changed nothing" >&2
    exit 1
fi
mkdir -p tests/kernel_search/variants
out=tests/kernel_search/variants/$name.patch
{ echo "# module $mod"; echo "# desc $desc"; (cd "$G" && diff -u "a/cuda_kernels/$file" "b/cuda_kernels/$file") || true; } > "$out"
echo "$out: $(grep -c '^[-+][^-+]' "$out") changed lines"
