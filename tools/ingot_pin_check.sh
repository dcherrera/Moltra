#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# Ingot pin match: Moltra reaches Ingot by two routes, its own submodule third_party/ingot and
# Foundry's (foundry/third_party/ingot). Both gitlinks must name the same Ingot commit, else the
# build fails: a half bump (one route moved, not the other) never builds.
#
#   tools/ingot_pin_check.sh [A B]
#
# A and B are gitlink paths from this repo's HEAD; a path may go through submodules
# (foundry/third_party/ingot is Foundry's gitlink at the commit Moltra pins for foundry), so no
# nested checkout is needed. Default: third_party/ingot foundry/third_party/ingot.
# FOUNDRY=DIR (a checkout other than ./foundry, as the Makefile allows) reads B from DIR's HEAD.
# Mismatch: prints both commits, exit 1. A checkout whose HEAD differs from its gitlink is a
# warning only. Outside a git checkout (a tarball) the check is skipped and passes.
set -u
cd "$(dirname "$0")/.." || exit 1
A=${1:-third_party/ingot}
B=${2:-foundry/third_party/ingot}

top=$(git rev-parse --show-toplevel 2>/dev/null) || top=
if [ -z "$top" ] || [ "$(cd "$top" && pwd -P)" != "$(pwd -P)" ]; then
    echo "pin check skipped: not a git checkout"
    exit 0
fi

# gitlink REPO COMMIT PATH: the commit PATH pins in REPO's tree at COMMIT, descending through
# every submodule on the way.
gitlink() {
    gl_r=$1 gl_c=$2 gl_rest=$3 gl_pre=
    while [ -n "$gl_rest" ]; do
        gl_comp=${gl_rest%%/*}
        if [ "$gl_comp" = "$gl_rest" ]; then gl_rest=; else gl_rest=${gl_rest#*/}; fi
        gl_pre=${gl_pre:+$gl_pre/}$gl_comp
        gl_line=$(git -C "$gl_r" ls-tree "$gl_c" -- "$gl_pre" 2>/dev/null) || {
            echo "ingot pin check: cannot read $gl_r at $gl_c" >&2; return 1; }
        case $gl_line in
        "160000 commit "*)
            gl_sha=$(echo "$gl_line" | awk '{print $3}')
            if [ -z "$gl_rest" ]; then echo "$gl_sha"; return 0; fi
            if ! git -C "$gl_r/$gl_pre" cat-file -e "$gl_sha^{commit}" 2>/dev/null; then
                echo "ingot pin check: $gl_r/$gl_pre lacks $gl_sha (git submodule update --init $gl_pre)" >&2
                return 1
            fi
            gl_r=$gl_r/$gl_pre gl_c=$gl_sha gl_pre= ;;
        "")
            echo "ingot pin check: no $gl_pre in $gl_r at $gl_c" >&2; return 1 ;;
        esac
    done
    echo "ingot pin check: $3 is not a gitlink" >&2
    return 1
}

# warn_moved PATH COMMIT: a checkout at PATH whose HEAD is not COMMIT (moved, not committed).
warn_moved() {
    wm_head=$(git -C "$1" rev-parse -q --verify HEAD 2>/dev/null) || return 0
    [ "$(cd "$1" && git rev-parse --show-toplevel 2>/dev/null)" = "$(cd "$1" && pwd -P)" ] || return 0
    [ "$wm_head" = "$2" ] || echo "ingot pin check: warning: $1 is checked out at $wm_head, its gitlink is $2" >&2
}

pa=$(gitlink . HEAD "$A") || exit 1
warn_moved "$A" "$pa"
FOUNDRY=${FOUNDRY:-./foundry}
if [ $# -eq 0 ] && [ "$(cd "$FOUNDRY" 2>/dev/null && pwd -P)" != "$(cd foundry 2>/dev/null && pwd -P)" ]; then
    B="$FOUNDRY (HEAD):third_party/ingot"
    pb=$(gitlink "$FOUNDRY" HEAD third_party/ingot) || exit 1
else
    pb=$(gitlink . HEAD "$B") || exit 1
    case $B in foundry/*) warn_moved foundry "$(gitlink . HEAD foundry)" ;; esac
fi

if [ "$pa" != "$pb" ]; then
    echo "ingot pin check: FAIL, the two Ingot pins differ:" >&2
    echo "  $A  $pa" >&2
    echo "  $B  $pb" >&2
    echo "  bump both in one commit (Ingot PR, Foundry bumps third_party/ingot, Moltra bumps foundry + third_party/ingot)" >&2
    exit 1
fi
echo "ingot pin check: ok ($A == $B == $pa)"
