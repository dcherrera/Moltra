#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# red_guard.sh — every red macro an engine unit reads reaches that unit when a test is built with it.
#
# Host tests link the shared build/lib objects, which never saw a -D passed as CC="cc -D<X>_RED":
# the red then built clean and the gate passed while proving nothing. The Makefile compiles the units
# that read a red macro into their own object dir (build/lib-red-<hash>/). This guard finds every red
# macro in the engine sources and checks, per macro, that each unit reading it is in that red set and
# that the object rule compiles it from source with the define. No compiling: make -n. Run from the
# repo root; it exits 1 and names the macro and unit that does not land:
#
#   sh tests/red_guard.sh
FLAGS="PORTABLE=1 USE_CUDA=1 USE_TT=1 PN_PTX_REGEN=0"
F=${FOUNDRY:-$(if [ -f ./foundry/tensor/tensor.h ]; then echo ./foundry; else echo ../foundry; fi)}

if [ "$1" = --one ]; then   # one macro: print INERT lines, then "units N"
    x=$2; lib=$3
    direct=$(grep -rlwE "$x" --include='*.c' src "$F" 2>/dev/null | sed 's|^\./||')
    want=
    for u in $direct; do
        for l in $lib; do [ "${l#./}" = "$u" ] && want="$want $l"; done
    done
    [ -n "$want" ] || exit 0
    # shellcheck disable=SC2086
    info=$(make -s $FLAGS FOUNDRY="$F" CC="cc -D$x" red-info)
    dir=${info%% *}; got=" ${info#* } "
    for u in $want; do
        case "$got" in *" $u "*) ;; *) echo "INERT: -D$x does not reach $u (not in the red set)"; continue ;; esac
        # shellcheck disable=SC2086
        make -n -W "$u" $FLAGS FOUNDRY="$F" CC="cc -D$x" "$dir/$u.o" 2>/dev/null | grep -F -- "-D$x" | grep -qF -- "-c $u" ||
            echo "INERT: no compile of $u with -D$x into $dir"
        echo "checked $x $u"
    done
    exit 0
fi

# shellcheck disable=SC2086
lib=$(make -s $FLAGS FOUNDRY="$F" lib-c-only) || { echo "red_guard: make lib-c-only failed"; exit 1; }
[ -z "$(make -s $FLAGS FOUNDRY="$F" red-info | tr -d ' ')" ] || { echo "red_guard: a plain build has red units"; exit 1; }
macros=$(grep -rhE '^[[:space:]]*#[[:space:]]*(if|ifdef|ifndef|elif)\b' --include='*.c' src "$F" 2>/dev/null |
    grep -oE '[A-Z][A-Z0-9_]*_(RED|MUT)(_[A-Z0-9_]+)?' | sort -u)
out=$(echo "$macros" | xargs -P 4 -I{} sh "$0" --one {} "$lib")
echo "$out" | grep '^INERT' 
n=$(echo "$out" | grep -c '^checked')
echo "red_guard: $n units checked across $(echo "$out" | grep '^checked' | cut -d' ' -f2 | sort -u | wc -l | tr -d ' ') red macros"
if echo "$out" | grep -q '^INERT'; then exit 1; fi
[ "$n" -gt 0 ] || { echo "red_guard: found no red macro to check"; exit 1; }
echo "red_guard: ok"
