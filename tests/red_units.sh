#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# red_units.sh — which engine units read a red macro. The Makefile compiles those units, and only
# those, into their own object dir when a red define is on the command line, so a red build reaches
# them instead of linking the shared build/lib objects (which never saw the define).
#
#   tests/red_units.sh 'MACRO_A|MACRO_B' unit1.c unit2.c ...    prints the units that read one
#
# A unit reads a macro when its own text names it, or a header it includes by name does (headers
# of src/, include/ and the unit's own directory).
pat=$1; shift
files=$(printf '%s\n' "$@" | grep '\.c$' | while read -r u; do [ -f "$u" ] && echo "$u"; done)
# shellcheck disable=SC2086
direct=$(echo "$files" | xargs grep -lwE "$pat" 2>/dev/null)
hdirs="src include $(echo "$files" | sed 's|/[^/]*$||' | sort -u | tr '\n' ' ')"
# shellcheck disable=SC2086
hdrs=$(grep -rlwE "$pat" --include='*.h' $hdirs 2>/dev/null | sed 's|.*/||' | sort -u | tr '\n' '|' | sed 's/|$//')
via=
if [ -n "$hdrs" ]; then
    # shellcheck disable=SC2086
    via=$(echo "$files" | xargs grep -lE "^[[:space:]]*#[[:space:]]*include[[:space:]]+\"([^\"]*/)?($hdrs)\"" 2>/dev/null)
fi
printf '%s\n%s\n' "$direct" "$via" | sed '/^$/d' | sort -u
