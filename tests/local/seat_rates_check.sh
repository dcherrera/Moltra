#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# @file seat_rates_check.sh
# @brief tests/local/seat_rates.c against hand-computed token logs: the common window, the during
#        window, a seat that ends early inside it (rated to its last token), one left with under a
#        second (SHORT, not counted) and a log whose last line was cut by a kill (skipped).
#        Exit 0 when every line matches.
# Usage: tests/local/seat_rates_check.sh [seat_rates.c]   (default: the tree's; pass an older copy
#        to see the check fail)
set -u
cd "$(dirname "$0")/../.." || exit 1
src=${1:-tests/local/seat_rates.c}
d=build/seat_rates_check
mkdir -p "$d" || exit 2
cc -std=c11 -O2 -o "$d/seat_rates" "$src" || exit 2
log() {  # log <name> <t0> <epoch>...
    local f="$d/$1.log" i=0 t0=$2; shift 2
    echo "# t0_epoch $t0" > "$f"
    for e in "$@"; do i=$((i + 1)); echo "$i 0 $e c" >> "$f"; done
}
log a 100.0 102 103 104 105 106 107
log b 101.0 103.5 104.5 105.5 109
log c 100.0 103.2 103.6 104.0
log e 100.0 103.1 103.5
log f 100.0 103.2 104.2 105.2 105.8
printf '5 0 10' >> "$d/f.log"   # killed mid-line (no newline): "10" of an epoch like 106.x
log p 103.0 106.0
bad=0
check() {  # check <name> <expected output> <seat_rates args...>
    local name=$1 want=$2; shift 2
    local got; got=$("$d/seat_rates" "$@" 2>&1 | sed "s|$d/||g")
    if [ "$got" = "$want" ]; then
        echo "ok   $name"
    else
        echo "FAIL $name"
        printf '  want:\n%s\n  got:\n%s\n' "$want" "$got"
        bad=1
    fi
}
# common a b: window [103.5, 107]; a has 104..107 (4), b 103.5..105.5 (3)
check common "seat a.log tokens=4 tok_s=1.14
seat b.log tokens=3 tok_s=0.86
window_s=3.50 seats=2 per_seat_tok_s=1.00 aggregate_tok_s=2.00" common "$d/a.log" "$d/b.log"
# during p: window [103, 106]; c ends at 104 (3 tokens over 1 s); e ends at 103.5 (SHORT)
check during "seat a.log tokens=4 tok_s=1.33
seat b.log tokens=3 tok_s=1.00
seat c.log tokens=3 tok_s=3.00 ENDED_EARLY
seat e.log tokens=2 SHORT
window_s=3.00 seats=3 per_seat_tok_s=1.78 aggregate_tok_s=5.33" \
    during "$d/p.log" "$d/a.log" "$d/b.log" "$d/c.log" "$d/e.log"
# during p, f: its cut last line is not a token, so f runs to 105.8 (4 tokens over the 3 s)
check truncated "seat f.log tokens=4 tok_s=1.33
window_s=3.00 seats=1 per_seat_tok_s=1.33 aggregate_tok_s=1.33" during "$d/p.log" "$d/f.log"
[ "$bad" = 0 ] && echo "seat_rates_check: PASS" || echo "seat_rates_check: FAIL"
exit $bad
