#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# tests/local/fake_tswarm.sh — stands in for `tswarm` in test_local_p2p_unit: records its
# arguments (one per line) to $FAKE_TSWARM_ARGS and acts per $FAKE_TSWARM_MODE:
#   ok    get: copy $FAKE_TSWARM_SRC to the -o path, print progress + the verified line
#   lie   get: write wrong bytes of the right size to the -o path, exit 0
#   fail  get: a reason on stderr, exit 1
#   seed  seed: record arguments, then stay up until killed (pid in $FAKE_TSWARM_PID, appended to .all)
: > "$FAKE_TSWARM_ARGS"
for a in "$@"; do printf '%s\n' "$a" >> "$FAKE_TSWARM_ARGS"; done
out=""
prev=""
for a in "$@"; do
    [ "$prev" = "-o" ] && out="$a"
    prev="$a"
done
case "$FAKE_TSWARM_MODE" in
ok)
    size=$(wc -c < "$FAKE_TSWARM_SRC" | tr -d ' ')
    half=$((size / 2))
    echo "progress $half $size"
    cp "$FAKE_TSWARM_SRC" "$out"
    echo "progress $size $size"
    echo "verified: $size bytes from peers, 0 from web seeds, 0 pieces reused, 0 sources dropped, root given"
    ;;
lie)
    size=$(wc -c < "$FAKE_TSWARM_SRC" | tr -d ' ')
    head -c "$size" /dev/zero > "$out"
    echo "verified: $size bytes from peers, 0 from web seeds, 0 pieces reused, 0 sources dropped, root given"
    ;;
fail)
    : > "$out.part"
    : > "$out.part.state"
    echo "tswarm: no source left for piece 0" >&2
    exit 1
    ;;
seed)
    echo $$ > "$FAKE_TSWARM_PID"
    echo $$ >> "$FAKE_TSWARM_PID.all"
    while :; do sleep 1; done
    ;;
esac
exit 0
