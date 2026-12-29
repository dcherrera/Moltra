#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# qwen4exp_pipe_red.sh — the red proof for the pipelined batched step (pn_qwen4exp_cuda_step_pipe in
# qwen4exp_cuda_slots.c): the pipe mode of tests/qwen4exp_slots_k80 on the real model (every pipelined
# row's logits hash as its twin's through the batched step; the batched step refused while busy).
# Needs a CUDA host and six dies of three whole boards (the lease seen as 0..5 unless DIES says so).
#
# Builds the bench once (or copies PRISTINE, an already built tree of the same sources), then per
# mutation a copy of that build with one file changed and rebuilt (each must FAIL PIPE_RULE):
#   pos_all_stages  the starting group's positions also go to the last stage (over the finishing group's)
#   cur_lost        the group in flight takes the other pass-row buffer for its rows
#   pending_lost    the group in flight forgets its pending MoE output (the hand-off skips it)
#
# usage: [ONLY="arm ..."] tests/host/qwen4exp_pipe_red.sh <foundry dir> <trunk> <engram> <prompt ids>
#   env L (default 4096), SLOTS (default 2,4; green), RED_SLOTS (default 2; mutations), N_GEN
#   (default 16), CAP (default 16384), DIES, QWEN4EXP_KV;
#   WORK = where the copies go (default build/pipe_red).
set -u
foundry="$(cd "${1:?foundry dir}" && pwd)"
trunk=${2:?trunk}; engram=${3:?engram}; prompt=${4:?prompt ids}
repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="${WORK:-$repo/build/pipe_red}"
L=${L:-4096}; SLOTS=${SLOTS:-2,4}; RED_SLOTS=${RED_SLOTS:-2}; N_GEN=${N_GEN:-16}; CAP=${CAP:-16384}; DIES=${DIES:-0,1,2,3,4,5}
sl=src/models/qwen4exp_cuda_slots.c

build() { make -C "$1" FOUNDRY="$foundry" USE_CUDA=1 tests/qwen4exp_slots_k80 -j"${JOBS:-2}" > "$1/build.log" 2>&1; }

rm -rf "$work" && mkdir -p "$work/pristine"
if [ -n "${PRISTINE:-}" ]; then
    (cd "$PRISTINE" && tar -c --exclude=./build/pipe_red .) | tar -x -C "$work/pristine"
else
    git -C "$repo" archive HEAD | tar -x -C "$work/pristine"
fi
if ! build "$work/pristine"; then echo "pristine build failed (see $work/pristine/build.log): BROKEN"; exit 1; fi

arm() {  # arm <name> <file> <perl substitution> <expect PASS|FAIL>
    case " green ${ONLY:-$1} " in *" $1 "*) ;; *) return 0 ;; esac
    local name="$1" file="$2" sub="$3" want="$4" dir="$work/$1"
    if [ -n "$sub" ]; then
        rm -rf "$dir" && cp -a "$work/pristine" "$dir"
        perl -0pi -e "$sub" "$dir/$file"
        if cmp -s "$work/pristine/$file" "$dir/$file"; then
            echo "$name: mutation did not apply: BROKEN"; return 1
        fi
        rm -f "$dir/${file%.c}.o" "$dir/build/lib/$file.o" "$dir/tests/qwen4exp_slots_k80"   # make 3.81: same-second edits
        if ! build "$dir"; then echo "$name: build failed (see $dir/build.log): BROKEN"; return 1; fi
    else
        dir="$work/pristine"
    fi
    local slots=$SLOTS
    [ -n "$sub" ] && slots=$RED_SLOTS
    "$dir/tests/qwen4exp_slots_k80" "$trunk" "$engram" "$prompt" pipe "$CAP" "$L" "$N_GEN" "$slots" 256 "$DIES" \
        > "$work/$name.log" 2>&1
    local verdict
    verdict=$(grep -o 'PIPE_RULE [A-Z]*' "$work/$name.log")
    grep -E '^PIPE N' "$work/$name.log"
    case "$verdict" in
        "PIPE_RULE $want") echo "$name: $verdict (expected $want) OK" ;;
        *) echo "$name: '${verdict:-no verdict}' (expected $want) WRONG"; return 1 ;;
    esac
}

fail=0
arm green "" "" PASS || fail=1
arm pos_all_stages $sl 's{pipe_pos\(g, ys, n, 0, last\);}{pipe_pos(g, ys, n, 0, last + 1);}' FAIL || fail=1
arm cur_lost $sl 's{(        g->pipe_at = y;\n)}{$1        g->pipe_at.cur ^= 1;\n}' FAIL || fail=1
arm pending_lost $sl 's{(        g->pipe_at = y;\n)}{$1        g->pipe_at.pending = 0;\n}' FAIL || fail=1
echo "qwen4exp_pipe_red: $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail
