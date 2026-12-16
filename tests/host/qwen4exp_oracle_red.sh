#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# qwen4exp_oracle_red.sh — the red proof for tests/qwen4exp_oracle_gate (oracle mode, G0).
#
# Builds the gate from a copy of HEAD under build/oracle_red/ (production sources are never
# touched): once as is (must PASS), then once per mutation applied to the copy (each must
# FAIL with the gate's own verdict — a crash or a build failure is broken, not red):
#   silu_tail      ggml_vec_silu_f32 lanes stop 3 short (the libm tail takes the last 3)
#   fa_one_chunk   flash attention never uses the tiled kernel (ubatch >= 64 ignored)
#   fa_q_f16       flash attention rounds q to f16 before the K dot
#   q8_trunc       Q8_0 activation blocks truncate instead of roundf
#   bf16_trunc     bf16 activations truncate instead of round-to-nearest-even
#   host_expf      sigmoid uses the host libm expf instead of the glibc port
#
# usage: tests/host/qwen4exp_oracle_red.sh <foundry dir> <tiny.gguf> <dump root>
set -u
foundry="$(cd "${1:?foundry dir}" && pwd)"
model="$(cd "$(dirname "${2:?tiny.gguf}")" && pwd)/$(basename "$2")"
dumps="$(cd "${3:?dump root}" && pwd)"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
work="$repo/build/oracle_red"
prompts="$repo/tests/data/qwen4exp_tiny_prompts.txt"

arm() {  # arm <name> <file> <perl substitution> <expect PASS|FAIL>
    local name="$1" file="$2" sub="$3" want="$4" dir="$work/$1"
    rm -rf "$dir" && mkdir -p "$dir"
    git -C "$repo" archive HEAD | tar -x -C "$dir"
    if [ -n "$sub" ]; then
        perl -0pi -e "$sub" "$dir/$file"
        if git -C "$repo" show "HEAD:$file" | cmp -s - "$dir/$file"; then
            echo "$name: mutation did not apply: BROKEN"; return 1
        fi
    fi
    if ! make -C "$dir" FOUNDRY="$foundry" USE_BLAS=1 tests/qwen4exp_oracle_gate -j8 \
            > "$dir/build.log" 2>&1; then
        echo "$name: build failed (see $dir/build.log): BROKEN"; return 1
    fi
    "$dir/tests/qwen4exp_oracle_gate" "$model" "$prompts" "$dumps" > "$dir/gate.log" 2>&1
    local verdict
    verdict=$(grep -o 'qwen4exp_oracle_gate: [A-Z]* ([0-9]* of [0-9]* prompts differ)' "$dir/gate.log")
    case "$verdict" in
        *"$want"*) echo "$name: $verdict  (expected $want) OK" ;;
        *) echo "$name: '${verdict:-no verdict}' (expected $want) WRONG"; return 1 ;;
    esac
}

fail=0
arm green "" "" PASS || fail=1
arm silu_tail src/oracle/oracle_ops.c \
    's{const int nv = n - n % 4;   /\* whole SSE2 vectors \*/}{const int nv = n - 3;}' FAIL || fail=1
arm fa_one_chunk src/models/qwen4exp_oracle_qsa.c \
    's{o->ub_size >= PN_ORACLE_FA_TILE_Q}{0}' FAIL || fail=1
arm fa_q_f16 src/oracle/oracle_ops.c \
    's{\(pn_oracle_fp16_to_fp32\(x\[i\]\) \* y\[i\]\)}{(pn_oracle_fp16_to_fp32(x[i]) * pn_oracle_round_fp16(y[i]))}' \
    FAIL || fail=1
arm q8_trunc src/oracle/oracle_ops.c 's{roundf\(v\[j\] \* id\)}{(v[j] * id)}' FAIL || fail=1
arm bf16_trunc src/oracle/oracle_ops.c \
    's{return \(uint16_t\)\(\(u \+ \(0x7fffu \+ \(\(u >> 16\) & 1\)\)\) >> 16\);}{return (uint16_t)(u >> 16);}' \
    FAIL || fail=1
arm host_expf src/oracle/oracle_ops.c \
    's{return 1.0f / \(1.0f \+ pn_oracle_expf\(-x\)\);}{return 1.0f / (1.0f + expf(-x));}' FAIL || fail=1
echo "qwen4exp_oracle_red: $([ $fail = 0 ] && echo PASS || echo FAIL)"
exit $fail
