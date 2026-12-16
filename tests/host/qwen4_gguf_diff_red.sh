#!/bin/sh
# Red proofs for qwen4exp_gguf_diff bf16 mode, on the outputs of qwen4_convert_tiny_gate.sh (run
# that first). Builds of the checker, each on the tiny trunk vs the oracle's BF16:
#   BLKS=2 (three-window path)                      must pass
#   RED_FLIP=blk.0.hc_attn_up.weight (an HC tensor the Q8_0 reference keeps BF16; last byte)
#                                                   must fail on that tensor
#   d = amax * (1/127) (fast-math's rewrite)        must fail
#   rintf (half to even) instead of roundf          must fail
# Usage: sh tests/host/qwen4_gguf_diff_red.sh
set -eu
D=build/q4conv
F="-std=c11 -O2 -fno-fast-math -ffp-contract=off -D_FILE_OFFSET_BITS=64"
set -- "$D/ref_trunk_bf16.gguf" "$D/our_split-00001-of-00002.gguf" "$D/our_split-00002-of-00002.gguf"
fail=0
check() {  # check <name> <expect pass|fail> <binary>
    if "$3" bf16 "$REF" "$S1" "$S2" > "$D/red_$1.txt" 2>&1; then got=pass; else got=fail; fi
    echo "$1: $got (want $2): $(tail -1 "$D/red_$1.txt")"
    [ "$got" = "$2" ] || fail=1
}
REF=$1; S1=$2; S2=$3
# shellcheck disable=SC2086
cc $F -DBLKS=2 -o "$D/gdiff_small" tests/qwen4exp_gguf_diff.c -lm
check small_windows pass "$D/gdiff_small"
# shellcheck disable=SC2086
cc $F -DRED_FLIP='"blk.0.hc_attn_up.weight"' -o "$D/gdiff_flip" tests/qwen4exp_gguf_diff.c -lm
check hc_byte fail "$D/gdiff_flip"
grep -q 'BYTES    blk.0.hc_attn_up.weight' "$D/red_hc_byte.txt" || { echo "hc_byte: wrong tensor reported"; fail=1; }
sed 's|const float d = amax / 127.0f|const float d = amax * (1.0f / 127.0f)|' tests/qwen4exp_gguf_diff.c > "$D/gdiff_recip.c"
# shellcheck disable=SC2086
cc $F -Itests -o "$D/gdiff_recip" "$D/gdiff_recip.c" -lm
check reciprocal fail "$D/gdiff_recip"
sed 's|roundf(x\[i\] \* id)|rintf(x[i] * id)|' tests/qwen4exp_gguf_diff.c > "$D/gdiff_rint.c"
# shellcheck disable=SC2086
cc $F -Itests -o "$D/gdiff_rint" "$D/gdiff_rint.c" -lm
check rint fail "$D/gdiff_rint"
[ $fail -eq 0 ] && echo "qwen4_gguf_diff_red: PASS" || { echo "qwen4_gguf_diff_red: FAIL" >&2; exit 1; }
