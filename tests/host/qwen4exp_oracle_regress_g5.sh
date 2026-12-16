#!/bin/sh
# Oracle regression on the tiny model: G0 (every node vs llama.cpp's dumps) and the MTP gate, built from the
# given Pantheon tar, run on the tiny model files and llama.cpp dumps already in ROOT/oracle/phase3 (made from an
# older generator output than the tree's, so no hash check against a regenerated model).
# Inputs: ROOT/oracle/pantheon/numdiff/in/pantheon.tar, ROOT/oracle/pantheon/in/foundry.tar.
# Results: ROOT/oracle/pantheon/regress/ (g0.txt, mtp.txt, build.txt, REG_DONE / REG_FAILED).
# Usage (scheduler job): sh qwen4exp_oracle_regress_g5.sh [ROOT]
set -eu
ROOT=${1:-/data/g5store/models/qwen4-35b-a3b}
O=$ROOT/oracle
OUT=$O/pantheon/regress
TI=$O/phase3/in
THR=${THREADS:-6}
mkdir -p "$OUT"
rm -f "$OUT/REG_DONE" "$OUT/REG_FAILED"
trap 'rc=$?; [ -f "$OUT/REG_DONE" ] || { touch "$OUT/REG_FAILED"; echo "oracle regress FAILED (exit $rc)"; tail -n 6 "$OUT/g0.txt" "$OUT/mtp.txt" 2>/dev/null; }' EXIT
key=$(sha256sum < "$O/pantheon/numdiff/in/pantheon.tar" | cut -c1-12)
B=$O/pantheon/regress/build-$key
if [ ! -x "$B/Pantheon/tests/qwen4exp_oracle_gate" ]; then
    rm -rf "$B"; mkdir -p "$B/Pantheon" "$B/foundry"
    tar -xf "$O/pantheon/numdiff/in/pantheon.tar" -C "$B/Pantheon"
    tar -xf "$O/pantheon/in/foundry.tar" -C "$B/foundry"
    make -C "$B/Pantheon" FOUNDRY=../foundry -j"$THR" tests/qwen4exp_oracle_gate tests/qwen4exp_mtp_gate \
        tests/test_oracle_matvec_pool > "$OUT/build.txt" 2>&1
fi
"$B/Pantheon/tests/test_oracle_matvec_pool" > "$OUT/pool.txt" 2>&1
"$B/Pantheon/tests/qwen4exp_oracle_gate" "$TI/qwen4exp-tiny.gguf" "$TI/qwen4exp_tiny_prompts.txt" "$O/phase3" > "$OUT/g0.txt" 2>&1
"$B/Pantheon/tests/qwen4exp_mtp_gate" "$TI/qwen4exp-tiny.gguf" "$TI/qwen4exp-tiny-mtp.gguf" \
    "$TI/qwen4exp_tiny_prompts.txt" "$O/phase3" > "$OUT/mtp.txt" 2>&1
touch "$OUT/REG_DONE"
