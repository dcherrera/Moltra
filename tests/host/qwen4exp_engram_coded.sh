# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Sourced (sh or bash). engram_coded_check <serve.log> <store link> <.ingot> <.ingot bytes>: the
# serve ran the Qwen4 engram from its kept .ingot, as a catalog install leaves the store. Passes
# when (1) Local's engram link in the store (<weights>.shard00002.gguf) resolves to the .ingot and
# (2) the engram class on the engram dies (the "qwen4exp mem: die N (engram ..." ledger lines, the
# last line per die) adds up to no more than the .ingot's size + 64 MiB: the coded table is the
# .ingot's payload (9441 + 9885 = 19326 MiB of a 19327 MiB file, j-20261209-1422), the raw table
# is the GGUF's (10137 + 10614 = 20751 MiB, j-20261209-1423). Prints one line; 1 on failure.
# Red proof: tests/host/qwen4exp_catalog_ingot_red.sh.
engram_coded_check() {
    _log=$1 _link=$2 _ingot=$3 _isz=$4
    _to=$(readlink -f "$_link" 2>/dev/null)
    if [ -z "$_to" ] || [ "$_to" != "$(readlink -f "$_ingot" 2>/dev/null)" ]; then
        echo "engram: the store link $_link resolves to ${_to:-nothing}, not the .ingot $_ingot"
        return 1
    fi
    _sum=$(awk '/^qwen4exp mem: die [0-9]+ \(engram / {
            for (i = 1; i < NF; i++) if ($i == "engram" && $(i + 1) ~ /^[0-9]+$/) mib[$4] = $(i + 1) }
        END { n = 0; s = 0; for (d in mib) { n++; s += mib[d] } if (n) printf "%d %d\n", n, s }' "$_log")
    if [ -z "$_sum" ]; then
        echo "engram: no engram die ledger line in $_log"
        return 1
    fi
    _n=${_sum% *} _mib=${_sum#* }
    _cap=$(( _isz / 1048576 + 64 ))
    if [ "$_mib" -gt "$_cap" ]; then
        echo "engram: RAW on the dies: $_mib MiB on $_n engram dies > the .ingot's $(( _isz / 1048576 )) MiB + 64"
        return 1
    fi
    echo "engram: coded: $_mib MiB on $_n engram dies <= the .ingot's $(( _isz / 1048576 )) MiB + 64"
    return 0
}
