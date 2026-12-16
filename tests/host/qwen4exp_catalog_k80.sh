#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Qwen4 catalog profiles on the K80 through the product path: `pantheon local` on the shipped
# catalog/catalog.json (signed with the TEST key: tests/local/fixtures/catalog_shipped.minisig;
# the build has LOCAL_TEST_CATALOG_KEY=1), the model's files linked into a fresh store (no
# download), then POST /local/models/load of one profile. One scheduler job on six dies of three
# whole boards (--k80 6 --whole-board). Builds this branch with CUDA (the build regenerates
# foundry's PTX into build/ptx).
#   MODE=profile (default): PROFILE (a qwen4-35b-a3b profile id) loads; the serve holds all its
#     users (engine sequences), KV type as the profile says, HC mixers kept Q8_0 (the memory
#     ledger's hc share); per-die MiB; one short request per user, all at once (each 200 with
#     tokens); one ~8k-token request alone (ttft, decode tok/s from the serve's [req] line).
#     env ENGRAM_INGOT=1: the store holds the engram as the catalog's kept .ingot (files[].ingot.keep:
#     <id>-<sha12>.ingot -> MODELDIR/<its ingot filename>, what a real install leaves), Local links
#     <weights>.shard00002.gguf to it at load, and the serve must run the engram coded
#     (tests/host/qwen4exp_engram_coded.sh: the link resolves to the .ingot, the engram dies hold no
#     more than the .ingot's size). Arm <PROFILE>-ingot. ENGRAM_RED=1 with it links the raw GGUF
#     instead: that job must FAIL (reason engram_raw), the check's red arm on the K80.
#     env TRUNK_INGOT=1: the store holds the trunk as its kept .ingot too (the weights file's
#     files[].ingot.keep), decoded at load layer by layer (gguf_ingot.h); the serve must log the
#     coded trunk. Arm <PROFILE>[-ingot]-trunk. Every arm records reply_<n>_md5 of its greedy
#     replies and load_s, to compare the .ingot trunk with the GGUF one.
#   MODE=red: the same load from a build against foundry's checked-in header (PN_PTX_REGEN=0);
#     the header must lack a Q8_0 HC entry point the code needs, and the load must be refused
#     with "qwen4exp: REFUSED on the K80". The guard's red arm.
#   MODE=keep (no K80; ~21 GB of disk): the catalog's kept engram .ingot (files[].ingot.keep)
#     installed through Local's downloader over file:// from MODELDIR (tests/local_keep_fetch):
#     stored as the .ingot, checked by a decode in flight to a hash only, no decoded copy; the
#     box's MB/s and peak RSS. Needs a foundry with the engram .ingot codec. The store is removed
#     at the end.
#   env MODELDIR (holds the catalog's Qwen4 files under their catalog filenames, and the kept .ingot
#   for MODE=keep / ENGRAM_INGOT=1); PORT (8743).
# Inputs: ROOT/Pantheon (this branch, git archive), ROOT/foundry.
# Results: ROOT/out_catalog/<PROFILE or red>/{build.log,serve.log,result.txt,...}, then
# CATALOG_DONE | CATALOG_FAILED there; "@assay" lines on stdout (tag the job --exp qwen4-catalog
# --arm <profile | red>) ending "@assay done status=ok|fail".
# Usage (scheduler job, cwd ROOT): [MODE=red] PROFILE=<id> MODELDIR=<dir> bash qwen4exp_catalog_k80.sh [ROOT]
set -u
ROOT=${1:-$(pwd)}
MODE=${MODE:-profile}
PROFILE=${PROFILE:-k80-three-boards}
MODELDIR=${MODELDIR:?MODELDIR (the Qwen4 files)}
ENGRAM_INGOT=${ENGRAM_INGOT:-0}
ENGRAM_RED=${ENGRAM_RED:-0}
TRUNK_INGOT=${TRUNK_INGOT:-0}
ARM=$(case "$MODE" in red|keep) echo "$MODE" ;; *) echo "$PROFILE$([ "$ENGRAM_INGOT" = 1 ] && echo -ingot)$([ "$TRUNK_INGOT" = 1 ] && echo -trunk)" ;; esac)
P=$ROOT/Pantheon
OUT=$ROOT/out_catalog/$ARM
ID=qwen4-35b-a3b
rm -rf "$OUT"
mkdir -p "$OUT"
cd "$P" || exit 1
export PN_BIN=$P/pantheon LT_PORT=${PORT:-8743} LT_DIR=$OUT LT_STORE=$OUT/store
. tests/local/lib.sh
trap 'lt_stop; [ -f "$OUT/CATALOG_DONE" ] || touch "$OUT/CATALOG_FAILED"' EXIT
res() { echo "$*" >> "$OUT/result.txt"; }
fail_out() { res "RESULT FAIL: $1"; grep '^@assay ' "$OUT/result.txt"; echo "@assay done status=fail reason=$2"; exit 1; }

case "$PROFILE" in
k80-three-boards)        KV=f16 CTX=147456  USERS=4 ;;
k80-three-boards-2x288k) KV=f16 CTX=294912  USERS=2 ;;
k80-three-boards-576k)   KV=f16 CTX=589824  USERS=1 ;;
k80-three-boards-1m)     KV=q8w CTX=1048576 USERS=1 ;;
k80-three-boards-4x256k) KV=q8w CTX=262144  USERS=4 ;;
*) echo "unknown PROFILE $PROFILE" >&2; exit 2 ;;
esac
res "@assay config profile=$PROFILE kv=$KV ctx=$CTX users=$USERS mode=$MODE engram_ingot=$ENGRAM_INGOT engram_red=$ENGRAM_RED trunk_ingot=$TRUNK_INGOT"

# each kept .ingot of $ID in the catalog: "role ingot_filename ingot_size sha256 size"
awk -v id="\"$ID\"" '$0 ~ "\"id\": " id {on = 1} on && /"profiles"/ {exit}
    on && /"role"/ {gsub(/[",]/, "", $2); role = $2}
    on && /"filename"/ {gsub(/[",]/, "", $2); if (in_ingot) ing = $2; else f = $2}
    on && /"size"/ {gsub(/[",]/, "", $2); if (in_ingot) isz = $2; else sz = $2}
    on && /"sha256"/ {gsub(/[",]/, "", $2); sha = $2}
    on && /"ingot": \{/ {in_ingot = 1; kept = 0} on && /"keep": true/ {kept = 1}
    on && in_ingot && /^ *\}/ {in_ingot = 0; if (kept) print role, ing, isz, sha, sz}' \
    catalog/catalog.json > "$OUT/kept.txt"
if [ "$MODE" = keep ] || [ "$ENGRAM_INGOT" = 1 ]; then
    # the engram's kept .ingot: filename, size; the decoded file's sha256, size
    eval "$(awk '$1 == "extra" {printf "ING=%s ISZ=%s SHA=%s SZ=%s\n", $2, $3, $4, $5; exit}' "$OUT/kept.txt")"
    [ -n "${ING:-}" ] || fail_out "no kept engram .ingot for $ID in catalog/catalog.json" catalog
    [ -f "$MODELDIR/$ING" ] || fail_out "missing $MODELDIR/$ING" files
fi
if [ "$TRUNK_INGOT" = 1 ]; then
    # the trunk's kept .ingot, decoded at load (gguf_ingot.h)
    eval "$(awk '$1 == "weights" {printf "TING=%s TISZ=%s TSHA=%s\n", $2, $3, $4; exit}' "$OUT/kept.txt")"
    [ -n "${TING:-}" ] || fail_out "no kept trunk .ingot for $ID in catalog/catalog.json" catalog
    [ -f "$MODELDIR/$TING" ] || fail_out "missing $MODELDIR/$TING" files
fi
if [ "$MODE" = keep ]; then
    make FOUNDRY="$ROOT/foundry" tests/local_keep_fetch > "$OUT/build.log" 2>&1 || fail_out "build (see build.log)" build
    tests/local_keep_fetch "$OUT/keep" "$MODELDIR/$ING" "$ISZ" "$SHA" "$SZ" >> "$OUT/result.txt" 2>&1
    rc=$?
    rm -rf "$OUT/keep/store"
    [ $rc = 0 ] || fail_out "kept .ingot install" keep
    res "RESULT PASS"
    grep '^@assay ' "$OUT/result.txt"; echo "@assay done status=ok"
    touch "$OUT/CATALOG_DONE"; exit 0
fi

# --- build -----------------------------------------------------------------------------------
regen=1
if [ "$MODE" = red ]; then
    regen=0
    grep -q 'entry fc_hc_up_mix_q80_nt8' "$ROOT/foundry/cuda/fc_cuda_ptx.h" &&
        fail_out "foundry's checked-in header already has the Q8_0 HC kernels: no red arm" header_current
    res "checked-in header lacks fc_hc_up_mix_q80_nt8 (stale), as the red arm needs"
fi
make USE_CUDA=1 LOCAL_TEST_CATALOG_KEY=1 PN_PTX_REGEN=$regen FOUNDRY="$ROOT/foundry" pantheon \
    > "$OUT/build.log" 2>&1 || fail_out "build (see build.log)" build
sha256sum pantheon-cuda > "$OUT/binary.sha256"
if [ $regen = 1 ]; then
    grep -q 'entry fc_hc_up_mix_q80_nt8' build/ptx/cuda/fc_cuda_ptx.h ||
        fail_out "the regenerated header lacks the Q8_0 HC kernels" regen
    res "regenerated build/ptx/cuda/fc_cuda_ptx.h has the Q8_0 HC kernels"
fi

# --- the shipped catalog, test-signed; the store links the model's files ---------------------
cp catalog/catalog.json "$OUT/catalog.json"
cp tests/local/fixtures/catalog_shipped.minisig "$OUT/catalog.json.minisig"
mkdir -p "$LT_STORE"
# "filename sha256" of each file of $ID (catalog order: filename comes before sha256)
awk -v id="\"$ID\"" '$0 ~ "\"id\": " id {on = 1} on && /"profiles"/ {exit}
     on && /"filename"/ {gsub(/[",]/, "", $2); f = $2} on && /"sha256"/ {gsub(/[",]/, "", $2); print f, $2}' \
    catalog/catalog.json > "$OUT/files.txt"
[ -s "$OUT/files.txt" ] || fail_out "no files for $ID in catalog/catalog.json" catalog
while read -r f sha; do
    if [ "$ENGRAM_INGOT" = 1 ] && [ "$sha" = "$SHA" ] && [ "$ENGRAM_RED" != 1 ]; then
        # stored as the kept .ingot, as Local's installer leaves it (pn_model_store_stored_path)
        ln -sfn "$MODELDIR/$ING" "$LT_STORE/$ID-$(echo "$sha" | cut -c1-12).ingot"
        continue
    fi
    if [ "$TRUNK_INGOT" = 1 ] && [ "$sha" = "$TSHA" ]; then
        ln -sfn "$MODELDIR/$TING" "$LT_STORE/$ID-$(echo "$sha" | cut -c1-12).ingot"
        continue
    fi
    [ -f "$MODELDIR/$f" ] || fail_out "missing $MODELDIR/$f" files
    ln -sfn "$MODELDIR/$f" "$LT_STORE/$ID-$(echo "$sha" | cut -c1-12).gguf"
done < "$OUT/files.txt"
ls -l "$LT_STORE" >> "$OUT/result.txt"

# --- pantheon local --------------------------------------------------------------------------
lt_start --no-mdns --allow-http --catalog-url "file://$OUT/catalog.json" || fail_out "local did not start" start
KEY=$(lt_pair catalogk80)
[ -n "$KEY" ] || fail_out "no pairing" pair
version=$(sed -n 's/.*"version": *\([0-9]*\).*/\1/p' catalog/catalog.json | head -1)
lt_wait 120 sh -c "curl -s -H 'Authorization: Bearer $KEY' http://127.0.0.1:$LT_PORT/local/catalog | grep -q '\"version\":$version'" ||
    fail_out "catalog v$version not accepted (signature?)" catalog_accept
lt_get "$KEY" /local/hardware > "$OUT/hw_before.json"
lt_get "$KEY" /local/catalog > "$OUT/catalog_served.json"   # each profile's options, fits now

t0=$(date +%s)
curl -s -i -m 3600 -X POST -H "Authorization: Bearer $KEY" "http://127.0.0.1:$LT_PORT/local/models/load" \
    -d "{\"catalog_id\":\"$ID\",\"profile_id\":\"$PROFILE\"}" > "$OUT/load.txt"
t1=$(date +%s)
status=$(sed -n 's/^HTTP\/1.1 \([0-9]*\).*/\1/p' "$OUT/load.txt" | tail -1)
res "load: HTTP ${status:-none} in $((t1 - t0)) s: $(tail -1 "$OUT/load.txt")"
grep -E 'qwen4exp|batch_sched|engine:|local: load' "$OUT/serve.log" >> "$OUT/result.txt"

if [ "$MODE" = red ]; then
    refused=$(grep -c 'qwen4exp: REFUSED on the K80' "$OUT/serve.log")
    res "@assay result red_refused=$([ "$refused" -gt 0 ] && echo 1 || echo 0) load_status=${status:-0}"
    if [ "$refused" -gt 0 ] && [ "${status:-0}" != 200 ]; then
        res "RESULT PASS (red: the stale-header build refuses the load)"
        grep '^@assay ' "$OUT/result.txt"; echo "@assay done status=ok"
        touch "$OUT/CATALOG_DONE"; exit 0
    fi
    fail_out "red: the stale-header build was not refused" not_refused
fi

[ "${status:-0}" = 200 ] || fail_out "load refused (HTTP ${status:-none})" load
seqs=$(sed -n "s/.*session blocks for '$ID': \([0-9]*\) engine sequences.*/\1/p" "$OUT/serve.log" | tail -1)
grep -q 'sequences fit at ctx' "$OUT/serve.log" && fail_out "the serve dropped users (sequences fit at ctx)" seqs
[ "${seqs:-0}" = "$USERS" ] || fail_out "engine sequences ${seqs:-none}, want $USERS" seqs
grep -q "KV $KV" "$OUT/serve.log" || fail_out "the serve did not use KV $KV" kv
grep -q 'REFUSED' "$OUT/serve.log" && fail_out "a REFUSED line on a good build" refused
# the memory ledger's hc share on each trunk die: ~172 MiB kept Q8_0, ~646 MiB widened to F32
hc=$(sed -n 's/^qwen4exp mem: die .*(stage.* hc \([0-9]*\) .*/\1/p' "$OUT/serve.log" | sort -n | tail -1)
[ -n "$hc" ] && [ "$hc" -lt 300 ] || fail_out "HC mixers widened (hc ${hc:-?} MiB per trunk die)" hc_widened
res "@assay result load_ok=1 load_s=$((t1 - t0)) seqs=$seqs hc_mib=$hc"
# the engram class on each engram die (raw table ~10.1-10.6 GiB per die, coded ~0.7 GiB less)
awk '/^qwen4exp mem: die [0-9]+ \(engram / { s = $6; gsub(/[^0-9]/, "", s)
        for (i = 7; i < NF; i++) if ($i == "engram") printf "@assay result engram%d_mib=%s\n", s, $(i + 1) }' \
    "$OUT/serve.log" >> "$OUT/result.txt"
if [ "$ENGRAM_INGOT" = 1 ]; then
    . tests/host/qwen4exp_engram_coded.sh
    wsha=$(head -1 "$OUT/files.txt" | awk '{ print substr($2, 1, 12) }')
    why=$(engram_coded_check "$OUT/serve.log" "$LT_STORE/$ID-$wsha.shard00002.gguf" "$MODELDIR/$ING" "$ISZ")
    ok=$?
    res "$why"
    res "@assay result engram_coded=$([ $ok = 0 ] && echo 1 || echo 0)"
    [ $ok = 0 ] || fail_out "the engram is not served from the kept .ingot" engram_raw
fi
# the trunk loaded from its .ingot (decoded at load) exactly when the arm says so
coded=$(grep -c "$ID-[0-9a-f]*\.ingot is a coded GGUF" "$OUT/serve.log")
res "@assay result trunk_coded=$([ "$coded" -gt 0 ] && echo 1 || echo 0)"
[ "$TRUNK_INGOT" = 1 ] && [ "$coded" = 0 ] && fail_out "the trunk was not loaded from its .ingot" trunk_raw
[ "$TRUNK_INGOT" = 0 ] && [ "$coded" != 0 ] && fail_out "a GGUF arm loaded a coded trunk" trunk_coded

die_mib() {   # die_mib <tag>: per-die MiB of the leased dies, as @assay results
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits \
        ${CUDA_VISIBLE_DEVICES:+-i "$CUDA_VISIBLE_DEVICES"} > "$OUT/smi_$1.txt" 2>&1
    awk -F', *' -v tag="$1" '{printf "@assay result %s_die%d_mib=%s\n", tag, NR - 1, $2}' "$OUT/smi_$1.txt" >> "$OUT/result.txt"
}
host_mib() {   # host_mib <tag>: the serve's resident memory split (anonymous = host RAM it
               # holds; file = mmap'd model pages the kernel may drop) + MemAvailable, as @assay
    awk -v tag="$1" '/^(VmHWM|VmRSS|RssAnon|RssFile|RssShmem):/ {
        printf "@assay result %s_%s_mib=%d\n", tag, tolower($1 == "VmHWM:" ? "hwm" : substr($1, 1, length($1) - 1)), $2 / 1024 }' \
        "/proc/$(cat "$OUT/pid")/status" >> "$OUT/result.txt" 2>/dev/null
    awk -v tag="$1" '/^MemAvailable:/ {printf "@assay result %s_memavail_mib=%d\n", tag, $2 / 1024}' /proc/meminfo >> "$OUT/result.txt"
}
die_mib loaded
host_mib loaded
lt_get "$KEY" /local/hardware > "$OUT/hw_loaded.json"

# --- one short request per user, all at once ---------------------------------------------------
ask() {   # ask <i> <max_tokens> <content file>: reply into $OUT/reply_<i>.json
    printf '{"model":"%s","temperature":0,"max_tokens":%s,"stream":false,"messages":[{"role":"user","content":"%s"}]}' \
        "$ID" "$2" "$(tr '\n' ' ' < "$3")" > "$OUT/req_$1.json"
    curl -s -m 3600 -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
        --data-binary @"$OUT/req_$1.json" "http://127.0.0.1:$LT_PORT/v1/chat/completions" > "$OUT/reply_$1.json"
}
for i in $(seq 1 "$USERS"); do
    echo "Request $i: name $((i + 2)) prime numbers and say in one sentence how you checked them." > "$OUT/short_$i.txt"
done
c0=$(date +%s.%N); pids=
for i in $(seq 1 "$USERS"); do ask "$i" 96 "$OUT/short_$i.txt" & pids="$pids $!"; done
for p in $pids; do wait "$p"; done
c1=$(date +%s.%N); okn=0; tok=0
for i in $(seq 1 "$USERS"); do
    t=$(sed -n 's/.*"completion_tokens":\([0-9]*\).*/\1/p' "$OUT/reply_$i.json" | head -1)
    if grep -q '"choices"' "$OUT/reply_$i.json" && [ "${t:-0}" -gt 0 ]; then
        okn=$((okn + 1)); tok=$((tok + t))
    else
        res "user $i: no reply ($(head -c 300 "$OUT/reply_$i.json"))"
    fi
done
awk -v n="$USERS" -v ok="$okn" -v tok="$tok" -v a="$c0" -v b="$c1" 'BEGIN {
    printf "CONCURRENT %d users: %d answered, %d tokens in %.1f s (%.2f tok/s aggregate)\n", n, ok, tok, b - a, tok / (b - a)
    printf "@assay metric step=%d conc_ok=%d conc_agg_tps=%.3f\n", n, ok, tok / (b - a) }' >> "$OUT/result.txt"
grep '^\[req\]' "$OUT/serve.log" | tail -"$USERS" >> "$OUT/result.txt"
die_mib busy
[ "$okn" = "$USERS" ] || fail_out "$okn of $USERS users answered" users

# --- one ~8k-token request alone: ttft and decode tok/s (the catalog's measured numbers) ------
awk 'BEGIN { for (i = 1; i <= 420; i++)
    printf "Note %d: the cache keeps one sequence per user, and each turn appends its tokens to that sequence. ", i;
    printf "Summarise these notes in two sentences." }' > "$OUT/long.txt"
ask long 128 "$OUT/long.txt"
line=$(grep '^\[req\]' "$OUT/serve.log" | tail -1)
res "$line"
echo "$line" | awk '{for (i = 1; i <= NF; i++) { split($i, kv, "="); v[kv[1]] = kv[2] }
    printf "@assay metric step=%d ttft_s=%.2f decode_tps=%.3f prefill_tps=%.2f\n", v["prompt"], v["ttft_ms"] / 1000,
        v["tok_s"], (v["ttft_ms"] > 0 ? v["prefill"] * 1000 / v["ttft_ms"] : 0) }' >> "$OUT/result.txt"
host_mib served
grep -q '"choices"' "$OUT/reply_long.json" || fail_out "the 8k request got no reply" long
# greedy replies, to compare arms (the GGUF trunk vs its .ingot): md5 of each reply's choices
# (text, reasoning, finish reason; not the id or timestamps)
for r in $(seq 1 "$USERS") long; do
    printf '@assay result reply_%s_md5=%s\n' "$r" \
        "$(sed -n 's/.*\("choices".*\)"usage".*/\1/p' "$OUT/reply_$r.json" | md5sum | cut -c1-12)" \
        >> "$OUT/result.txt"
done

res "RESULT PASS"
grep '^@assay ' "$OUT/result.txt"
echo "@assay done status=ok"
touch "$OUT/CATALOG_DONE"
exit 0
