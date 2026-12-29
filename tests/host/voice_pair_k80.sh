#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# The voice pair (catalog bundle voice-pair: Qwen3-ASR + Kokoro, one K80 die) through the product path: `moltra local`
# on the shipped catalog/catalog.json (signed with the TEST key: tests/local/fixtures/catalog_shipped.minisig; the build
# has LOCAL_TEST_CATALOG_KEY=1), the two models' kept .ingot files linked into a fresh store (no download), then
# POST /local/models/load of voice-pair / pair-die and POST /admin/models/unload. One scheduler job on one whole board
# (--k80 1): this Local is its own box on its own port; it never touches another Local.
# Checks: both rows loaded with "bundle":"voice-pair" on the SAME die; the die holds both (MiB per die); Kokoro speaks a
# line, Qwen3-ASR reads it back (word match); unload by the bundle id frees the die and empties the loaded set; a second
# load after the unload works.
# Env: COMMIT (Moltra sha, cloned and built with CUDA), KOKORO (kokoro-82m.gguf.ingot), ASRM (qwen3-asr-1.7b-bf16.gguf.ingot),
# PORT (8744), W (work dir; default cwd). Results: $W/out/{result.txt,serve.log,...}; "@assay" lines on stdout, ending
# "@assay done status=ok|fail". Tag the job --exp tts --arm voice-pair-k80.
set -u
W=$(cd "${W:-.}" && pwd)
: "${COMMIT:?}" "${KOKORO:?}" "${ASRM:?}"
KOKORO=$(cd "$(dirname "$KOKORO")" && pwd)/$(basename "$KOKORO")
OUT=$W/out
rm -rf "$OUT" "$W/src"
mkdir -p "$OUT"
res() { echo "$*" >> "$OUT/result.txt"; echo "$*"; }
fail_out() { res "RESULT FAIL: $1"; echo "@assay done status=fail reason=$2"; exit 1; }
[ -s "$KOKORO" ] && [ -s "$ASRM" ] || fail_out "missing a model file" files
cd "$W" || exit 1
git clone -q --filter=blob:none https://github.com/dcherrera/Moltra.git src && git -C src checkout -q "$COMMIT" &&
    git -C src submodule update --init -q || fail_out "clone $COMMIT" clone
cd src || exit 1
make -j2 USE_CUDA=1 PORTABLE=1 PN_PTX_REGEN=0 LOCAL_TEST_CATALOG_KEY=1 moltra > "$OUT/build.log" 2>&1 ||
    { tail -20 "$OUT/build.log"; fail_out "build (see build.log)" build; }
export PN_BIN=$W/src/moltra LT_PORT=${PORT:-8744} LT_DIR=$OUT LT_STORE=$OUT/store
. tests/local/lib.sh
trap 'lt_stop' EXIT
res "moltra $(git log --oneline -1 | cut -c1-70), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

# the shipped catalog, test-signed; the store holds each model's kept .ingot as Local's installer leaves it
cp catalog/catalog.json "$OUT/catalog.json"
cp tests/local/fixtures/catalog_shipped.minisig "$OUT/catalog.json.minisig"
mkdir -p "$LT_STORE"
link_model() {   # link_model <catalog id> <.ingot>: <id>-<sha12>.ingot -> the file
    local sha
    sha=$(awk -v id="\"$1\"" '$0 ~ "\"id\": " id {on = 1} on && /"sha256"/ {gsub(/[",]/, "", $2); print $2; exit}' catalog/catalog.json)
    [ -n "$sha" ] || fail_out "no sha256 for $1 in catalog/catalog.json" catalog
    ln -sfn "$2" "$LT_STORE/$1-$(echo "$sha" | cut -c1-12).ingot"
}
link_model kokoro-82m "$KOKORO"
link_model qwen3-asr-1.7b "$ASRM"
ls -l "$LT_STORE" >> "$OUT/result.txt"

lt_start --no-mdns --allow-http --catalog-url "file://$OUT/catalog.json" || fail_out "local did not start" start
KEY=$(lt_pair voicepair)
[ -n "$KEY" ] || fail_out "no pairing" pair
version=$(sed -n 's/.*"version": *\([0-9]*\).*/\1/p' catalog/catalog.json | head -1)
lt_wait 120 sh -c "curl -s -H 'Authorization: Bearer $KEY' http://127.0.0.1:$LT_PORT/local/catalog | grep -q '\"version\":$version'" ||
    fail_out "catalog v$version not accepted (signature?)" catalog_accept
lt_get "$KEY" /local/catalog > "$OUT/catalog_served.json"
grep -q '"voice-pair"' "$OUT/catalog_served.json" || fail_out "the served catalog has no voice-pair" bundle_missing

die_mib() {   # die_mib <tag>: MiB used per leased die, as @assay results
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        ${CUDA_VISIBLE_DEVICES:+-i "$CUDA_VISIBLE_DEVICES"} > "$OUT/smi_$1.txt" 2>&1
    awk -F', *' -v tag="$1" '{printf "@assay result %s_die%d_mib=%s\n", tag, NR - 1, $2}' "$OUT/smi_$1.txt" >> "$OUT/result.txt"
    awk -F', *' '{ print $2 }' "$OUT/smi_$1.txt" | tr '\n' ' '
}
load_pair() {   # load_pair <tag>
    local t0 t1 status
    t0=$(date +%s)
    curl -s -i -m 1800 -X POST -H "Authorization: Bearer $KEY" "http://127.0.0.1:$LT_PORT/local/models/load" \
        -d '{"catalog_id":"voice-pair","profile_id":"pair-die"}' > "$OUT/load_$1.txt"
    t1=$(date +%s)
    status=$(sed -n 's/^HTTP\/1.1 \([0-9]*\).*/\1/p' "$OUT/load_$1.txt" | tail -1)
    res "load $1: HTTP ${status:-none} in $((t1 - t0)) s: $(tail -1 "$OUT/load_$1.txt" | cut -c1-300)"
    res "@assay result load_${1}_s=$((t1 - t0)) load_${1}_status=${status:-0}"
    [ "${status:-0}" = 200 ]
}

die_mib before > /dev/null
load_pair first || { grep -E 'local: load|engine|REFUSED|error' "$OUT/serve.log" | tail -15 >> "$OUT/result.txt"; fail_out "the pair did not load" load; }
lt_get "$KEY" /local/models/loaded > "$OUT/loaded.json"
res "loaded: $(cut -c1-600 "$OUT/loaded.json")"
n_bundle=$(lt_count "$OUT/loaded.json" '"bundle":"voice-pair"')
res "@assay result rows_with_bundle=$n_bundle"
[ "$n_bundle" = 2 ] || fail_out "want 2 rows tagged bundle voice-pair, got $n_bundle" bundle_tag
# both rows on the same die: the units arrays of the two rows are equal
units=$(grep -o '"units":\[[0-9,]*\]' "$OUT/loaded.json" | sort -u)
res "units: $(echo "$units" | tr '\n' ' ')"
[ "$(echo "$units" | wc -l | tr -d ' ')" = 1 ] || fail_out "the two models sit on different dies" same_die
mib=$(die_mib loaded)
res "die MiB after load: $mib"

# speak, then read it back
lt_get "$KEY" /v1/models > "$OUT/v1_models.json"
tts=$(sed 's/},{/}\n{/g' "$OUT/v1_models.json" | awk '/"speech"/ { match($0, /"id":"[^"]*"/); print substr($0, RSTART + 6, RLENGTH - 7); exit }')
asr=$(sed 's/},{/}\n{/g' "$OUT/v1_models.json" | awk '/"transcription"/ { match($0, /"id":"[^"]*"/); print substr($0, RSTART + 6, RLENGTH - 7); exit }')
res "serving: speech=${tts:-none} transcription=${asr:-none}"
[ -n "$tts" ] && [ -n "$asr" ] || fail_out "Connect would not see both rows serving (v1/models)" models
TEXT="The quick brown fox jumps over the lazy dog near the quiet river."
curl -s -m 300 -o "$OUT/pair.wav" -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
    -d "{\"model\":\"$tts\",\"input\":\"$TEXT\",\"voice\":\"af_heart\",\"response_format\":\"wav\",\"seed\":1}" \
    "http://127.0.0.1:$LT_PORT/v1/audio/speech"
bytes=$(wc -c < "$OUT/pair.wav" 2> /dev/null || echo 0)
res "@assay result speak_bytes=$bytes"
[ "$bytes" -gt 48000 ] || fail_out "Kokoro returned $bytes bytes" speak
hyp=$(curl -s -m 600 -H "Authorization: Bearer $KEY" -F "file=@$OUT/pair.wav" -F "model=$asr" -F response_format=json \
    "http://127.0.0.1:$LT_PORT/v1/audio/transcriptions" | sed -n 's/.*"text" *: *"\([^"]*\)".*/\1/p')
res "heard: $hyp"
norm() { echo "$1" | tr 'A-Z' 'a-z' | tr -cd 'a-z \n' | tr -s ' '; }
[ "$(norm "$hyp")" = "$(norm "$TEXT")" ] && match=1 || match=0
res "@assay result readback_exact=$match"
[ -n "$hyp" ] && echo "$(norm "$hyp")" | grep -q "quick brown fox" || fail_out "Qwen3-ASR did not read Kokoro's line back: $hyp" readback

# unload by the bundle id: both go, the die frees; then load again
code=$(curl -s -o "$OUT/unload.txt" -w '%{http_code}' -X POST -H "Authorization: Bearer $KEY" \
    "http://127.0.0.1:$LT_PORT/admin/models/unload" -d '{"name":"voice-pair"}')
res "unload voice-pair: HTTP $code: $(cut -c1-200 "$OUT/unload.txt")"
[ "$code" = 200 ] || fail_out "unload of the bundle refused (HTTP $code)" unload
lt_get "$KEY" /local/models/loaded > "$OUT/loaded_after.json"
left=$(lt_count "$OUT/loaded_after.json" '"catalog_id"')
res "@assay result rows_after_unload=$left"
[ "$left" = 0 ] || fail_out "$left rows still loaded after the unload" unload_rows
sleep 3
res "die MiB after unload: $(die_mib unloaded)"
load_pair second || fail_out "the pair did not load a second time" reload
lt_get "$KEY" /local/models/loaded | grep -q '"bundle":"voice-pair"' || fail_out "second load lost the bundle tag" reload_tag
curl -s -X POST -H "Authorization: Bearer $KEY" "http://127.0.0.1:$LT_PORT/admin/models/unload" -d '{"name":"voice-pair"}' > /dev/null
res "RESULT PASS"
echo "@assay done status=ok"
