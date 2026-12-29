#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# tests/local/test_publish_catalog.sh — tools/local/publish_catalog.sh end to end with no network
# and no real key: a COPY of catalog/catalog.json signed with the TEST ONLY key, a fake `hf` that
# copies the upload into file:// repos, and build/tests/catalog_check_test (trusts the TEST key).
# Publish lands in both repos and checks; --check sees a tampered copy, a stale one, a missing
# one; a refused manifest, an untrusted key and an upload that never lands all fail.
#
#   make build/tests/catalog_check_test && tests/local/test_publish_catalog.sh
#
# Writes only build/test_publish_catalog/. Prints PASS/FAIL lines and "DONE pass=N fail=N".
set -u
cd "$(dirname "$0")/../.." || exit 1
out=$PWD/build/test_publish_catalog
rm -rf "$out"; mkdir -p "$out/bin" "$out/hf"
pass=0; fail=0
check() { if "${@:2}"; then echo "PASS $1"; pass=$((pass + 1)); else echo "FAIL $1"; fail=$((fail + 1)); fi; }
has() { grep -q -- "$2" "$1"; }

# Both scripts start with their shebang: lines above it ran before $here was set (make -C "").
for s in tools/local/publish_catalog.sh tools/local/sign_catalog.sh; do
    check "$s starts with #!/bin/bash" [ "$(head -1 "$s")" = "#!/bin/bash" ]
done

# hf upload <repo> <dir> . --commit-message M --quiet: copy <dir> into the file:// repo and log
# the call; FAKE_HF_DROP=1 says it uploaded but lands nothing.
cat > "$out/bin/hf" <<'EOF'
#!/bin/bash
[ "$1" = upload ] || exit 2
echo "$*" >> "$FAKE_HF_ROOT/calls.log"
[ "${FAKE_HF_DROP:-0}" = 1 ] && exit 0
mkdir -p "$FAKE_HF_ROOT/$2/resolve/main" && cp "$3"/* "$FAKE_HF_ROOT/$2/resolve/main/"
EOF
chmod +x "$out/bin/hf"

cp catalog/catalog.json "$out/catalog.json"
version=$(sed -n 's/^[[:space:]]*"version":[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$out/catalog.json" | head -1)
export PATH="$out/bin:$PATH" FAKE_HF_ROOT="$out/hf"
export MOLTRA_CATALOG_FILE="$out/catalog.json" MOLTRA_CATALOG_CHECK="$PWD/build/tests/catalog_check_test"
export MOLTRA_CATALOG_KEY="$PWD/tests/local/fixtures/test_catalog.key"
export MOLTRA_CATALOG_HF="file://$out/hf" MOLTRA_CATALOG_REPOS="t/one t/two"
pub=tools/local/publish_catalog.sh
served() { echo "$out/hf/$1/resolve/main"; }

# 1. publish: signed, both repos uploaded and checked
$pub > "$out/1.txt" 2>&1; rc=$?
check "publish exits 0" [ $rc = 0 ]
check "publish says published and verified" has "$out/1.txt" "published and verified: catalog version $version"
check "both repos uploaded, one commit each" [ "$(grep -c "Catalog version $version" "$out/hf/calls.log")" = 2 ]
check "repo two serves what was signed" cmp -s "$(served t/two)/catalog.json" "$out/catalog.json"
check "each repo checked" [ "$(grep -c 'signature ok, same as this checkout' "$out/1.txt")" = 2 ]
check "publish prints one line per step (2 + 2 per repo + 1)" [ "$(wc -l < "$out/1.txt" | tr -d " ")" = 7 ]

# 2. --check: clean
$pub --check > "$out/2.txt" 2>&1
check "--check clean exits 0" [ $? = 0 ]

# 3. --check: a tampered copy in repo two
printf ' ' >> "$(served t/two)/catalog.json"
$pub --check > "$out/3.txt" 2>&1
check "--check tampered exits 1" [ $? = 1 ]
check "--check names the tampered repo" has "$out/3.txt" "t/two: FAIL signature refused"
cp "$out/catalog.json" "$(served t/two)/catalog.json"

# 4. --check: a stale (validly signed, older) catalog in repo one is reported, not refused
sed "s/\"version\": $version,/\"version\": $((version - 1)),/" "$out/catalog.json" > "$(served t/one)/catalog.json"
minisign -S -s "$MOLTRA_CATALOG_KEY" -m "$(served t/one)/catalog.json" -t "TEST ONLY" < /dev/null > /dev/null
$pub --check > "$out/4.txt" 2>&1
check "--check stale exits 0" [ $? = 0 ]
check "--check says the stale repo is not this checkout" has "$out/4.txt" "t/one: serves version $((version - 1)), signature ok, NOT this checkout"

# 5. --check: a missing .minisig
rm "$(served t/one)/catalog.json.minisig"
$pub --check > "$out/5.txt" 2>&1
check "--check missing exits 1" [ $? = 1 ]
check "--check names the missing download" has "$out/5.txt" "t/one: FAIL could not download"

# 6. publish where the upload never lands (repo one keeps its stale, validly signed copy):
#    only the byte compare with what was just signed catches it
minisign -S -s "$MOLTRA_CATALOG_KEY" -m "$(served t/one)/catalog.json" -t "TEST ONLY" < /dev/null > /dev/null
FAKE_HF_DROP=1 $pub > "$out/6.txt" 2>&1
check "dropped upload exits 1" [ $? = 1 ]
check "dropped upload is named" has "$out/6.txt" "t/one: FAIL serves a different catalog.json than was just signed"

# 7. a refused manifest is never uploaded
: > "$out/hf/calls.log"
sed 's/"version": [0-9]*,/"version": "x",/' catalog/catalog.json > "$out/catalog.json"
$pub > "$out/7.txt" 2>&1
check "refused manifest exits 1" [ $? != 0 ]
check "refused manifest uploads nothing" [ ! -s "$out/hf/calls.log" ]

# 8. a key the boxes do not trust is never uploaded
cp catalog/catalog.json "$out/catalog.json"
MOLTRA_CATALOG_KEY="$PWD/tests/local/fixtures/test_untrusted.key" $pub > "$out/8.txt" 2>&1
check "untrusted key exits 1" [ $? != 0 ]
check "untrusted key says why" has "$out/8.txt" "does not verify with the keys the boxes trust"
check "untrusted key uploads nothing" [ ! -s "$out/hf/calls.log" ]

echo "DONE pass=$pass fail=$fail"
[ $fail = 0 ]
