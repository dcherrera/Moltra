#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# tools/local/publish_catalog.sh — sign catalog/catalog.json and publish it to the catalog
# repos, then check what they serve. Run on David's Mac in a Moltra checkout at the commit
# to publish (a clean origin/main):
#
#   tools/local/publish_catalog.sh            # sign, upload to every repo, check each one
#   tools/local/publish_catalog.sh --check    # only check what each repo serves now
#
# One line per step: the manifest check and the signature (sign_catalog.sh), one upload per
# repo (`hf upload`, with hf's own login), then each repo's catalog.json and .minisig
# downloaded back, checked with the box's parser and the keys the boxes trust, and (after a
# publish) compared byte for byte with what was signed. Exit 0 only when every repo checks.
#
# MOLTRA_CATALOG_REPOS: the repos (default "TeamIDE/moltra-catalog TeamIDE/pantheon-catalog";
# boxes fetch the first and fall back to the second, so both get the same bytes).
# MOLTRA_CATALOG_HF: where they are served (default https://huggingface.co; tests: file://).
# Tests only: MOLTRA_CATALOG_FILE (another catalog.json), MOLTRA_CATALOG_CHECK, MOLTRA_CATALOG_KEY.
# Writes only build/catalog_publish/ (and the .minisig beside the catalog it signs).
set -euo pipefail

here=$(cd "$(dirname "$0")/../.." && pwd)
manifest=${MOLTRA_CATALOG_FILE:-$here/catalog/catalog.json}
repos=${MOLTRA_CATALOG_REPOS:-TeamIDE/moltra-catalog TeamIDE/pantheon-catalog}
hf_base=${MOLTRA_CATALOG_HF:-https://huggingface.co}
check=${MOLTRA_CATALOG_CHECK:-$here/build/tools/catalog_check}
out=$here/build/catalog_publish
mode=${1:-publish}
case "$mode" in
    publish | --check) ;;
    *) echo "usage: publish_catalog.sh [--check]"; exit 2 ;;
esac

# version_of <catalog.json>: the manifest's version number.
version_of() { sed -n 's/^[[:space:]]*"version":[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$1" | head -1; }

git -C "$here" submodule update --init -q
if [ -z "${MOLTRA_CATALOG_CHECK:-}" ]; then
    make -s -C "$here" catalog-check > /dev/null || { echo "make catalog-check failed (run it in $here to see why)"; exit 1; }
fi

if [ "$mode" = publish ]; then
    if [ -z "${MOLTRA_CATALOG_FILE:-}" ]; then
        git -C "$here" diff --quiet HEAD -- catalog/catalog.json ||
            { echo "catalog/catalog.json has uncommitted changes: publish a committed catalog"; exit 1; }
    fi
    command -v hf > /dev/null || { echo "the hf CLI (huggingface_hub) is not installed"; exit 1; }
    "$here/tools/local/sign_catalog.sh" "$manifest"
    version=$(version_of "$manifest")
    rm -rf "$out/upload" && mkdir -p "$out/upload"
    cp "$manifest" "$out/upload/catalog.json"
    cp "$manifest.minisig" "$out/upload/catalog.json.minisig"
    for repo in $repos; do
        hf upload "$repo" "$out/upload" . --commit-message "Catalog version $version" --quiet > /dev/null ||
            { echo "$repo: upload failed"; exit 1; }
        echo "$repo: uploaded version $version"
    done
fi

rc=0
for repo in $repos; do
    got=$out/served/${repo//\//_}
    rm -rf "$got" && mkdir -p "$got"
    if ! curl -sfL -o "$got/catalog.json" "$hf_base/$repo/resolve/main/catalog.json" ||
       ! curl -sfL -o "$got/catalog.json.minisig" "$hf_base/$repo/resolve/main/catalog.json.minisig"; then
        echo "$repo: FAIL could not download catalog.json and its .minisig"; rc=1; continue
    fi
    if ! "$check" "$got/catalog.json" "$got/catalog.json.minisig" > "$got/check.txt" 2>&1; then
        echo "$repo: FAIL $(tail -1 "$got/check.txt")"; rc=1; continue
    fi
    same="same as this checkout"
    cmp -s "$got/catalog.json" "$manifest" || same="NOT this checkout's catalog.json"
    if [ "$mode" = publish ] && [ "$same" != "same as this checkout" ]; then
        echo "$repo: FAIL serves a different catalog.json than was just signed"; rc=1; continue
    fi
    echo "$repo: serves version $(version_of "$got/catalog.json"), signature ok, $same"
done
if [ $rc = 0 ] && [ "$mode" = publish ]; then
    echo "published and verified: catalog version $version"
fi
exit $rc
