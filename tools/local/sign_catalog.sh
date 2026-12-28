check=${MOLTRA_CATALOG_CHECK:-$here/build/tools/catalog_check}
if [ -z "${MOLTRA_CATALOG_CHECK:-}" ]; then
    make -s -C "$here" catalog-check > /dev/null || { echo "make catalog-check failed (run it in $here to see why)"; exit 1; }
fi
#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# tools/local/sign_catalog.sh — sign a Moltra Local catalog manifest.
# Run on David's Mac. Everything secret stays inside minisign: this script never
# reads, copies or prints the secret key file; it only passes its path to
# `minisign -S` (the keys have no password, the same as TeamIDE's ~/.tauri updater key).
#
#   tools/local/sign_catalog.sh catalog.json                # current key
#   tools/local/sign_catalog.sh catalog.json --backup       # backup key
#   MOLTRA_CATALOG_KEY=/path/to/key tools/local/sign_catalog.sh catalog.json
#   (the old name PANTHEON_CATALOG_KEY is read when MOLTRA_CATALOG_KEY is not set)
#
# Default key paths: ~/.minisign/pantheon-catalog.key (current) and
# ~/.minisign/pantheon-catalog-backup.key (backup; keep it on separate media). The key
# files keep their names after the rename to Moltra: same keys, same signatures.
#
# Keys (done 2026-10-27, no password, same pattern as TeamIDE's ~/.tauri key):
#   minisign -G -W -p ~/.minisign/pantheon-catalog.pub        -s ~/.minisign/pantheon-catalog.key
#   minisign -G -W -p ~/.minisign/pantheon-catalog-backup.pub -s ~/.minisign/pantheon-catalog-backup.key
# Then paste the second line of each .pub ("RW...") into src/local/catalog_keys.h
# (PN_CATALOG_KEY_CURRENT / PN_CATALOG_KEY_BACKUP). The .pub files are public;
# the .key files never go on the VPS, in CI or in any repo.
#
# The manifest is checked first with the same parser the box uses (build/tools/catalog_check,
# `make catalog-check`: seconds, no engine build), and after signing the signature is checked
# with the keys the boxes trust. MOLTRA_CATALOG_CHECK names another checker (tests only).
# tools/local/publish_catalog.sh runs this, uploads, and checks what the repos serve.
# Publish catalog.json and catalog.json.minisig side by side.
set -euo pipefail

manifest=${1:?usage: sign_catalog.sh <catalog.json> [--backup]}
which_key=${2:-}
here=$(cd "$(dirname "$0")/../.." && pwd)

# catalog_key [--backup]: MOLTRA_CATALOG_KEY, else PANTHEON_CATALOG_KEY, else the default path.
catalog_key() {
    local def=$HOME/.minisign/pantheon-catalog.key
    [ "${1:-}" = "--backup" ] && def=$HOME/.minisign/pantheon-catalog-backup.key
    echo "${MOLTRA_CATALOG_KEY:-${PANTHEON_CATALOG_KEY:-$def}}"
}
key=$(catalog_key "$which_key")

command -v minisign > /dev/null || { echo "minisign is not installed (brew install minisign)"; exit 1; }
[ -f "$key" ] || { echo "no secret key at $key (see the setup notes at the top of this script)"; exit 1; }
check=${MOLTRA_CATALOG_CHECK:-$here/build/tools/catalog_check}
if [ -z "${MOLTRA_CATALOG_CHECK:-}" ]; then
    make -s -C "$here" catalog-check > /dev/null || { echo "make catalog-check failed (run it in $here to see why)"; exit 1; }
fi

"$check" "$manifest"
if grep -Eq '"revision":[[:space:]]*"0{40}"' "$manifest"; then
    echo "placeholder revision (40 zeros) in $manifest: put each file's HF upload commit in first"
    exit 1
fi
version=$(sed -n 's/^[[:space:]]*"version":[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$manifest" | head -1)
minisign -S -s "$key" -m "$manifest" -x "$manifest.minisig" -t "pantheon catalog version $version"
"$check" "$manifest" "$manifest.minisig" > /dev/null || { echo "the new signature does not verify with the keys the boxes trust"; exit 1; }
echo "signed and verified: $manifest.minisig (version $version)"
