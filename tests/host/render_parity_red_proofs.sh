#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# render_parity_red_proofs.sh: prove the render-parity tests can fail.
# Reverts each fix in turn (one source mutation), rebuilds the parity and
# projection tests, and prints how many pinned rows / projection tests fail.
# Every mutation is restored with `git checkout` before the next one, so run it
# on a clean tree.  Usage (repo root): bash tests/host/render_parity_red_proofs.sh
# Exit 0 = baseline and restored green, every mutation applied (its text found
# exactly once) and red; 1 otherwise; 2 setup error.
set -u
[ -f tests/template_parity_qwen_pins.h ] || { echo "run from the repo root"; exit 2; }
if ! git diff --quiet -- src; then echo "src/ has uncommitted changes"; exit 2; fi

# name#file#old text#new text (literal)
MUTATIONS=(
'D3 merge#src/serve/serve_prompt_tokens.c#!message_is_tool(messages, n_messages, i - 1),#true,'
'D3 merge (close)#src/serve/serve_prompt_tokens.c#!message_is_tool(messages, n_messages, i + 1));#true);'
'D4 builder trim#src/serve/serve_prompt_tokens.c#if (!model->chat_trim_content || !content) return content;#return content;'
'D4 join trim#src/serve/tool_calling.c#: dup_trim(content ? content : "", content ? content + strlen(content) : "");#: strdup(content ? content : "");'
'D5 tojson#src/serve/tool_calling.c#else                         jr_to_json_tojson(v, jw);#else                         jr_to_json(v, jw);'
'D5 float repr#src/serve/json_reader.c#for (int precision = 1; precision <= 17;#for (int precision = 17; precision <= 17;'
'D7 ids#src/serve/serve_prompt_tokens.c#if (open_id >= 0 && close_id >= 0) {#if (0) {'
'projection trim#src/serve/serve_prompt_tokens.c#template_content(model, joined ? joined : content, &trimmed);#joined ? joined : content; (void)template_content;'
)
bad=0

# Replace MUT_OLD with MUT_NEW in $1, literally. Exit 3 unless MUT_OLD occurs exactly once.
replace_once() {
    perl -e '
        my ($f) = @ARGV;
        my ($old, $new) = @ENV{qw(MUT_OLD MUT_NEW)};
        open(my $h, "<", $f) or exit 2;
        my $s = do { local $/; <$h> };
        close($h);
        my ($n, $at) = (0, 0);
        while (($at = index($s, $old, $at)) >= 0) { $n++; $at += length($old); }
        exit 3 unless $n == 1;
        substr($s, index($s, $old), length($old)) = $new;
        open($h, ">", $f) or exit 2;
        print $h $s;
        close($h) or exit 2;
    ' "$1"
}

# run_case: rebuild both tests and print their failures. 0 = green, 1 = red, 3 = no build.
run_case() {
    rm -f tests/test_template_parity_qwen tests/test_prefix_projection
    make USE_BLAS=1 tests/test_template_parity_qwen tests/test_prefix_projection \
        > build/red_proof_build.log 2>&1 || { echo "  BUILD FAILED (see build/red_proof_build.log)"; return 3; }
    local pins proj prc
    pins=$(./tests/test_template_parity_qwen 2>&1 | grep -c "PIN MISMATCH")
    proj=$(./tests/test_prefix_projection 2>&1 | grep -E "total" | sed 's/\x1b\[[0-9;]*m//g')
    ./tests/test_prefix_projection > /dev/null 2>&1
    prc=$?
    echo "  parity: $pins of $(grep -c '^{ ' tests/template_parity_qwen_pins.h) rows mismatch; projection: $proj"
    [ "$pins" = 0 ] && [ "$prc" = 0 ] && return 0
    return 1
}

mkdir -p build
echo "baseline"
run_case || bad=1
for m in "${MUTATIONS[@]}"; do
    IFS='#' read -r name file old new <<< "$m"
    echo "$name ($file)"
    if ! MUT_OLD=$old MUT_NEW=$new replace_once "$file"; then
        echo "  mutation not applied (text not found exactly once)"
        bad=1
        continue
    fi
    rm -f "build/lib/$file.o"
    run_case
    [ $? = 1 ] || { echo "  NOT RED"; bad=1; }
    git checkout -- "$file"
    rm -f "build/lib/$file.o"
done
echo "restored"
run_case || bad=1
exit "$bad"
