/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_qwen3_asr_detok.c
 * @brief  The transcript's token text: on a byte-level BPE vocab (Qwen's) each token's symbols map back to the
 *         bytes they stand for (Ġ -> space, Ã¤ -> ä, a character split over two tokens joins to its UTF-8 bytes),
 *         special tokens stay as written; a non-byte-level vocab is passed through.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/core/engine.h"
#include "../src/models/qwen3_asr_load.h"

static int failures;

/* The tokens' bytes joined, as the decode loop appends them. */
static void expect(ft_tokenizer *tok, const int *ids, int n, const char *want)
{
    char got[256] = "";
    for (int i = 0; i < n; i++) {
        char *b = pn_asr_token_bytes(tok, ids[i]);
        if (!b) {
            snprintf(got, sizeof(got), "(null)");
            break;
        }
        strncat(got, b, sizeof(got) - strlen(got) - 1);
        free(b);
    }
    if (strcmp(got, want) != 0) {
        fprintf(stderr, "FAIL token bytes = \"%s\", want \"%s\"\n", got, want);
        failures++;
    }
}

int main(void)
{
    ft_tokenizer *tok = ft_new();
    const char *vocab[] = {
        "The", "\xc4\xa0" "office", "\xc4\xa0" "for", "Biosph", "\xc3\x83\xc2\xa4", "re", "\xc3\x83", "\xc2\xa4",
        "language", "\xc4\xa0German", "<asr_text>", "\xc4\x8a",
    };
    for (size_t i = 0; i < sizeof(vocab) / sizeof(vocab[0]); i++)
        ft_add_token(tok, vocab[i]);
    ft_set_model_type(tok, 0);   /* byte-level BPE */
    int words[] = { 0, 1, 2 }, umlaut[] = { 3, 4, 5 }, split[] = { 3, 6, 7, 5 }, tagged[] = { 8, 9, 10, 0, 11 };
    expect(tok, words, 3, "The office for");
    expect(tok, umlaut, 3, "Biosph\xc3\xa4re");
    expect(tok, split, 4, "Biosph\xc3\xa4re");
    expect(tok, tagged, 5, "language German<asr_text>The\n");
    ft_set_model_type(tok, 1);   /* not byte-level: as stored */
    expect(tok, words, 2, "The\xc4\xa0" "office");
    ft_free(tok);
    printf("test_qwen3_asr_detok: %s\n", failures ? "FAIL" : "ok");
    return failures ? 1 : 0;
}
