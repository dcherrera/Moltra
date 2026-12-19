/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Inkling 2 Mini test tools: the token ids of a prompt file (inkling2_route_dump, inkling2_fwd_dump). A path ending
 * in ".txt" is text, tokenized with the model GGUF's own vocab and merges (pn_bpe_encode) and the ids written to
 * <path>.ids; anything else holds token ids as decimal numbers separated by anything else.
 */
#ifndef PN_TESTS_INKLING2_TOKENS_H
#define PN_TESTS_INKLING2_TOKENS_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/core/bpe_pretokenize.h"
#include "../src/core/engine.h"
#include "../src/models/inkling2.h"

/** Token ids of the text file `path` from the model's own tokenizer; the ids also written to `path`.ids. */
static int *tokenize_text(pn_ik_model *m, const char *path, int *count) {
    FILE *f = fopen(path, "rb");
    char *text = NULL, ids_path[4096];
    long size;
    int *ids = NULL;
    ft_tokenizer *tok;

    if (!f || fseek(f, 0, SEEK_END) != 0 || (size = ftell(f)) < 0 || fseek(f, 0, SEEK_SET) != 0 ||
        !(text = malloc((size_t)size + 1)) || fread(text, 1, (size_t)size, f) != (size_t)size) {
        if (f)
            fclose(f);
        free(text);
        return NULL;
    }
    fclose(f);
    text[size] = '\0';
    tok = pn_tokenizer_from_gguf(m->gguf);
    if (tok)
        ids = pn_bpe_encode(tok, text, count);
    free(text);
    snprintf(ids_path, sizeof ids_path, "%s.ids", path);
    if (ids && (f = fopen(ids_path, "w"))) {
        for (int i = 0; i < *count; i++)
            fprintf(f, "%d\n", ids[i]);
        fclose(f);
    }
    return ids;
}

/** Token ids from `path`: every maximal run of decimal digits. */
static int *read_tokens(const char *path, int *count) {
    FILE *f = fopen(path, "rb");
    int *ids = NULL, n = 0, cap = 0, c, in = 0;
    long value = 0;

    if (!f)
        return NULL;
    while ((c = fgetc(f)) != EOF || in) {
        if (c >= '0' && c <= '9') {
            value = value * 10 + (c - '0');
            in = 1;
            continue;
        }
        if (in) {
            if (n == cap) {
                int *grown = realloc(ids, (size_t)(cap = cap ? 2 * cap : 4096) * sizeof(int));
                if (!grown) {
                    free(ids);
                    fclose(f);
                    return NULL;
                }
                ids = grown;
            }
            ids[n++] = (int)value;
            value = 0;
            in = 0;
        }
        if (c == EOF)
            break;
    }
    fclose(f);
    *count = n;
    return ids;
}

/** The ids of `path` (text or ids, see the file note); NULL when there are none. */
static int *inkling2_tokens(pn_ik_model *m, const char *path, int *count) {
    const size_t len = strlen(path);

    return len > 4 && strcmp(path + len - 4, ".txt") == 0 ? tokenize_text(m, path, count) : read_tokens(path, count);
}

#endif /* PN_TESTS_INKLING2_TOKENS_H */
