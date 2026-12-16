/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 port plan 1.5: encode each line of a text file on its own (message text: specials
 * off) with the tokenizer a GGUF describes, one "[id, id, ...]" line per input line, the
 * format of llama-tokenize --ids. Pair: tests/host/qwen4_tok_gate.sh.
 * Usage: qwen4_tokenize_lines <vocab.gguf> <lines.txt>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/core/bpe_pretokenize.h"
#include "../src/core/engine.h"
#include "../src/formats/gguf.h"

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <vocab.gguf> <lines.txt>\n", argv[0]);
        return 2;
    }
    pn_gguf_file *g = pn_gguf_open(argv[1]);
    ft_tokenizer *tok = g ? pn_tokenizer_from_gguf(g) : NULL;
    FILE *in = fopen(argv[2], "rb");
    if (!tok || !in) {
        fprintf(stderr, "qwen4_tokenize_lines: cannot open %s / %s\n", argv[1], argv[2]);
        return 1;
    }
    char *line = NULL;
    size_t cap = 0;
    ssize_t len;
    while ((len = getline(&line, &cap, in)) >= 0) {
        if (len > 0 && line[len - 1] == '\n')
            line[--len] = 0;
        int n = 0;
        int *ids = pn_bpe_encode(tok, line, &n);
        if (!ids)
            return 1;
        printf("[");
        for (int i = 0; i < n; i++)
            printf(i ? ", %d" : "%d", ids[i]);
        printf("]\n");
        free(ids);
    }
    free(line);
    fclose(in);
    ft_free(tok);
    pn_gguf_close(g);
    return 0;
}
