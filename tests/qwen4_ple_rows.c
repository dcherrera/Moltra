/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 port plan 2.1: Pantheon's engram row ids for one token sequence, one line per token
 * (the row of each head), with the qwen4exp.ple.* constants of a GGUF (a header-only copy
 * works). Pair: tests/host/qwen4_ple_hash_ref.py, tests/host/qwen4_ple_gate.sh.
 * Usage: qwen4_ple_rows <model-or-header.gguf> <ids.txt>
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

#include "../src/formats/gguf.h"
#include "../src/models/qwen4exp.h"

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <gguf> <ids.txt>\n", argv[0]);
        return 2;
    }
    pn_gguf_file *g = pn_gguf_open(argv[1]);
    pn_qwen4exp_hparams hp;
    FILE *in = fopen(argv[2], "r");
    if (!g || !in || pn_qwen4exp_read_hparams(g, &hp) < 0 || hp.ple_layer < 0) {
        fprintf(stderr, "qwen4_ple_rows: cannot read %s / %s\n", argv[1], argv[2]);
        return 1;
    }
    pn_qwen4exp_ple_ctx ctx;
    pn_qwen4exp_ple_ctx_init(&ctx, &hp);
    unsigned long tok = 0;
    uint64_t rows[PN_QWEN4EXP_MAX_PLE_HEADS];
    while (fscanf(in, "%lu", &tok) == 1) {
        pn_qwen4exp_ple_rows(&hp, &ctx, (uint32_t)tok, rows);
        for (int h = 0; h < hp.ple_n_heads; h++)
            printf(h ? " %" PRIu64 : "%" PRIu64, rows[h]);
        printf("\n");
        pn_qwen4exp_ple_ctx_push(&ctx, &hp, (uint32_t)tok);
    }
    fclose(in);
    pn_gguf_close(g);
    return 0;
}
