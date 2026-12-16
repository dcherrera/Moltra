/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 converter plan 0.3: a converted trunk (+ engram shard, + MTP file) binds through
 * Pantheon's qwen4exp loader. Usage: qwen4exp_load_check <trunk.gguf> [engram.gguf|-] [mtp.gguf]
 */
#include <stdio.h>
#include <string.h>

#include "../src/formats/gguf.h"
#include "../src/models/qwen4exp.h"

int main(int argc, char **argv) {
    if (argc < 2)
        return 2;
    const char *engram = argc > 2 && strcmp(argv[2], "-") != 0 ? argv[2] : NULL;
    pn_gguf_file *g = pn_gguf_open(argv[1]);
    pn_qwen4exp_model *m = g ? pn_qwen4exp_load(g, engram) : NULL;
    int rc = m ? 0 : 1;
    if (m && argc > 3) {
        pn_gguf_file *mg = pn_gguf_open(argv[3]);
        if (!mg || pn_qwen4exp_bind_mtp_file(m, mg) != 0)
            rc = 1;
    }
    if (m)
        printf("qwen4exp_load_check: bound %d layers, engram %llu rows%s%s\n", m->hp.n_layer,
               (unsigned long long)m->engram.ne[1], m->engram_file ? " (shard)" : "",
               m->has_mtp ? ", MTP" : "");
    pn_qwen4exp_free(m);
    if (g)
        pn_gguf_close(g);
    printf("qwen4exp_load_check: %s\n", rc ? "FAIL" : "PASS");
    return rc;
}
