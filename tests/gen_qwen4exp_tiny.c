/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 port plan 1.4: write the tiny qwen4exp model (fixed seed) for the llama.cpp oracle
 * and the CPU reference: the one-file form, the two-file form (trunk + engram shard, a
 * standard two-shard split llama.cpp opens from shard 1) and the MTP file.
 *
 * Usage: gen_qwen4exp_tiny [DIR]   (default build/qwen4exp_tiny)
 *   DIR/qwen4exp-tiny.gguf                      one file, engram inside
 *   DIR/qwen4exp-tiny-00001-of-00002.gguf       trunk
 *   DIR/qwen4exp-tiny-00002-of-00002.gguf       engram shard
 *   DIR/qwen4exp-tiny-mtp.gguf                  MTP block (+ its embed/head copy)
 */
#include <stdio.h>

#include "qwen4exp_tiny.h"

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : "build/qwen4exp_tiny";
    tiny_opts one = { .mtp_file = 1 }, two = { .engram_shard = 1 };
    tiny_paths p1, p2;
    if (qwen4exp_tiny_write(dir, "qwen4exp-tiny", &one, &p1) != 0 ||
        qwen4exp_tiny_write(dir, "qwen4exp-tiny", &two, &p2) != 0) {
        fprintf(stderr, "gen_qwen4exp_tiny: write failed under %s\n", dir);
        return 1;
    }
    printf("%s\n%s\n%s\n%s\n", p1.trunk, p2.trunk, p2.engram, p1.mtp);
    return 0;
}
