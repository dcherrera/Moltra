/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Inkling 2 Mini CPU reference: write the tiny inkling2_loop model (fixed seed) for the llama.cpp
 * oracle and the CPU reference.   Usage: gen_inkling2_tiny [DIR]  (default build/inkling2_tiny)
 *   DIR/inkling2-tiny.gguf       Q8_0 matmuls (the published Q8_0's type split)
 *   DIR/inkling2-tiny-f32.gguf   every tensor F32 (the exact-oracle variant)
 */
#include <stdio.h>
#include <sys/stat.h>

#include "inkling2_tiny.h"

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : "build/inkling2_tiny";
    char q8[512], f32[512];
    mkdir("build", 0755);
    mkdir(dir, 0755);
    snprintf(q8, sizeof q8, "%s/inkling2-tiny.gguf", dir);
    snprintf(f32, sizeof f32, "%s/inkling2-tiny-f32.gguf", dir);
    if (inkling2_tiny_write(q8, 0) != 0 || inkling2_tiny_write(f32, 1) != 0) {
        fprintf(stderr, "gen_inkling2_tiny: write failed under %s\n", dir);
        return 1;
    }
    printf("%s\n%s\n", q8, f32);
    return 0;
}
