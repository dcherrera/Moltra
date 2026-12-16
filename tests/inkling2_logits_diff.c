/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Inkling 2 Mini oracle noise floor: max|a - b| / (1 + max|b|) of two llama.cpp logits.bin files (same prompt,
 * different threads or chunking). Usage: inkling2_logits_diff a.bin b.bin
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static float *load(const char *path, long *n) {
    FILE *f = fopen(path, "rb");
    float *v;
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    *n = ftell(f) / 4;
    fseek(f, 0, SEEK_SET);
    v = malloc((size_t)*n * 4);
    if (v && fread(v, 4, (size_t)*n, f) != (size_t)*n) {
        free(v);
        v = NULL;
    }
    fclose(f);
    return v;
}

int main(int argc, char **argv) {
    long na = 0, nb = 0;
    float *a = argc == 3 ? load(argv[1], &na) : NULL, *b = argc == 3 ? load(argv[2], &nb) : NULL, d = 0.0f, s = 0.0f;
    if (!a || !b || na != nb) {
        fprintf(stderr, "usage: inkling2_logits_diff a.bin b.bin (same size)\n");
        return 2;
    }
    for (long i = 0; i < na; i++) {
        d = fmaxf(d, fabsf(a[i] - b[i]));
        s = fmaxf(s, fabsf(b[i]));
    }
    printf("max|d| %.3g  rel %.3g  (%ld values)\n", d, d / (1.0f + s), na);
    return 0;
}
