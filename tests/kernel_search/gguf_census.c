/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/* gguf_census — tensor-type census of a GGUF file, header only (no tensor data read).
 *
 * Prints one line per tensor ("T <name> <type> <d0>x<d1>[x<d2>] <bytes>") and a summary by
 * (role, type): role is the tensor name with "blk.N." stripped, so every layer's ffn_down_exps
 * folds into one row. The kernel search uses it to know which quant kernels a decode runs.
 *
 * Build: cc -O2 -o build/ks/gguf_census tests/kernel_search/gguf_census.c
 * Run:   gguf_census <model.gguf> [--tensors] */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static FILE *f;

static int rd(void *p, size_t n) { return fread(p, 1, n, f) == n ? 0 : -1; }
static uint64_t u64(void) { uint64_t v = 0; rd(&v, 8); return v; }
static uint32_t u32(void) { uint32_t v = 0; rd(&v, 4); return v; }

static char *str(void)
{
    uint64_t n = u64();
    char *s = malloc(n + 1);
    if (!s || rd(s, n)) { fprintf(stderr, "bad string\n"); exit(1); }
    s[n] = 0;
    return s;
}

static void skip_val(uint32_t t);

static void skip_scalar(uint32_t t)
{
    static const int sz[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    if (t == 8) { free(str()); return; }
    if (t > 12 || sz[t] == 0) { fprintf(stderr, "bad kv type %u\n", t); exit(1); }
    fseek(f, sz[t], SEEK_CUR);
}

static void skip_val(uint32_t t)
{
    if (t == 9) {
        uint32_t et = u32();
        uint64_t n = u64();
        for (uint64_t i = 0; i < n; i++)
            skip_val(et);
        return;
    }
    skip_scalar(t);
}

/* Bytes per block and elements per block of the GGML types a Qwen3.6 file carries. */
static void type_info(uint32_t t, const char **name, int *bs, int *be)
{
    switch (t) {
    case 0:  *name = "F32";  *bs = 4;   *be = 1;   break;
    case 1:  *name = "F16";  *bs = 2;   *be = 1;   break;
    case 8:  *name = "Q8_0"; *bs = 34;  *be = 32;  break;
    case 10: *name = "Q2_K"; *bs = 84;  *be = 256; break;
    case 11: *name = "Q3_K"; *bs = 110; *be = 256; break;
    case 12: *name = "Q4_K"; *bs = 144; *be = 256; break;
    case 13: *name = "Q5_K"; *bs = 176; *be = 256; break;
    case 14: *name = "Q6_K"; *bs = 210; *be = 256; break;
    case 30: *name = "BF16"; *bs = 2;   *be = 1;   break;
    default: *name = "other"; *bs = 0;  *be = 1;   break;
    }
}

#define MAXR 256
static struct { char role[96]; const char *type; long n; double bytes; } rows[MAXR];
static int nrows;

static void add(const char *role, const char *type, double bytes)
{
    for (int i = 0; i < nrows; i++)
        if (!strcmp(rows[i].role, role) && rows[i].type == type) {
            rows[i].n++;
            rows[i].bytes += bytes;
            return;
        }
    if (nrows == MAXR)
        return;
    snprintf(rows[nrows].role, sizeof(rows[nrows].role), "%s", role);
    rows[nrows].type = type;
    rows[nrows].n = 1;
    rows[nrows].bytes = bytes;
    nrows++;
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: gguf_census <model.gguf> [--tensors]\n"); return 2; }
    int show = argc > 2 && !strcmp(argv[2], "--tensors");
    f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    char magic[4];
    if (rd(magic, 4) || memcmp(magic, "GGUF", 4)) { fprintf(stderr, "not GGUF\n"); return 1; }
    uint32_t ver = u32();
    uint64_t nt = u64(), nkv = u64();
    for (uint64_t i = 0; i < nkv; i++) {
        free(str());
        skip_val(u32());
    }
    double total = 0;
    for (uint64_t i = 0; i < nt; i++) {
        char *name = str();
        uint32_t nd = u32();
        uint64_t d[4] = { 1, 1, 1, 1 }, ne = 1;
        for (uint32_t k = 0; k < nd && k < 4; k++) { d[k] = u64(); ne *= d[k]; }
        uint32_t t = u32();
        (void)u64(); /* offset */
        const char *tn; int bs, be;
        type_info(t, &tn, &bs, &be);
        double bytes = (double)ne / be * bs;
        total += bytes;
        if (show)
            printf("T %s %s %llux%llux%llu %.0f\n", name, tn, (unsigned long long)d[0],
                   (unsigned long long)d[1], (unsigned long long)d[2], bytes);
        const char *role = name;
        if (!strncmp(name, "blk.", 4)) {
            const char *dot = strchr(name + 4, '.');
            if (dot) role = dot + 1;
        }
        add(role, tn, bytes);
        free(name);
    }
    printf("GGUF v%u tensors=%llu total=%.3f GB\n", ver, (unsigned long long)nt, total / 1e9);
    for (int i = 0; i < nrows; i++)
        printf("R %-28s %-5s n=%-3ld %9.1f MB\n", rows[i].role, rows[i].type, rows[i].n,
               rows[i].bytes / 1e6);
    return 0;
}
