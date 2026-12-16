/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 port plan 2.1 reference (gate G0h): the engram row ids of one token sequence, a
 * self-contained C port of the reference model's batch n-gram hash (transformers
 * modeling_qwen4_moe.py: _shift_right_ignore_eos over the whole sequence, then one mix per
 * n-gram order). Shares no code with Pantheon: its own GGUF key reader, whole-sequence
 * arrays instead of a streaming history. One line per token: the row of each head.
 * Usage: qwen4_ple_hash_ref <model-or-header.gguf> <ids.txt>
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXV 64

static uint64_t g_mult[MAXV], g_off[MAXV], g_voc[MAXV];
static int g_nmult, g_noff, g_nvoc;
static int64_t g_eos = -1, g_ngram = -1, g_hpn = -1;

static int rd(FILE *f, void *p, size_t n) { return fread(p, 1, n, f) == n ? 0 : -1; }

static uint64_t u64(FILE *f) { uint64_t v = 0; rd(f, &v, 8); return v; }

static uint32_t u32(FILE *f) { uint32_t v = 0; rd(f, &v, 4); return v; }

static size_t scalar_size(uint32_t t) {
    static const size_t sz[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    return t < 13 ? sz[t] : 0;
}

/* skip or keep one value of type t; integers land in *ival, uint64 arrays in dst */
static int value(FILE *f, uint32_t t, int64_t *ival, uint64_t *dst, int *ndst) {
    if (t == 8) {
        return fseek(f, (long)u64(f), SEEK_CUR);
    }
    if (t == 9) {
        uint32_t et = u32(f);
        uint64_t n = u64(f);
        if (dst && et == 10 && n <= MAXV) {
            for (uint64_t i = 0; i < n; i++)
                dst[i] = u64(f);
            *ndst = (int)n;
            return 0;
        }
        for (uint64_t i = 0; i < n; i++)
            if (value(f, et, NULL, NULL, NULL) != 0)
                return -1;
        return 0;
    }
    size_t s = scalar_size(t);
    uint64_t v = 0;
    if (s == 0 || rd(f, &v, s) != 0)
        return -1;
    if (ival)
        *ival = (int64_t)v;
    return 0;
}

static int read_keys(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f || u32(f) != 0x46554747u)
        return -1;
    u32(f);
    u64(f);
    const uint64_t nkv = u64(f);
    char key[256];
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t kl = u64(f);
        if (kl >= sizeof(key) || rd(f, key, (size_t)kl) != 0)
            return -1;
        key[kl] = 0;
        const uint32_t t = u32(f);
        int64_t *iv = !strcmp(key, "qwen4exp.ple.eos_token_id") ? &g_eos
                    : !strcmp(key, "qwen4exp.ple.ngram_size") ? &g_ngram
                    : !strcmp(key, "qwen4exp.ple.heads_per_ngram") ? &g_hpn : NULL;
        uint64_t *arr = !strcmp(key, "qwen4exp.ple.layer_multipliers") ? g_mult
                      : !strcmp(key, "qwen4exp.ple.head_offsets") ? g_off
                      : !strcmp(key, "qwen4exp.ple.head_vocab_sizes") ? g_voc : NULL;
        int *na = arr == g_mult ? &g_nmult : arr == g_off ? &g_noff : &g_nvoc;
        if (value(f, t, iv, arr, na) != 0)
            return -1;
    }
    fclose(f);
    return g_eos >= 0 && g_ngram >= 2 && g_hpn >= 1 && g_nmult >= g_ngram &&
           g_noff >= (g_ngram - 1) * g_hpn && g_nvoc == g_noff ? 0 : -1;
}

int main(int argc, char **argv) {
    if (argc != 3 || read_keys(argv[1]) != 0) {
        fprintf(stderr, "usage: %s <gguf with qwen4exp.ple.* keys> <ids.txt>\n", argv[0]);
        return 2;
    }
    FILE *in = fopen(argv[2], "r");
    size_t n = 0, cap = 4096;
    uint64_t *ids = malloc(cap * sizeof(*ids));
    unsigned long v;
    while (in && ids && fscanf(in, "%lu", &v) == 1) {
        if (n == cap)
            ids = realloc(ids, (cap *= 2) * sizeof(*ids));
        ids[n++] = v;
    }
    const int ng = (int)g_ngram;
    uint64_t *sh = malloc((size_t)ng * (n ? n : 1) * sizeof(*sh));
    if (!in || !ids || !sh)
        return 1;
    /* _shift_right_ignore_eos: position p keeps ids[p - s] when p - segment_start >= s, where
     * the segment starts after the last EOS strictly before p; otherwise EOS */
    for (int s = 0; s < ng; s++) {
        long prev_eos = -1;
        for (size_t p = 0; p < n; p++) {
            const long seg = prev_eos + 1;
            const int ok = s == 0 || ((long)p - seg >= s && (long)p - s >= 0);
            sh[(size_t)s * n + p] = ok ? ids[p - (size_t)s] : (uint64_t)g_eos;
            if (ids[p] == (uint64_t)g_eos)
                prev_eos = (long)p;
        }
    }
    for (size_t p = 0; p < n; p++) {
        int first = 1;
        for (int order = 2; order <= ng; order++) {
            uint64_t mix = sh[p] * g_mult[0];
            for (int s = 1; s < order; s++)
                mix ^= sh[(size_t)s * n + p] * g_mult[s];
            for (int h = (order - 2) * (int)g_hpn; h < (order - 1) * (int)g_hpn; h++) {
                printf(first ? "%" PRIu64 : " %" PRIu64, mix % g_voc[h] + g_off[h]);
                first = 0;
            }
        }
        printf("\n");
    }
    free(sh);
    free(ids);
    fclose(in);
    return 0;
}
