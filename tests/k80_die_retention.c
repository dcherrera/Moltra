/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Retention check of K80 die memory (ECC off): every listed die's free memory in 256 MiB chunks,
 * filled with a pattern, left for wait_s seconds, read back; each changed byte is a flip. Patterns
 * (a comma list, default ff,00,aa,55): a hex byte, or rN = seeded random bytes (xorshift64 per die,
 * chunk and seed N: a different fill everywhere, like weights). Prints "FLIP dev=.. pattern=.. chunk=..
 * off=.. want=.. got=.. xor=.." (the first 64), "RETENTION dev=.. pattern=.. bytes=.. flips=..", then
 * "RETENTION_RULE PASS|FAIL". Assay: retention_flips (result), per die and pattern
 * retention_flips_dev<d>_p<pattern>.
 * A bank job: argus schedule submit --k80 N ... -- tests/k80_die_retention 0,1,.. 300 [patterns]
 * Usage: k80_die_retention <devices a,b,..> <wait_s> [patterns=ff,00,aa,55] [leave_mib=192]
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "cuda/fc_cuda.h"

enum { MAX_DEV = 12, MAX_CHUNK = 64, MAX_PAT = 32, PRINT = 64 };
#define CHUNK ((size_t)256 << 20)

typedef struct {
    int device;
    fc_cuda_ctx *ctx;
    fc_buffer *chunk[MAX_CHUNK];
    int n;
} die;

/* Pattern k's bytes for die i, chunk c: one byte repeated, or (seed > 0) xorshift64 words. */
static void fill(uint8_t *buf, int byte, int seed, int i, int c) {
    if (seed <= 0) {
        memset(buf, byte, CHUNK);
        return;
    }
    uint64_t x = 0x9E3779B97F4A7C15ull * (uint64_t)(seed * 4096 + i * 64 + c + 1), *w = (uint64_t *)buf;
    for (size_t j = 0; j < CHUNK / 8; j++) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        w[j] = x;
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <devices a,b,..> <wait_s> [patterns=ff,00,aa,55] [leave_mib=192]\n", argv[0]);
        return 2;
    }
    const int wait_s = atoi(argv[2]);
    char pats[256];
    snprintf(pats, sizeof(pats), "%s", argc > 3 ? argv[3] : "ff,00,aa,55");
    const size_t leave = (size_t)(argc > 4 ? atoi(argv[4]) : 192) << 20;
    int byte[MAX_PAT], seed[MAX_PAT], np = 0;
    char name[MAX_PAT][8];
    for (char *s = pats, *end; np < MAX_PAT && *s; s = *end ? end + 1 : end) {
        seed[np] = *s == 'r' ? (int)strtol(s + 1, &end, 10) : 0;
        byte[np] = *s == 'r' ? 0 : (int)strtol(s, &end, 16);
        snprintf(name[np], sizeof(name[np]), *s == 'r' ? "r%d" : "%02x", *s == 'r' ? seed[np] : byte[np]);
        np++;
    }
    die d[MAX_DEV];
    int nd = 0;
    /* not strtok: with it the list stopped after the first die (driver init) */
    for (char *s = argv[1], *end; nd < MAX_DEV && *s; s = *end ? end + 1 : end) {
        memset(&d[nd], 0, sizeof(d[nd]));
        d[nd].device = (int)strtol(s, &end, 10);
        if (!(d[nd].ctx = fc_cuda_init_device(d[nd].device))) {
            fprintf(stderr, "device %d: no context\n", d[nd].device);
            return 1;
        }
        size_t free_b = 0, total_b = 0;
        while (d[nd].n < MAX_CHUNK && fc_mem_info_ctx(d[nd].ctx, &free_b, &total_b) == 0 &&
               free_b > CHUNK + leave && (d[nd].chunk[d[nd].n] = fc_buffer_alloc_ctx(d[nd].ctx, CHUNK)))
            d[nd].n++;
        printf("DIE dev=%d chunks=%d (%zu MiB of %zu MiB)\n", d[nd].device, d[nd].n,
               (size_t)d[nd].n * (CHUNK >> 20), total_b >> 20);
        nd++;
    }
    uint8_t *buf = malloc(CHUNK), *want = malloc(CHUNK);
    if (!buf || !want)
        return 1;
    long total = 0;
    int printed = 0;
    for (int k = 0; k < np; k++) {
        for (int i = 0; i < nd; i++)
            for (int c = 0; c < d[i].n; c++) {
                fill(buf, byte[k], seed[k], i, c);
                fc_buffer_from_cpu_n(d[i].chunk[c], buf, CHUNK);
            }
        for (int i = 0; i < nd; i++)
            fc_sync_ctx(d[i].ctx);
        sleep((unsigned)wait_s);
        for (int i = 0; i < nd; i++) {
            long flips = 0;
            for (int c = 0; c < d[i].n; c++) {
                fill(want, byte[k], seed[k], i, c);
                fc_buffer_to_cpu_n(d[i].chunk[c], buf, CHUNK);
                for (size_t j = 0; j < CHUNK; j++) {
                    if (buf[j] == want[j])
                        continue;
                    flips++;
                    if (printed++ < PRINT)
                        printf("FLIP dev=%d pattern=%s chunk=%d off=%zu want=0x%02x got=0x%02x xor=0x%02x\n",
                               d[i].device, name[k], c, j, want[j], buf[j], buf[j] ^ want[j]);
                }
            }
            printf("RETENTION dev=%d pattern=%s bytes=%zu flips=%ld\n", d[i].device, name[k],
                   (size_t)d[i].n * CHUNK, flips);
            printf("@assay result retention_flips_dev%d_p%s=%ld\n", d[i].device, name[k], flips);
            fflush(stdout);
            total += flips;
        }
    }
    printf("@assay result retention_flips=%ld\n", total);
    printf("RETENTION_RULE %s (flips=%ld)\n", total == 0 ? "PASS" : "FAIL", total);
    free(buf);
    free(want);
    for (int i = 0; i < nd; i++) {
        for (int c = 0; c < d[i].n; c++)
            fc_buffer_free(d[i].chunk[c]);
        fc_cuda_ctx_free(d[i].ctx);
    }
    return total == 0 ? 0 : 1;
}
