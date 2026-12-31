/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Retention check of K80 die memory (ECC off): every listed die's free memory in 256 MiB chunks,
 * filled with a pattern, left for wait_s seconds, read back; each changed byte is a flip. Patterns
 * 0xFF, 0x00, 0xAA, 0x55. Prints "FLIP dev=.. pattern=.. chunk=.. off=.. got=.. xor=.." (the first 64),
 * "RETENTION dev=.. pattern=.. bytes=.. flips=..", then "RETENTION_RULE PASS|FAIL". Assay: retention_flips
 * (result), per die and pattern retention_flips_dev<d>_p<pattern>.
 * A bank job: argus schedule submit --k80 N ... -- tests/k80_die_retention 0,1,.. 300
 * Usage: k80_die_retention <devices a,b,..> <wait_s> [leave_mib=192]
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "cuda/fc_cuda.h"

enum { MAX_DEV = 12, MAX_CHUNK = 64, PRINT = 64 };
#define CHUNK ((size_t)256 << 20)

typedef struct {
    int device;
    fc_cuda_ctx *ctx;
    fc_buffer *chunk[MAX_CHUNK];
    int n;
} die;

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <devices a,b,..> <wait_s> [leave_mib=192]\n", argv[0]);
        return 2;
    }
    const int wait_s = atoi(argv[2]);
    const size_t leave = (size_t)(argc > 3 ? atoi(argv[3]) : 192) << 20;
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
    uint8_t *buf = malloc(CHUNK);
    if (!buf)
        return 1;
    static const uint8_t pattern[] = { 0xFF, 0x00, 0xAA, 0x55 };
    long total = 0;
    int printed = 0;
    for (size_t k = 0; k < sizeof(pattern); k++) {
        memset(buf, pattern[k], CHUNK);
        for (int i = 0; i < nd; i++)
            for (int c = 0; c < d[i].n; c++)
                fc_buffer_from_cpu_n(d[i].chunk[c], buf, CHUNK);
        for (int i = 0; i < nd; i++)
            fc_sync_ctx(d[i].ctx);
        sleep((unsigned)wait_s);
        for (int i = 0; i < nd; i++) {
            long flips = 0;
            for (int c = 0; c < d[i].n; c++) {
                fc_buffer_to_cpu_n(d[i].chunk[c], buf, CHUNK);
                for (size_t j = 0; j < CHUNK; j++) {
                    if (buf[j] == pattern[k])
                        continue;
                    flips++;
                    if (printed++ < PRINT)
                        printf("FLIP dev=%d pattern=0x%02x chunk=%d off=%zu got=0x%02x xor=0x%02x\n", d[i].device,
                               pattern[k], c, j, buf[j], buf[j] ^ pattern[k]);
                }
            }
            printf("RETENTION dev=%d pattern=0x%02x bytes=%zu flips=%ld\n", d[i].device, pattern[k],
                   (size_t)d[i].n * CHUNK, flips);
            printf("@assay result retention_flips_dev%d_p%02x=%ld\n", d[i].device, pattern[k], flips);
            fflush(stdout);
            total += flips;
        }
    }
    printf("@assay result retention_flips=%ld\n", total);
    printf("RETENTION_RULE %s (flips=%ld)\n", total == 0 ? "PASS" : "FAIL", total);
    free(buf);
    for (int i = 0; i < nd; i++) {
        for (int c = 0; c < d[i].n; c++)
            fc_buffer_free(d[i].chunk[c]);
        fc_cuda_ctx_free(d[i].ctx);
    }
    return total == 0 ? 0 : 1;
}
