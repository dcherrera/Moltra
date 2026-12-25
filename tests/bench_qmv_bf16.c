/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/* BF16 matvec speed against the memory bound: pn_qmv on a BF16 matrix vs an F32 one of the same bytes (the
 * NEON / AVX2 pn_dot_f32), on 1..N pool threads. Both stream WBYTES of weights per call, so their GB/s should
 * meet at the bandwidth ceiling; a BF16 well below F32 means the dot, not memory, is the bound. Also the same BF16
 * matrix as Q8_0 (the *-q8 profiles): its time per call against BF16's.
 *
 * Usage: bench_qmv_bf16 [threads...]   (default 1 4 10)
 */
#include "src/core/qweight.h"
#include "foundry/threadpool/threadpool.h"
#include "src/oracle/oracle_ops.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define COLS 2048
#define WBYTES ((size_t)512 << 20)
#define REPS 8

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

/* Best of REPS calls (one warm-up first), in seconds. */
static double run(const pn_qweight *w, const float *x, float *y)
{
    double best = 1e9;
    pn_qmv(w, x, y);
    for (int r = 0; r < REPS; r++) {
        double t0 = now_s();
        pn_qmv(w, x, y);
        double t = now_s() - t0;
        best = t < best ? t : best;
    }
    return best;
}

int main(int argc, char **argv)
{
    int rb = (int)(WBYTES / (COLS * 2)), rf = (int)(WBYTES / (COLS * 4));
    uint16_t *b = malloc(WBYTES);
    float *f = malloc(WBYTES), *x = malloc(COLS * sizeof(float)), *y = malloc((size_t)rb * sizeof(float));
    if (!b || !f || !x || !y)
        return 1;
    uint32_t s = 1;
    for (size_t i = 0; i < WBYTES / 2; i++) {
        s = s * 1664525u + 1013904223u;
        b[i] = (uint16_t)(0x3c00u + (s >> 24));   /* ~[0.0078, 0.0156) with a varied mantissa */
    }
    for (size_t i = 0; i < WBYTES / 4; i++) {
        uint32_t u = (uint32_t)b[i] << 16;
        memcpy(&f[i], &u, sizeof(u));
    }
    for (int i = 0; i < COLS; i++)
        x[i] = (float)((i % 7) - 3) * 0.25f;
    pn_qweight wb = { b, GGUF_QUANT_BF16, rb, COLS, COLS * 2, NULL, 0, NULL };
    pn_qweight wf = { f, GGUF_QUANT_F32, rf, COLS, COLS * 4, NULL, 0, NULL };
    size_t q8_stride = COLS / 32 * 34;
    uint8_t *q = malloc((size_t)rb * q8_stride);
    if (!q)
        return 1;
    for (int r = 0; r < rb; r++)
        pn_oracle_quantize_q8_0(COLS, f + (size_t)(r % rf) * COLS, q + (size_t)r * q8_stride);
    pn_qweight wq = { q, GGUF_QUANT_Q8_0, rb, COLS, q8_stride, NULL, 0, NULL };
    int def[] = { 1, 4, 10 }, nt = argc > 1 ? argc - 1 : 3;
    printf("weights %zu MB per call, best of %d\n", WBYTES >> 20, REPS);
    for (int k = 0; k < nt; k++) {
        int t = argc > 1 ? atoi(argv[k + 1]) : def[k];
        fw_pool *p = t > 1 ? fw_pool_new(t) : NULL;
        pn_qmv_set_pool(p);
        double tb = run(&wb, x, y), tf = run(&wf, x, y), tq = run(&wq, x, y);
        double gb = WBYTES / tb / 1e9, gf = WBYTES / tf / 1e9;
        printf("threads %2d  bf16 %6.1f GB/s  f32 %6.1f GB/s  bf16/f32 %.2f  q8 %6.1f GB/s, %.2fx bf16's speed\n", t, gb,
               gf, gb / gf, (double)rb * q8_stride / tq / 1e9, tb / tq);
        pn_qmv_set_pool(NULL);
        if (p)
            fw_pool_free(p);
    }
    free(b), free(f), free(q), free(x), free(y);
    return 0;
}
