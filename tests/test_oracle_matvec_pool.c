/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * The oracle's threaded matvec gives the serial bits: Q8_0, BF16, F16 and F32 weights of a
 * size past PN_ORACLE_MATVEC_MT_MIN, pools of 2-7 threads (row counts that do not divide
 * evenly), every output compared with memcmp. Red: tests/host/oracle_pool_red.sh breaks the
 * row slicing and must see this test fail.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/formats/gguf.h"
#include "../src/oracle/oracle_ops.h"

#define ROWS 1027
#define COLS 1024

static unsigned g_seed = 12345u;

static float frand(void) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return (float)(g_seed >> 8) / (float)(1u << 24) * 2.0f - 1.0f;
}

/* A ROWS x COLS weight of the given type, filled with random values. */
static int make_weight(int type, pn_qweight *w, void **mem) {
    const size_t stride = type == GGUF_QUANT_Q8_0 ? (size_t)COLS / 32 * 34
                          : type == GGUF_QUANT_F32 ? (size_t)COLS * 4 : (size_t)COLS * 2;
    uint8_t *p = malloc(stride * ROWS);
    if (!p)
        return -1;
    for (int r = 0; r < ROWS; r++) {
        uint8_t *row = p + (size_t)r * stride;
        for (int c = 0; c < COLS; c++) {
            const float v = frand();
            if (type == GGUF_QUANT_Q8_0) {
                if (c % 32 == 0) {
                    const uint16_t d = pn_oracle_fp32_to_fp16(0.01f + 0.02f * (frand() + 1.0f));
                    memcpy(row + c / 32 * 34, &d, 2);
                }
                row[c / 32 * 34 + 2 + c % 32] = (uint8_t)(int8_t)(v * 127.0f);
            } else if (type == GGUF_QUANT_BF16) {
                const uint16_t b = pn_oracle_fp32_to_bf16(v);
                memcpy(row + 2 * c, &b, 2);
            } else if (type == GGUF_QUANT_F16) {
                const uint16_t h = pn_oracle_fp32_to_fp16(v);
                memcpy(row + 2 * c, &h, 2);
            } else {
                memcpy(row + 4 * c, &v, 4);
            }
        }
    }
    memset(w, 0, sizeof(*w));
    w->data = p;
    w->type = type;
    w->rows = ROWS;
    w->cols = COLS;
    w->row_stride = stride;
    *mem = p;
    return 0;
}

int main(void) {
    const int types[4] = { GGUF_QUANT_Q8_0, GGUF_QUANT_BF16, GGUF_QUANT_F16, GGUF_QUANT_F32 };
    const char *names[4] = { "Q8_0", "BF16", "F16", "F32" };
    float x[COLS], ys[ROWS], yt[ROWS];
    void *scratch = malloc(pn_oracle_matvec_scratch_bytes(COLS));
    int fail = (long)ROWS * COLS < PN_ORACLE_MATVEC_MT_MIN || !scratch;
    for (int i = 0; i < COLS; i++)
        x[i] = frand() * 3.0f;
    for (int t = 0; t < 4; t++) {
        pn_qweight w;
        void *mem;
        if (make_weight(types[t], &w, &mem) != 0 || pn_oracle_matvec(&w, x, ys, scratch) != 0) {
            fail++;
            continue;
        }
        for (int nt = 2; nt <= 7; nt++) {
            pn_oracle_pool *pool = pn_oracle_pool_new(nt);
            memset(yt, 0xff, sizeof(yt));
            const int rc = pn_oracle_matvec_pool(pool, &w, x, yt, scratch);
            const int same = rc == 0 && pool && memcmp(ys, yt, sizeof(ys)) == 0;
            if (!same) {
                printf("%s with %d threads: %s\n", names[t], nt,
                       !pool ? "pool not started" : "differs from serial");
                fail++;
            }
            pn_oracle_pool_free(pool);
        }
        free(mem);
    }
    free(scratch);
    printf("test_oracle_matvec_pool: %s\n", fail ? "FAIL" : "PASS (4 types x 6 pools, bit-identical)");
    return fail ? 1 : 0;
}
