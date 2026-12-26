/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   llama_q8_load.c
 * @brief  Q8_0 at load for the dense llama-family quantized weights (see llama_q8_load.h).
 *
 * @status Done.
 * @issues - MoE experts and the router are not converted.
 * @todo   None
 */
#include "llama_q8_load.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../core/engine_pool.h"
#include "../formats/gguf_dequant.h"
#include "../oracle/oracle_ops.h"
#ifdef USE_THREADS
#include "foundry/threadpool/threadpool.h"
#endif

#define Q8_BLOCK 32
#define Q8_BYTES 34

typedef struct {
    const pn_qweight *src;
    uint8_t *dst;
    size_t dst_stride;
    int failed;
} q8_job;

static void rows_to_q8(int start, int end, void *arg)
{
    q8_job *j = arg;
    const pn_qweight *w = j->src;
    float *row = malloc((size_t)w->cols * sizeof(float));
    if (!row) {
        j->failed = 1;
        return;
    }
    for (int r = start; r < end; r++) {
        const uint8_t *in = (const uint8_t *)w->data + (size_t)r * w->row_stride;
        if (w->type == GGUF_QUANT_BF16) {
            for (int c = 0; c < w->cols; c++) {
                uint32_t u = (uint32_t)((const uint16_t *)in)[c] << 16;
                memcpy(&row[c], &u, sizeof(u));
            }
        } else {
            pn_dequantize(in, row, (size_t)w->cols, w->type);
        }
        pn_oracle_quantize_q8_0(w->cols, row, j->dst + (size_t)r * j->dst_stride);
    }
    free(row);
}

static int own(pn_llama_qweights *qw, void *p)
{
    if (qw->n_owned == qw->cap_owned) {
        int cap = qw->cap_owned * 2 + 16;
        void **g = realloc(qw->owned, (size_t)cap * sizeof(void *));
        if (!g)
            return -1;
        qw->owned = g;
        qw->cap_owned = cap;
    }
    qw->owned[qw->n_owned++] = p;
    return 0;
}

/* 1 converted, 0 kept as is, -1 out of memory. */
static int to_q8(pn_llama_qweights *qw, pn_qweight *w, struct fw_pool *pool)
{
    int convertible = w->type == GGUF_QUANT_F32 || w->type == GGUF_QUANT_F16 || w->type == GGUF_QUANT_BF16;
    if (!w->data || !convertible || w->cols % Q8_BLOCK != 0 || w->rows <= 0)
        return 0;
    q8_job j = { w, NULL, (size_t)(w->cols / Q8_BLOCK) * Q8_BYTES, 0 };
    j.dst = malloc((size_t)w->rows * j.dst_stride);
    if (!j.dst || own(qw, j.dst) != 0) {
        free(j.dst);
        return -1;
    }
#ifdef USE_THREADS
    fw_for(pool, w->rows, rows_to_q8, &j);
#else
    (void)pool;
    rows_to_q8(0, w->rows, &j);
#endif
    if (j.failed)
        return -1;
    w->data = j.dst;
    w->type = GGUF_QUANT_Q8_0;
    w->row_stride = j.dst_stride;
    return 1;
}

int pn_llama_qweights_to_q8(pn_llama_qweights *qw)
{
    if (!qw || !qw->layers)
        return -1;
    struct fw_pool *pool = pn_engine_pool_acquire();
    int n = 0, rc = to_q8(qw, &qw->output, pool);
    n += rc > 0;
    for (int i = 0; i < qw->n_layers && rc >= 0; i++) {
        pn_llama_qlayer *l = &qw->layers[i];
        pn_qweight *m[] = { &l->wq, &l->wk, &l->wv, &l->wo, &l->w_gate, &l->w_up, &l->w_down };
        for (size_t k = 0; k < sizeof(m) / sizeof(m[0]) && rc >= 0; k++) {
            rc = to_q8(qw, m[k], pool);
            n += rc > 0;
        }
    }
    pn_engine_pool_release(pool);
    return rc < 0 ? -1 : n;
}
