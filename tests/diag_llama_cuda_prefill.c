/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   diag_llama_cuda_prefill.c
 * @brief  Diagnostic (not for merge): the on-die batched prefill of a fixed prompt, run TRIALS times
 *         on the tiny Qwen3-ASR decoder; prints which device buffer first differs between trials.
 * @status Diagnostic.
 * @issues None
 * @todo   None
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/models/llama.h"
#include "../src/models/llama_cuda_internal.h"
#include "qwen3_asr_tiny.h"

#define TRIALS 6

static uint64_t fnv(const void *p, size_t n)
{
    const unsigned char *b = p;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++)
        h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

static uint64_t buf_hash(fc_buffer *b, size_t bytes)
{
    float *h = malloc(bytes);
    if (!h)
        return 0;
    fc_buffer_to_cpu_n(b, h, bytes);
    uint64_t r = fnv(h, bytes);
    free(h);
    return r;
}

int main(int argc, char **argv)
{
    int n_tok = argc > 1 ? atoi(argv[1]) : 71;
    mkdir("build", 0755);
    mkdir("build/diag_prefill", 0755);
    if (qwen3_asr_tiny_write("build/diag_prefill/t.gguf") != 0)
        return 2;
    pn_model *m = pn_load("build/diag_prefill/t.gguf");
    pn_state *st = m ? pn_state_new(m) : NULL;
    pn_llama_gpu *g = m ? (pn_llama_gpu *)m->gpu : NULL;
    if (!st || !g || !g->on_die) {
        printf("no on-die model\n");
        return 3;
    }
    uint32_t *tok = malloc((size_t)n_tok * sizeof *tok);
    for (int i = 0; i < n_tok; i++)
        tok[i] = (uint32_t)((i * 37 + 11) % 500);
    enum { H_LOGITS, H_X, H_Q, H_K, H_ATTN, H_GATE, H_KV0K, H_KV0V, H_KV1K, H_KV1V, H_N };
    static const char *const names[H_N] = { "logits", "batch.x", "batch.q", "batch.k", "batch.attn", "batch.gate",
                                            "kv0.k", "kv0.v", "kv1.k", "kv1.v" };
    uint64_t first[H_N] = { 0 };
    int diffs[H_N] = { 0 };
    for (int t = 0; t < TRIALS; t++) {
        pn_state_reset(st);
        tm_tensor *lg = pn_llama_prefill(m, tok, NULL, n_tok, st);
        if (!lg) {
            printf("prefill failed\n");
            return 4;
        }
        size_t row = (size_t)n_tok * sizeof(float), kvb = (size_t)n_tok * g->head_dim * sizeof(float);
        uint64_t h[H_N] = {
            fnv(lg->data, (size_t)lg->shape[0] * sizeof(float)),
            buf_hash(g->batch.x, row * g->n_embd), buf_hash(g->batch.q, row * g->q_rows),
            buf_hash(g->batch.k, row * g->k_rows), buf_hash(g->batch.attn, row * g->q_rows),
            buf_hash(g->batch.gate, row * g->n_ff),
            buf_hash(g->layers[0].k_cache, kvb), buf_hash(g->layers[0].v_cache, kvb),
            buf_hash(g->layers[1].k_cache, kvb), buf_hash(g->layers[1].v_cache, kvb),
        };
        tm_free(lg);
        for (int i = 0; i < H_N; i++) {
            if (t == 0)
                first[i] = h[i];
            else if (h[i] != first[i])
                diffs[i]++;
        }
    }
    printf("n_tok %d, %d trials, kv_cap %d:", n_tok, TRIALS, g->kv_cap);
    for (int i = 0; i < H_N; i++)
        printf(" %s=%d", names[i], diffs[i]);
    printf("\n");
    pn_state_free(st);
    pn_model_free(m);
    free(tok);
    return 0;
}
