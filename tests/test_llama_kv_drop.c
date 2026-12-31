/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_llama_kv_drop.c
 * @brief  pn_llama_kv_drop on one CUDA die (the tiny Qwen3-ASR decoder, two KV sets): after the drop no KV and no
 *         decode graph stay on the die, every state's rows went back to its host ring (each state continued after
 *         the drop gives the logits of a run that never dropped, bit for bit), and the two sets stay (both states
 *         resident again, no hand-back between them). CPU / Metal builds: SKIP (the drop is a no-op there).
 * @status Done.
 * @issues None
 * @todo   None
 *
 * Red proof: -DPN_LLAMA_CUDA_RED=10 (the drop frees no device cache) fails the "nothing on the die" check;
 * -DPN_LLAMA_CUDA_RED=11 (the drop hands no rows back) fails the continued-logits check.
 * No child processes.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/models/llama.h"
#include "qwen3_asr_tiny.h"
#ifdef USE_CUDA
#include "../src/models/llama_cuda_internal.h"
#endif

#define DIR "build/test_llama_kv_drop"
#define N_A 40   /* state A's tokens */
#define N_B 24
#define CUT 17   /* A's tokens before the drop */

#ifdef USE_CUDA
static int g_failed;

static void check(int ok, const char *what)
{
    printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    g_failed += !ok;
}

static uint32_t tok(int seq, int i) { return (uint32_t)(10 + (seq * 131 + i * 37) % 480); }

/* Feed tokens [from, to) of sequence seq into st; the last forward's logits into out (n_vocab floats). 0, or -1. */
static int feed(pn_model *m, pn_state *st, int seq, int from, int to, float *out)
{
    for (int i = from; i < to; i++) {
        tm_tensor *l = m->forward(m, tok(seq, i), st);
        if (!l)
            return -1;
        if (i + 1 == to && out)
            memcpy(out, l->data, sizeof(float) * (size_t)m->config.n_vocab);
        tm_free(l);
    }
    return 0;
}
#endif

int main(void)
{
    char path[256];
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    snprintf(path, sizeof path, "%s/tiny-qwen3asr.gguf", DIR);
    printf("test_llama_kv_drop\n");
#ifndef USE_CUDA
    printf("SKIP: this build has no CUDA (make USE_CUDA=1)\n");
    return 0;
#else
    pn_model *m = qwen3_asr_tiny_write(path) == 0 ? pn_load(path) : NULL;
    if (!m || !pn_llama_cuda_attention_on_die(m)) {
        printf("SKIP: the decoder's attention is not on a die\n");
        pn_model_free(m);
        return 0;
    }
    const int nv = m->config.n_vocab;
    float *ref_a = malloc(sizeof(float) * (size_t)nv), *ref_b = malloc(sizeof(float) * (size_t)nv);
    float *got_a = malloc(sizeof(float) * (size_t)nv), *got_b = malloc(sizeof(float) * (size_t)nv);
    pn_state *a = pn_state_new(m), *b = pn_state_new(m);
    check(ref_a && ref_b && got_a && got_b && a && b && pn_llama_kv_sets(m, 2) == 0, "the tiny model, two KV sets");
    if (g_failed)
        return 1;

    /* The reference: A and B in turns, no drop. */
    int ok = feed(m, a, 0, 0, N_A, ref_a) == 0 && feed(m, b, 1, 0, N_B + 1, ref_b) == 0;
    check(ok, "reference: A then B, no drop");
    pn_state_free(a);
    pn_state_free(b);
    a = pn_state_new(m);
    b = pn_state_new(m);
    check(a && b && pn_llama_kv_drop(m) == 0, "fresh states, a drop with nothing resident");

    /* A's first CUT tokens and all of B's, then the drop. */
    ok = a && b && feed(m, a, 0, 0, CUT, NULL) == 0 && feed(m, b, 1, 0, N_B, NULL) == 0;
    int resident = 0;
    long hb0 = 0, hb1 = 0;
    uint64_t bytes = 0;
    pn_llama_cuda_kv_stats(m, &resident, NULL, &bytes);
    check(ok && resident == 2 && bytes > 0, "before the drop: both states' KV on the die");
    check(pn_llama_kv_drop(m) == 0, "pn_llama_kv_drop");
    const pn_llama_gpu *g = m->gpu;
    int caches = 0;
    for (int i = 0; i < g->n_layers; i++)
        caches += g->layers[i].k_cache != NULL || g->layers[i].v_cache != NULL;
    for (int s = 0; g->parked && s + 1 < g->kv_sets; s++)
        for (int i = 0; i < g->n_layers; i++)
            caches += g->parked[s].k[i] != NULL || g->parked[s].v[i] != NULL;
    pn_llama_cuda_kv_stats(m, &resident, NULL, &bytes);
    printf("  after the drop: %d device caches, %d resident, %llu bytes, cap %d, graph %s, %d sets\n", caches,
           resident, (unsigned long long)bytes, g->kv_cap, g->graph ? "kept" : "freed", g->kv_sets);
    check(caches == 0 && resident == 0 && bytes == 0 && g->kv_cap == 0 && !g->graph,
          "nothing on the die: no device cache, no decode graph");
    check(g->kv_sets == 2, "the two sets stay");

    /* Both continue: the same logits as the run that never dropped. */
    ok = feed(m, a, 0, CUT, N_A, got_a) == 0 && feed(m, b, 1, N_B, N_B + 1, got_b) == 0;
    check(ok && memcmp(got_a, ref_a, sizeof(float) * (size_t)nv) == 0,
          "A continued after the drop = A never dropped, bit for bit");
    check(ok && memcmp(got_b, ref_b, sizeof(float) * (size_t)nv) == 0,
          "B continued after the drop = B never dropped, bit for bit");
    pn_llama_cuda_kv_stats(m, NULL, &hb0, NULL);
    ok = feed(m, a, 0, N_A, N_A + 3, NULL) == 0 && feed(m, b, 1, N_B + 1, N_B + 4, NULL) == 0 &&
         feed(m, a, 0, N_A + 3, N_A + 6, NULL) == 0;
    pn_llama_cuda_kv_stats(m, &resident, &hb1, NULL);
    check(ok && resident == 2 && hb1 == hb0, "after the drop: both resident again, no hand-back between them");

    pn_state_free(a);
    pn_state_free(b);
    free(ref_a), free(ref_b), free(got_a), free(got_b);
    pn_model_free(m);
    printf(g_failed ? "test_llama_kv_drop: FAILED\n" : "test_llama_kv_drop: all passed\n");
    return g_failed;
#endif
}
