/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_llama_cuda_embd_rows.c — a tied head on the die gives the embedding rows, so the host keeps no f32
 * table (llama_forward_cuda.c), on the tiny Qwen3-ASR decoder with its head tied (as the 1.7B):
 *   A. the GPU load frees the host table (tok_embd NULL) and reads rows on the die;
 *   B. every one of its rows equals the CPU load's table, bit for bit;
 *   C. prefill (batched, override rows on every other position) and 12 decode steps give the logits of a GPU
 *      load that keeps the table (PN_LLAMA_EMBD_HOST=1), bit for bit;
 *   D. the untied model, and Q8_0 device weights (not the stored values), keep the table.
 * A CUDA build on one die (CUDA_VISIBLE_DEVICES); other builds, or no die, skip. No child processes.
 * Red proof: build with -DPN_LLAMA_EMBD_RED=1 (the die reads the next token's row): B and C fail.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/models/llama.h"
#include "qwen3_asr_tiny.h"

#define DIR "build/test_llama_cuda_embd_rows"
#define STEPS 12

static int g_failed;

static void check(int ok, const char *what)
{
    printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    g_failed |= !ok;
}

#if defined(USE_CUDA)
static pn_model *load(const char *path, int cpu, const char *weights, int host_table)
{
    pn_load_opts o = { 0 };
    o.cpu_only = cpu != 0;
    if (weights)
        setenv("PN_LLAMA_GPU_WEIGHTS", weights, 1);
    else
        unsetenv("PN_LLAMA_GPU_WEIGHTS");
    if (host_table)
        setenv("PN_LLAMA_EMBD_HOST", "1", 1);
    else
        unsetenv("PN_LLAMA_EMBD_HOST");
    pn_model *m = pn_load_ex(path, &o);
    unsetenv("PN_LLAMA_GPU_WEIGHTS");
    unsetenv("PN_LLAMA_EMBD_HOST");
    return m;
}

static const pn_llama_qweights *qw_of(const pn_model *m)
{
    return (const pn_llama_qweights *)m->weights;
}

/* The prompt (rows on every other position from `ref`'s table), then STEPS greedy steps; the logits of
 * every step into out[STEPS + 1][n_vocab]. 0, or -1. */
static int run(pn_model *m, const pn_llama_qweights *ref, float *out)
{
    static const uint32_t prompt[] = { 3, 17, 250, 9, 511, 42, 128, 7 };
    const int n = (int)(sizeof prompt / sizeof prompt[0]), nv = m->config.n_vocab;
    const float *rows[sizeof prompt / sizeof prompt[0]] = { 0 };
    for (int i = 0; i < n; i += 2)
        rows[i] = ref->tok_embd + (size_t)prompt[i] * (size_t)ref->n_embd;
    pn_state *st = pn_state_new(m);
    tm_tensor *l = st ? pn_llama_prefill(m, prompt, rows, n, st) : NULL;
    for (int i = 0; st && !l && i < n; i++) {   /* the host arm declines the batched prefill */
        st->embd_override = rows[i];
        l = m->forward(m, prompt[i], st);
        st->embd_override = NULL;
        if (l && i + 1 < n) {
            tm_free(l);
            l = NULL;
        }
    }
    int rc = l ? 0 : -1;
    for (int s = 0; l && s <= STEPS; s++) {
        memcpy(out + (size_t)s * nv, l->data, (size_t)nv * sizeof(float));
        uint32_t next = 0;
        for (int v = 1; v < nv; v++)
            next = ((const float *)l->data)[v] > ((const float *)l->data)[next] ? (uint32_t)v : next;
        tm_free(l);
        l = s < STEPS ? m->forward(m, next, st) : NULL;
        rc = s < STEPS && !l ? -1 : rc;
    }
    if (l)
        tm_free(l);
    pn_state_free(st);
    return rc;
}

int main(void)
{
    printf("test_llama_cuda_embd_rows\n");
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    const char *tied = DIR "/tiny-tied.gguf", *untied = DIR "/tiny-untied.gguf";
    if (qwen3_asr_tiny_write_tied(tied) != 0 || qwen3_asr_tiny_write(untied) != 0) {
        printf("  FAIL: cannot write the tiny models\n");
        return 1;
    }
    pn_model *cpu = load(tied, 1, NULL, 0), *gpu = load(tied, 0, NULL, 0);
    if (!cpu || !gpu || !pn_llama_model_gpu_loaded(gpu)) {
        printf("  [SKIP] no CUDA die for the tiny model\n");
        pn_model_free(cpu);
        pn_model_free(gpu);
        return 0;
    }
    const pn_llama_qweights *c = qw_of(cpu), *g = qw_of(gpu);
    check(c->tok_embd != NULL && g->tok_embd == NULL && g->embd_row != NULL,
          "A: the GPU load reads its embedding rows on the die (no host table)");

    const size_t ne = (size_t)c->n_embd;
    float *row = malloc(ne * sizeof(float));
    int same = row != NULL && g->n_vocab == c->n_vocab;
    for (int t = 0; same && t < c->n_vocab; t++)
        same = pn_llama_embd_row(g, (uint32_t)t, row) == 0 && memcmp(row, c->tok_embd + (size_t)t * ne, ne * sizeof(float)) == 0;
    check(same, "B: every row read on the die equals the CPU load's table, bit for bit");

    pn_model *kept = load(tied, 0, NULL, 1);
    const size_t nl = (size_t)(STEPS + 1) * (size_t)gpu->config.n_vocab;
    float *a = malloc(nl * sizeof(float)), *b = malloc(nl * sizeof(float));
    int ok = kept && qw_of(kept)->tok_embd != NULL && a && b && run(gpu, c, a) == 0 && run(kept, c, b) == 0;
    check(ok && memcmp(a, b, nl * sizeof(float)) == 0,
          "C: prefill + 12 decode steps: the logits of a GPU load that keeps the table, bit for bit");
    pn_model_free(kept);

    pn_model *un = load(untied, 0, NULL, 0), *q8 = load(tied, 0, "q8_0", 0);
    check(un && qw_of(un)->tok_embd != NULL && q8 && qw_of(q8)->tok_embd != NULL,
          "D: the untied model and Q8_0 device weights keep the host table");
    pn_model_free(un);
    pn_model_free(q8);
    free(row);
    free(a);
    free(b);
    pn_model_free(cpu);
    pn_model_free(gpu);
    printf("test_llama_cuda_embd_rows: %s\n", g_failed ? "FAILED" : "all passed");
    return g_failed ? 1 : 0;
}
#else
int main(void)
{
    (void)check;
    printf("test_llama_cuda_embd_rows\n  [SKIP] not a CUDA build\n");
    return 0;
}
#endif
