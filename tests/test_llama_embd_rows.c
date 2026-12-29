/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_llama_embd_rows.c — a llama-family load keeps no n_vocab x n_embd f32 embedding table (llama.c; for
 * Qwen3-ASR 1.7B it was 1.2 GB), on the tiny Qwen3-ASR decoder with its head tied (as the 1.7B):
 *   A. the CPU load decodes each row on lookup (tok_embd NULL), every row equal to the whole-tensor dequant;
 *   B. prefill (batched, override rows on every other position) and 12 decode steps give the logits of a load
 *      that builds the table (PN_LLAMA_EMBD_HOST=1), bit for bit;
 * and on a CUDA die (CUDA builds; else skipped):
 *   C. the GPU load reads its rows from the tied head on the die, every one equal to the CPU's, bit for bit;
 *   D. its prefill + decode logits equal a GPU load that keeps the table;
 *   E. the untied model, and Q8_0 device weights (not the stored values), read their rows from the GGUF.
 * No child processes. Red proof: -DPN_LLAMA_EMBD_RED=1 (the die reads the next token's row) fails C and D;
 * -DPN_LLAMA_EMBD_RED=2 (the CPU rows one token off) fails A and B.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/formats/gguf_dequant.h"
#include "../src/models/llama.h"
#include "qwen3_asr_tiny.h"

#define DIR "build/test_llama_embd_rows"
#define STEPS 12

static int g_failed;

static void check(int ok, const char *what)
{
    printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    g_failed |= !ok;
}

static pn_model *load(const char *path, int cpu, const char *weights, int host_table)
{
    pn_load_opts o = { 0 };
    o.cpu_only = cpu != 0;
    if (weights)
        setenv("PN_LLAMA_GPU_WEIGHTS", weights, 1);
    if (host_table)
        setenv("PN_LLAMA_EMBD_HOST", "1", 1);
    pn_model *m = pn_load_ex(path, &o);
    unsetenv("PN_LLAMA_GPU_WEIGHTS");
    unsetenv("PN_LLAMA_EMBD_HOST");
    return m;
}

static const pn_llama_qweights *qw_of(const pn_model *m)
{
    return (const pn_llama_qweights *)m->weights;
}

/* The prompt (rows on every other position: the table's values, from `table`), then STEPS greedy steps; the
 * logits of every step into out[STEPS + 1][n_vocab]. 0, or -1. */
static int run(pn_model *m, const float *table, float *out)
{
    static const uint32_t prompt[] = { 3, 17, 250, 9, 511, 42, 128, 7 };
    const int n = (int)(sizeof prompt / sizeof prompt[0]), nv = m->config.n_vocab, ne = m->config.n_embd;
    const float *rows[sizeof prompt / sizeof prompt[0]] = { 0 };
    for (int i = 0; i < n; i += 2)
        rows[i] = table + (size_t)prompt[i] * (size_t)ne;
    pn_state *st = pn_state_new(m);
    tm_tensor *l = st ? pn_llama_prefill(m, prompt, rows, n, st) : NULL;
    for (int i = 0; st && !l && i < n; i++) {   /* a path that declines the batched prefill */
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

/* Every row of qw equal to table's, bit for bit. */
static int rows_equal(const pn_llama_qweights *qw, const float *table, int n_vocab)
{
    float *row = malloc((size_t)qw->n_embd * sizeof(float));
    int same = row != NULL && qw->n_vocab == n_vocab;
    for (int t = 0; same && t < n_vocab; t++)
        same = pn_llama_embd_row(qw, (uint32_t)t, row) == 0 &&
               memcmp(row, table + (size_t)t * (size_t)qw->n_embd, (size_t)qw->n_embd * sizeof(float)) == 0;
    free(row);
    return same;
}

/* The logits of run() on a and b, equal bit for bit. */
static int logits_equal(pn_model *a, pn_model *b, const float *table)
{
    const size_t n = (size_t)(STEPS + 1) * (size_t)a->config.n_vocab;
    float *la = malloc(n * sizeof(float)), *lb = malloc(n * sizeof(float));
    int same = la && lb && run(a, table, la) == 0 && run(b, table, lb) == 0 && memcmp(la, lb, n * sizeof(float)) == 0;
    free(la);
    free(lb);
    return same;
}

int main(void)
{
    printf("test_llama_embd_rows\n");
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    const char *tied = DIR "/tiny-tied.gguf", *untied = DIR "/tiny-untied.gguf";
    if (qwen3_asr_tiny_write_tied(tied) != 0 || qwen3_asr_tiny_write(untied) != 0) {
        printf("  FAIL: cannot write the tiny models\n");
        return 1;
    }
    pn_model *cpu = load(tied, 1, NULL, 0), *cpu_table = load(tied, 1, NULL, 1);
    if (!cpu || !cpu_table) {
        printf("  FAIL: the tiny model did not load\n");
        return 1;
    }
    const pn_llama_qweights *c = qw_of(cpu);
    size_t numel = 0;
    float *table = pn_gguf_dequantize_tensor(c->gguf, "token_embd.weight", &numel);
    check(table && numel == (size_t)c->n_vocab * (size_t)c->n_embd && c->tok_embd == NULL && c->embd_row &&
              rows_equal(c, table, c->n_vocab),
          "A: the CPU load keeps no f32 table; every row equals the whole-tensor dequant");
    check(qw_of(cpu_table)->tok_embd != NULL && logits_equal(cpu, cpu_table, table),
          "B: prefill + 12 decode steps: the logits of a load that builds the table, bit for bit");
    pn_model_free(cpu_table);

#if defined(USE_CUDA)
    pn_model *gpu = load(tied, 0, NULL, 0);
    if (gpu && pn_llama_model_gpu_loaded(gpu)) {
        const pn_llama_qweights *g = qw_of(gpu);
        check(g->tok_embd == NULL && g->embd_row && g->embd_row_ctx != g && rows_equal(g, table, c->n_vocab),
              "C: the GPU load reads its rows on the die, every one equal to the CPU's, bit for bit");
        pn_model *kept = load(tied, 0, NULL, 1);
        check(kept && qw_of(kept)->tok_embd != NULL && logits_equal(gpu, kept, table),
              "D: prefill + 12 decode steps on the die: the logits of a GPU load that keeps the table");
        pn_model_free(kept);
        pn_model *un = load(untied, 0, NULL, 0), *q8 = load(tied, 0, "q8_0", 0);
        check(un && qw_of(un)->embd_row_ctx == qw_of(un) && q8 && qw_of(q8)->embd_row_ctx == qw_of(q8),
              "E: the untied model and Q8_0 device weights read their rows from the GGUF");
        pn_model_free(un);
        pn_model_free(q8);
    } else {
        printf("  [SKIP] C-E: no CUDA die for the tiny model\n");
    }
    pn_model_free(gpu);
#else
    printf("  [SKIP] C-E: not a CUDA build\n");
#endif
    free(table);
    pn_model_free(cpu);
    printf("test_llama_embd_rows: %s\n", g_failed ? "FAILED" : "all passed");
    return g_failed ? 1 : 0;
}
