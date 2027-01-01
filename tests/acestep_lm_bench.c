/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_lm_bench.c
 * @brief  Where the ACE-Step LM's decode step goes on one CUDA die (the die backend's attach, as a song loads it):
 *         the whole step through the forward (its captured graph, the logits back), then on their own, synced, the
 *         tied head's matvec (warp-per-row and block-per-row), one layer's seven matvecs (one row warp-per-row
 *         against two rows through the batched kernel: what a two-row CFG step would read), and the logits download.
 *
 * Usage: acestep_lm_bench <acestep-5Hz-lm-1.7B.gguf> [steps]   (CUDA builds; die 0)
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "../src/core/engine.h"
#include "../src/models/acestep.h"
#include "../src/models/acestep_lm.h"
#include "../src/models/acestep_wload.h"

#ifndef USE_CUDA

int main(void)
{
    fprintf(stderr, "acestep_lm_bench: this build has no CUDA (make USE_CUDA=1)\n");
    return 1;
}

#else

#include "../src/models/llama_cuda_internal.h"

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

/* ms per call of w's matvec over n rows of x (n 1: llama_gpu_matvec; else the batched kernel), synced. */
static double time_matvec(pn_llama_gpu *g, const llama_gpu_weight *w, fc_buffer *x, fc_buffer *y, int n, int reps)
{
    fc_sync_ctx(g->ctx);
    const double t0 = now_s();
    for (int i = 0; i < reps; i++)
        if (n == 1)
            llama_gpu_matvec(g->ctx, w, x, y, g->h_q, g->h_q);
        else if (llama_gpu_matvec_nx(g->ctx, w, x, y, n) != 0)
            return -1.0;
    fc_sync_ctx(g->ctx);
    return 1e3 * (now_s() - t0) / reps;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <acestep-5Hz-lm-1.7B.gguf> [steps]\n", argv[0]);
        return 2;
    }
    const int steps = argc > 2 ? atoi(argv[2]) : 64;
    char why[256] = "";
    pn_ace_backend be;
    pn_ace_lm lm;
    pn_gguf_file *f = pn_ace_open_gguf(argv[1], 0);
    if (!f || pn_ace_backend_cuda(0, &be, why, sizeof(why)) != 0 ||
        pn_ace_lm_load_ex(&lm, f, 1024, PN_LLAMA_VIEW_BF16, be.lm_attach) != 0) {
        fprintf(stderr, "acestep_lm_bench: no LM on die 0 (%s)\n", *why ? why : argv[1]);
        return 1;
    }
    pn_model *m = lm.model;
    pn_llama_gpu *g = m->gpu;
    pn_state *st = pn_state_new(m);
    uint32_t prompt[64];
    for (int i = 0; i < 64; i++)
        prompt[i] = 1000u + (uint32_t)i;
    tm_tensor *t = st ? pn_llama_prefill(m, prompt, NULL, 64, st) : NULL;
    if (!t) {
        fprintf(stderr, "acestep_lm_bench: the prompt did not prefill\n");
        return 1;
    }
    tm_free(t);
    for (int i = 0; i < 4; i++)   /* the graph captured */
        tm_free(m->forward(m, 2000u + (uint32_t)i, st));
    double t0 = now_s();
    for (int i = 0; i < steps; i++)
        tm_free(m->forward(m, 3000u + (uint32_t)i, st));
    const double step = 1e3 * (now_s() - t0) / steps;
    printf("acestep_lm_bench: decode step %.2f ms (graph, logits back; %d layers, vocab %d)\n", step, g->n_layers,
           g->output.rows);

    const int reps = steps;
    const double head_w = time_matvec(g, &g->output, g->d_normed, g->d_logits, 1, reps);
    g->output.warp_rows = 0;
    const double head_b = time_matvec(g, &g->output, g->d_normed, g->d_logits, 1, reps);
    g->output.warp_rows = 1;
    printf("acestep_lm_bench: head %d x %d: %.2f ms warp-per-row, %.2f ms block-per-row\n", g->output.rows,
           g->output.cols, head_w, head_b);

    int max_rows = 0, max_cols = 0;
    llama_gpu_layer *d = &g->layers[0];
    const llama_gpu_weight *w[] = { &d->wq, &d->wk, &d->wv, &d->wo, &d->w_gate, &d->w_up, &d->w_down };
    for (size_t j = 0; j < sizeof(w) / sizeof(w[0]); j++) {
        max_rows = w[j]->rows > max_rows ? w[j]->rows : max_rows;
        max_cols = w[j]->cols > max_cols ? w[j]->cols : max_cols;
    }
    fc_buffer *x2 = fc_buffer_alloc_ctx(g->ctx, sizeof(float) * 2 * (size_t)max_cols);
    fc_buffer *y2 = fc_buffer_alloc_ctx(g->ctx, sizeof(float) * 2 * (size_t)max_rows);
    double one = 0, two = 0;
    for (size_t j = 0; x2 && y2 && j < sizeof(w) / sizeof(w[0]); j++) {
        const double a = time_matvec(g, w[j], x2, y2, 1, reps), b = time_matvec(g, w[j], x2, y2, 2, reps);
        printf("acestep_lm_bench: layer 0 matvec %zu (%d x %d): 1 row %.3f ms, 2 rows batched %.3f ms\n", j,
               w[j]->rows, w[j]->cols, a, b);
        one += a, two += b;
    }
    printf("acestep_lm_bench: a layer's matvecs: 1 row %.2f ms (x%d layers: %.1f ms), 2 rows batched %.2f ms "
           "(x%d: %.1f ms; two 1-row steps: %.1f ms)\n", one, g->n_layers, one * g->n_layers, two, g->n_layers,
           two * g->n_layers, 2 * one * g->n_layers);

    fc_sync_ctx(g->ctx);
    t0 = now_s();
    for (int i = 0; i < reps; i++)
        tm_free(llama_cuda_logits_out(g));
    printf("acestep_lm_bench: logits back (%d floats): %.2f ms\n", g->output.rows, 1e3 * (now_s() - t0) / reps);
    fc_buffer_free(x2);
    fc_buffer_free(y2);
    pn_state_free(st);
    pn_ace_lm_free(&lm);
    pn_gguf_close(f);
    return 0;
}

#endif /* USE_CUDA */
