/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 port 6.4 on the K80: the ENGINE path (pn_load_on -> pn_state_new -> model->forward), not the
 * direct K80 forward. Loads trunk + engram on six dies (stage s rank p = dies[2s+p], two engram dies),
 * then runs the same prompt twice through ONE state with pn_state_reset between the runs, greedy.
 * Both runs must give the same token ids (reset leaves no state behind). Prints each run's ids hash,
 * decode ms/token and tok/s, and each die's used memory after the second run.
 * Usage: qwen4exp_engine_k80 <model.gguf> <engram.gguf> <prompt_ids file> <n_gen> <cap> <die,die,...>
 *   prompt_ids: whitespace-separated token ids (a G1 p<k>.prompt_ids file)
 * Exit 0 only when both runs agree and every step succeeded.
 */
#include <float.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/core/engine.h"
#ifdef USE_CUDA
#include "cuda/fc_cuda.h"
#endif
#include "qwen4exp_finite.h"

#define MAX_IDS 65536
#define MAX_GEN 4096

static int read_ints(const char *path, int *out, int cap) {
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    int n = 0, c, v = 0, in = 0;
    while ((c = fgetc(f)) != EOF) {
        if (c >= '0' && c <= '9') {
            v = v * 10 + (c - '0');
            in = 1;
        } else {
            if (in && n < cap)
                out[n++] = v;
            v = in = 0;
        }
    }
    if (in && n < cap)
        out[n++] = v;
    fclose(f);
    return n;
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static uint64_t fnv(uint64_t h, uint32_t v) {
    for (int i = 0; i < 4; i++) {
        h ^= (v >> (8 * i)) & 0xffu;
        h *= 1099511628211ull;
    }
    return h;
}

/* Prompt as steps, then n_gen greedy tokens. ids[] gets the generated ids; returns 0 or -1. */
static int run_once(pn_model *model, pn_state *state, const int *prompt, int n, int n_gen,
                    uint32_t *ids, uint64_t *hash, double *prompt_s, double *decode_s) {
    const int V = model->config.n_vocab;
    uint64_t h = 1469598103934665603ull;
    tm_tensor *lg = NULL;
    const double t0 = now();
    for (int i = 0; i < n; i++) {
        if (lg)
            tm_free(lg);
        lg = model->forward(model, (uint32_t)prompt[i], state);
        if (!lg)
            return -1;
    }
    const double t1 = now();
    for (int g = 0; g < n_gen; g++) {
        const float *x = tm_data_f32(lg);
        if (qwen4exp_first_nonfinite(x, (size_t)V) >= 0) {
            fprintf(stderr, "gen %d: non-finite logits\n", g);
            tm_free(lg);
            return -1;
        }
        int b = 0;
        for (int i = 1; i < V; i++)
            b = x[i] > x[b] ? i : b;
        ids[g] = (uint32_t)b;
        h = fnv(h, (uint32_t)b);
        tm_free(lg);
        lg = NULL;
        if (g + 1 < n_gen) {
            lg = model->forward(model, (uint32_t)b, state);
            if (!lg)
                return -1;
        }
    }
    const double t2 = now();
    *hash = h;
    *prompt_s = t1 - t0;
    *decode_s = t2 - t1;
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 7) {
        fprintf(stderr, "usage: %s model engram prompt_ids n_gen cap dies(a,b,c,d,e,f)\n", argv[0]);
        return 2;
    }
    static int prompt[MAX_IDS];
    static uint32_t a[MAX_GEN], b[MAX_GEN];
    const int n = read_ints(argv[3], prompt, MAX_IDS);
    const int n_gen = atoi(argv[4]), cap = atoi(argv[5]);
    int dies[6], nd = 0;
    for (char *s = argv[6]; *s && nd < 6;) {
        dies[nd++] = (int)strtol(s, &s, 10);
        if (*s == ',')
            s++;
    }
    if (n <= 0 || n_gen <= 0 || n_gen > MAX_GEN || n + n_gen > cap || nd != 6) {
        fprintf(stderr, "bad arguments (prompt %d ids, n_gen %d, cap %d, %d dies)\n", n, n_gen, cap, nd);
        return 2;
    }
    pn_load_opts lo = { .ctx_cap = cap, .engram_path = argv[2] };
    const double tl = now();
    pn_model *model = pn_load_on(argv[1], &lo, dies, 6);
    if (!model) {
        fprintf(stderr, "load failed\n");
        return 1;
    }
    printf("loaded in %.1f s, on accelerator: %s\n", now() - tl, pn_model_on_accelerator(model) ? "yes" : "NO");
    pn_state *state = pn_state_new(model);
    int rc = state ? 0 : 1;
    uint64_t h1 = 0, h2 = 0;
    double p1 = 0, d1 = 0, p2 = 0, d2 = 0;
    if (!rc)
        rc = run_once(model, state, prompt, n, n_gen, a, &h1, &p1, &d1) ? 1 : 0;
    if (!rc) {
        pn_state_reset(state);
        rc = run_once(model, state, prompt, n, n_gen, b, &h2, &p2, &d2) ? 1 : 0;
    }
    if (!rc) {
        printf("run1  prompt %d in %.1f s, %d tokens hash %016llx, decode %.1f ms/token = %.2f tok/s\n", n, p1,
               n_gen, (unsigned long long)h1, 1e3 * d1 / n_gen, n_gen / d1);
        printf("run2  prompt %d in %.1f s, %d tokens hash %016llx, decode %.1f ms/token = %.2f tok/s\n", n, p2,
               n_gen, (unsigned long long)h2, 1e3 * d2 / n_gen, n_gen / d2);
        const int same = h1 == h2 && memcmp(a, b, (size_t)n_gen * sizeof(a[0])) == 0;
        printf("after reset the greedy output is %s\n", same ? "IDENTICAL" : "DIFFERENT");
#ifdef USE_CUDA
        for (int d = 0; d < 6; d++) {
            size_t free_b = 0, total_b = 0;
            if (fc_cuda_probe_device(dies[d], &free_b, &total_b) == 0)
                printf("  die %d: %zu MiB used of %zu\n", dies[d], (total_b - free_b) >> 20, total_b >> 20);
        }
#endif
        rc = same ? 0 : 1;
    }
    printf("RESULT %s\n", rc == 0 ? "PASS" : "FAIL");
    pn_state_free(state);
    pn_model_free(model);
    return rc;
}
