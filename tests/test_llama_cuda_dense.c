/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_llama_cuda_dense.c — the single-die CUDA dense forward against the CPU forward,
 * on ONE die, with a real dense model (a Qwen3 GGUF for the on-die arm)
 *
 *   A. CPU: the prompt token by token through pn_llama_forward, then greedy decode;
 *   B. GPU, batched prefill (pn_llama_prefill -> the on-die prefill), then greedy decode
 *      through model->forward (the decode graph after the first step);
 *   C. GPU, the prompt token by token through model->forward;
 *   D. GPU, batched prefill with embedding-override rows equal to the token embeddings:
 *      the same logits as B, bit for bit;
 *   E. snapshot of B's state (read from the die through kv_move), restored into a fresh
 *      state on the host, continued on the GPU: the same tokens as B continued.
 * With --strict (f32 weights) every GPU run's tokens must equal A's; otherwise the
 * agreement is reported. Step-0 max |logit - CPU| is printed for each GPU run.
 *
 * Usage: test_llama_cuda_dense <model.gguf> [--strict] [--gen N]
 *   env: PN_LLAMA_GPU_WEIGHTS (native | f16 | f32 | q8_0), PN_LLAMA_CUDA_HOST_ATTN=1 (the
 *   host arm), PN_LLAMA_CUDA_GRAPH=0 (no decode graph). The model's GPU forward must be
 *   selected (a CUDA build with a die); the test says which attention arm ran.
 * Red proof: build with -DPN_LLAMA_CUDA_RED=1 (decode attention scale wrong) or 2 (prefill
 * RoPE one position off); --strict must fail.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../include/moltra.h"
#include "../src/core/bpe_pretokenize.h"
#include "../src/core/engine.h"
#include "../src/models/llama.h"

#define MAX_GEN 256

#ifdef USE_CUDA

static int g_failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_failed++; \
    } else { \
        printf("  ok: %s\n", (msg)); \
    } \
} while (0)

static const char k_prompt[] =
    "The audio encoder turns one second of speech into thirteen tokens, and the decoder "
    "reads them as if they were words. Write a short note about why that works:";

typedef tm_tensor *(*forward_fn)(pn_model *, uint32_t, pn_state *);

static uint32_t argmax(const tm_tensor *t, int n)
{
    const float *v = (const float *)t->data;
    int best = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[best])
            best = i;
    return (uint32_t)best;
}

/* Greedy-decode `n_gen` tokens after `logits` (consumed). */
static void greedy(pn_model *m, forward_fn f, pn_state *st, tm_tensor *logits, uint32_t *out,
                   int n_gen)
{
    int nv = m->config.n_vocab;
    for (int i = 0; i < n_gen && logits; i++) {
        out[i] = argmax(logits, nv);
        tm_free(logits);
        logits = i + 1 < n_gen ? f(m, out[i], st) : NULL;
    }
    if (logits)
        tm_free(logits);
}

static double max_abs_diff(const tm_tensor *a, const tm_tensor *b, int n)
{
    double worst = 0.0;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)((const float *)a->data)[i] - ((const float *)b->data)[i]);
        if (d > worst)
            worst = d;
    }
    return worst;
}

static int same_tokens(const char *what, const uint32_t *a, const uint32_t *b, int n, int strict)
{
    int first = -1;
    for (int i = 0; i < n && first < 0; i++)
        if (a[i] != b[i])
            first = i;
    printf("  %s: %s (first difference at %d of %d)\n", what, first < 0 ? "identical" : "differ",
           first, n);
    if (strict)
        CHECK(first < 0, what);
    return first < 0;
}

/* Prompt token by token; returns the last logits. */
static tm_tensor *per_token(pn_model *m, forward_fn f, pn_state *st, const uint32_t *p, int n)
{
    tm_tensor *logits = NULL;
    for (int i = 0; i < n; i++) {
        if (logits)
            tm_free(logits);
        logits = f(m, p[i], st);
        if (!logits)
            return NULL;
    }
    return logits;
}

/* E: snapshot st (on the die), restore into a fresh state, continue both for n tokens. */
static void check_snapshot_roundtrip(pn_model *m, pn_state *st, uint32_t next, int n)
{
    tm_tensor *l = m->forward(m, next, st);   /* binds st on the die: the snapshot reads it there */
    uint32_t nxt = l ? argmax(l, m->config.n_vocab) : 0;
    if (l)
        tm_free(l);
    void *snap = pn_llama_kv_snapshot(st->kv_cache, st->pos);
    pn_state *fresh = pn_state_new(m);
    CHECK(snap && fresh && pn_llama_kv_restore(fresh->kv_cache, snap) == 0, "E: snapshot + restore");
    if (!snap || !fresh) {
        pn_llama_kv_snapshot_free(snap);
        pn_state_free(fresh);
        return;
    }
    fresh->pos = st->pos;
    uint32_t a[MAX_GEN], b[MAX_GEN];
    greedy(m, m->forward, st, m->forward(m, nxt, st), a, n);
    greedy(m, m->forward, fresh, m->forward(m, nxt, fresh), b, n);
    same_tokens("E: restored state continues like the original", a, b, n, 1);
    pn_llama_kv_snapshot_free(snap);
    pn_state_free(fresh);
}

static void run(pn_model *m, const uint32_t *prompt, int n, int n_gen, int strict)
{
    int nv = m->config.n_vocab;
    uint32_t cpu[MAX_GEN], gb[MAX_GEN], gt[MAX_GEN], go[MAX_GEN];
    pn_state *sa = pn_state_new(m), *sb = pn_state_new(m), *sc = pn_state_new(m), *sd = pn_state_new(m);

    tm_tensor *la = per_token(m, pn_llama_forward, sa, prompt, n);
    tm_tensor *lb = pn_llama_prefill(m, prompt, NULL, n, sb);
    tm_tensor *lc = per_token(m, m->forward, sc, prompt, n);
    const pn_llama_qweights *qw = (const pn_llama_qweights *)m->weights;
    const float **rows = calloc((size_t)n, sizeof *rows);
    for (int i = 0; i < n; i += 2)   /* every other row through the override path */
        rows[i] = qw->tok_embd + (size_t)prompt[i] * m->config.n_embd;
    tm_tensor *ld = pn_llama_prefill(m, prompt, rows, n, sd);
    CHECK(la && lb && lc && ld, "A-D: every run produced logits");
    if (!la || !lb || !lc || !ld)
        return;
    printf("  step-0 max |logit - CPU|: prefill %.3g, per-token %.3g\n", max_abs_diff(lb, la, nv),
           max_abs_diff(lc, la, nv));
    CHECK(memcmp(lb->data, ld->data, (size_t)nv * sizeof(float)) == 0,
          "D: override rows give the prefill's logits bit for bit");
    CHECK(argmax(lb, nv) == argmax(la, nv) && argmax(lc, nv) == argmax(la, nv),
          "step 0: same greedy token as the CPU");
    greedy(m, pn_llama_forward, sa, la, cpu, n_gen);
    greedy(m, m->forward, sb, lb, gb, n_gen);
    greedy(m, m->forward, sc, lc, gt, n_gen);
    greedy(m, m->forward, sd, ld, go, n_gen);
    same_tokens("B: batched prefill + decode vs CPU", cpu, gb, n_gen, strict);
    same_tokens("C: per-token prompt + decode vs CPU", cpu, gt, n_gen, strict);
    same_tokens("D: override-row prefill vs B", gb, go, n_gen, 1);
    check_snapshot_roundtrip(m, sb, gb[n_gen - 1], 8);
    free(rows);
    pn_state_free(sa); pn_state_free(sb); pn_state_free(sc); pn_state_free(sd);
}

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : NULL;
    int strict = 0, n_gen = 32;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--strict") == 0)
            strict = 1;
        else if (strcmp(argv[i], "--gen") == 0 && i + 1 < argc)
            n_gen = atoi(argv[++i]);
    }
    if (n_gen < 1 || n_gen > MAX_GEN || !path) {
        fprintf(stderr, "usage: test_llama_cuda_dense <model.gguf> [--strict] [--gen N<=%d]\n", MAX_GEN);
        return 2;
    }
    printf("test_llama_cuda_dense %s%s, weights %s\n", path, strict ? " (strict)" : "",
           getenv("PN_LLAMA_GPU_WEIGHTS") ? getenv("PN_LLAMA_GPU_WEIGHTS") : "native");
    pn_model *m = pn_load(path);
    if (!m || m->forward != pn_llama_forward_cuda) {
        printf("test_llama_cuda_dense: the CUDA dense forward was not selected -- FAIL\n");
        return 1;
    }
    printf("  attention arm: %s\n", pn_llama_cuda_attention_on_die(m) ? "on die" : "host");
    int n = 0;
    int *ids = pn_bpe_encode(m->tokenizer, k_prompt, &n);
    uint32_t *prompt = malloc((size_t)n * sizeof *prompt);
    for (int i = 0; i < n; i++)
        prompt[i] = (uint32_t)ids[i];
    printf("  prompt %d tokens, decode %d\n", n, n_gen);
    run(m, prompt, n, n_gen, strict);
    free(ids);
    free(prompt);
    pn_model_free(m);
    if (g_failed) {
        printf("test_llama_cuda_dense: %d FAILED\n", g_failed);
        return 1;
    }
    printf("test_llama_cuda_dense: all passed\n");
    return 0;
}

#else
int main(void)
{
    printf("test_llama_cuda_dense: needs a USE_CUDA=1 build -- SKIP\n");
    return 0;
}
#endif /* USE_CUDA */
