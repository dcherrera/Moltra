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
 *   (the host arm, PN_LLAMA_CUDA_HOST_ATTN=1, declines the batched prefill: B and D go token by
 *   token there, with D's rows as embedding overrides;)
 *   E. snapshot of B's state (read from the die through kv_move), restored into a fresh
 *      state on the host, continued on the GPU: the same tokens as B continued.
 * With --strict (f32 weights) every GPU run's tokens must equal A's; otherwise the
 * agreement is reported. Step-0 max |logit - CPU| is printed for each GPU run.
 *
 * Usage: test_llama_cuda_dense <model.gguf> [--strict] [--gen N] [--ref FILE | --cpu-ref FILE]
 *   --cpu-ref FILE runs only A and writes it (any build: a CPU box with the RAM); --ref FILE
 *   compares B-E with that file instead of running A on the GPU box (whose host RAM may not
 *   hold a CPU forward next to the upload).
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

static uint32_t argmax_f(const void *v, int n)
{
    const float *x = v;
    int best = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[best])
            best = i;
    return (uint32_t)best;
}

#ifdef USE_CUDA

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

typedef tm_tensor *(*forward_fn)(pn_model *, uint32_t, pn_state *);

/* Greedy-decode `n_gen` tokens after `logits` (consumed). */
static void greedy(pn_model *m, forward_fn f, pn_state *st, tm_tensor *logits, uint32_t *out,
                   int n_gen)
{
    int nv = m->config.n_vocab;
    for (int i = 0; i < n_gen && logits; i++) {
        out[i] = argmax_f(logits->data, nv);
        tm_free(logits);
        logits = i + 1 < n_gen ? f(m, out[i], st) : NULL;
    }
    if (logits)
        tm_free(logits);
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

/* The batched prefill with override rows (rows may be NULL). The host arm declines the batched
 * path, as callers expect (NULL, state untouched): there the prompt goes token by token with the
 * same rows, as the ASR decoder and the serve do. */
static tm_tensor *prefill_rows(pn_model *m, pn_state *st, const uint32_t *p, const float **rows, int n)
{
    if (pn_llama_cuda_attention_on_die(m))
        return pn_llama_prefill(m, p, rows, n, st);
    tm_tensor *declined = pn_llama_prefill(m, p, rows, n, st);
    CHECK(!declined && st->pos == 0, "host arm: the batched prefill declines and leaves the state");
    if (declined)
        tm_free(declined);
    tm_tensor *logits = NULL;
    for (int i = 0; i < n; i++) {
        if (logits)
            tm_free(logits);
        st->embd_override = rows ? rows[i] : NULL;
        logits = m->forward(m, p[i], st);
        st->embd_override = NULL;
        if (!logits)
            return NULL;
    }
    return logits;
}

/* E: snapshot st (on the die), restore into a fresh state, continue both for n tokens. */
static void check_snapshot_roundtrip(pn_model *m, pn_state *st, uint32_t next, int n)
{
    tm_tensor *l = m->forward(m, next, st);   /* binds st on the die: the snapshot reads it there */
    uint32_t nxt = l ? argmax_f(l->data, m->config.n_vocab) : 0;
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


#endif /* USE_CUDA */

/* ---- the CPU reference: in process, or a file written on a CPU box ---- */

#define REF_MAGIC "llama-cuda-dense-ref 2"
#define REF_TOPK 32   /* step-0 logits kept: the top 32 (a small text file) */

typedef struct {
    int n_prompt, n_gen, n_vocab;
    uint32_t *prompt;
    uint32_t gen[MAX_GEN];
    int n_top;
    uint32_t top_idx[REF_TOPK];   /* step-0 logits, highest first */
    float top_val[REF_TOPK];
} cpu_ref;

static void top_logits(const float *v, int n, cpu_ref *r);

/* A: the prompt token by token through pn_llama_forward, then greedy decode. */
static int cpu_reference(pn_model *m, const uint32_t *prompt, int n, int n_gen, cpu_ref *r)
{
    pn_state *s = pn_state_new(m);
    tm_tensor *l = NULL;
    for (int i = 0; s && i < n; i++) {
        if (l)
            tm_free(l);
        l = pn_llama_forward(m, prompt[i], s);
    }
    if (!l) {
        pn_state_free(s);
        return -1;
    }
    r->n_prompt = n;
    r->n_gen = n_gen;
    r->n_vocab = m->config.n_vocab;
    r->prompt = memcpy(malloc((size_t)n * sizeof(uint32_t)), prompt, (size_t)n * sizeof(uint32_t));
    top_logits(l->data, r->n_vocab, r);
    for (int i = 0; i < n_gen && l; i++) {
        r->gen[i] = argmax_f(l->data, r->n_vocab);
        tm_free(l);
        l = i + 1 < n_gen ? pn_llama_forward(m, r->gen[i], s) : NULL;
    }
    if (l)
        tm_free(l);
    pn_state_free(s);
    return 0;
}

/* The REF_TOPK largest logits, highest first. */
static void top_logits(const float *v, int n, cpu_ref *r)
{
    r->n_top = n < REF_TOPK ? n : REF_TOPK;
    for (int k = 0; k < r->n_top; k++) {
        int best = -1;
        for (int i = 0; i < n; i++) {
            int taken = 0;
            for (int j = 0; j < k && !taken; j++)
                taken = r->top_idx[j] == (uint32_t)i;
            if (!taken && (best < 0 || v[i] > v[best]))
                best = i;
        }
        r->top_idx[k] = (uint32_t)best;
        r->top_val[k] = v[best];
    }
}

static int ref_write(const char *path, const cpu_ref *r)
{
    FILE *f = fopen(path, "w");
    if (!f)
        return -1;
    fprintf(f, "%s %d %d %d %d\n", REF_MAGIC, r->n_prompt, r->n_gen, r->n_vocab, r->n_top);
    for (int i = 0; i < r->n_prompt; i++)
        fprintf(f, "%u%c", r->prompt[i], i + 1 < r->n_prompt ? ' ' : '\n');
    for (int i = 0; i < r->n_gen; i++)
        fprintf(f, "%u%c", r->gen[i], i + 1 < r->n_gen ? ' ' : '\n');
    for (int i = 0; i < r->n_top; i++)
        fprintf(f, "%u:%.9g%c", r->top_idx[i], (double)r->top_val[i], i + 1 < r->n_top ? ' ' : '\n');
    return fclose(f);
}

static int ref_read(const char *path, cpu_ref *r)
{
    FILE *f = fopen(path, "r");
    char magic[sizeof REF_MAGIC];
    memset(r, 0, sizeof *r);
    int ok = f && fread(magic, 1, sizeof REF_MAGIC - 1, f) == sizeof REF_MAGIC - 1 &&
             memcmp(magic, REF_MAGIC, sizeof REF_MAGIC - 1) == 0 &&
             fscanf(f, "%d %d %d %d", &r->n_prompt, &r->n_gen, &r->n_vocab, &r->n_top) == 4 &&
             r->n_prompt > 0 && r->n_prompt < 4096 && r->n_gen > 0 && r->n_gen <= MAX_GEN &&
             r->n_top > 0 && r->n_top <= REF_TOPK;
    if (ok)
        r->prompt = malloc((size_t)r->n_prompt * sizeof(uint32_t));
    for (int i = 0; ok && i < r->n_prompt; i++)
        ok = fscanf(f, "%u", &r->prompt[i]) == 1;
    for (int i = 0; ok && i < r->n_gen; i++)
        ok = fscanf(f, "%u", &r->gen[i]) == 1;
    for (int i = 0; ok && i < r->n_top; i++)
        ok = fscanf(f, "%u:%f", &r->top_idx[i], &r->top_val[i]) == 2;
    if (f)
        fclose(f);
    return ok ? 0 : -1;
}

#ifdef USE_CUDA
/* max |logit - CPU| over the reference's top entries */
static double top_diff(const void *logits, const cpu_ref *r)
{
    double worst = 0.0;
    for (int i = 0; i < r->n_top; i++)
        worst = fmax(worst, fabs((double)((const float *)logits)[r->top_idx[i]] - r->top_val[i]));
    return worst;
}
#endif

#ifdef USE_CUDA

/* B-E on the die against the reference. */
static void run_gpu(pn_model *m, const cpu_ref *ref, int strict)
{
    int nv = m->config.n_vocab, n = ref->n_prompt, n_gen = ref->n_gen;
    const uint32_t *prompt = ref->prompt;
    uint32_t gb[MAX_GEN], gt[MAX_GEN], go[MAX_GEN];
    pn_state *sb = pn_state_new(m), *sc = pn_state_new(m), *sd = pn_state_new(m);
    tm_tensor *lb = prefill_rows(m, sb, prompt, NULL, n);
    tm_tensor *lc = per_token(m, m->forward, sc, prompt, n);
    const pn_llama_qweights *qw = (const pn_llama_qweights *)m->weights;
    const float **rows = calloc((size_t)n, sizeof *rows);
    float *row_buf = malloc((size_t)n * (size_t)m->config.n_embd * sizeof(float));
    for (int i = 0; rows && row_buf && i < n; i += 2) {   /* every other row through the override path */
        float *r = row_buf + (size_t)i * (size_t)m->config.n_embd;
        pn_llama_embd_row(qw, prompt[i], r);   /* the die holds the rows once the host table is gone */
        rows[i] = r;
    }
    tm_tensor *ld = prefill_rows(m, sd, prompt, rows, n);
    CHECK(lb && lc && ld, "B-D: every run produced logits");
    if (!lb || !lc || !ld)
        return;
    printf("  step-0 max |logit - CPU| over the CPU's top %d: prefill %.3g, per-token %.3g\n",
           ref->n_top, top_diff(lb->data, ref), top_diff(lc->data, ref));
    CHECK(memcmp(lb->data, ld->data, (size_t)nv * sizeof(float)) == 0,
          "D: override rows give the prefill's logits bit for bit");
    uint32_t want0 = ref->top_idx[0];
    CHECK(argmax_f(lb->data, nv) == want0 && argmax_f(lc->data, nv) == want0,
          "step 0: same greedy token as the CPU");
    greedy(m, m->forward, sb, lb, gb, n_gen);
    greedy(m, m->forward, sc, lc, gt, n_gen);
    greedy(m, m->forward, sd, ld, go, n_gen);
    same_tokens("B: batched prefill + decode vs CPU", ref->gen, gb, n_gen, strict);
    same_tokens("C: per-token prompt + decode vs CPU", ref->gen, gt, n_gen, strict);
    same_tokens("D: override-row prefill vs B", gb, go, n_gen, 1);
    check_snapshot_roundtrip(m, sb, gb[n_gen - 1], 8);
    free(rows);
    free(row_buf);
    pn_state_free(sb); pn_state_free(sc); pn_state_free(sd);
}

#endif /* USE_CUDA */

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : NULL, *ref_in = NULL, *ref_out = NULL;
    int strict = 0, n_gen = 32;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--strict") == 0)
            strict = 1;
        else if (strcmp(argv[i], "--gen") == 0 && i + 1 < argc)
            n_gen = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ref") == 0 && i + 1 < argc)
            ref_in = argv[++i];
        else if (strcmp(argv[i], "--cpu-ref") == 0 && i + 1 < argc)
            ref_out = argv[++i];
    }
    if (n_gen < 1 || n_gen > MAX_GEN || !path) {
        fprintf(stderr, "usage: test_llama_cuda_dense <model.gguf> [--strict] [--gen N<=%d] "
                "[--ref FILE | --cpu-ref FILE]\n", MAX_GEN);
        return 2;
    }
    printf("test_llama_cuda_dense %s%s, weights %s\n", path, strict ? " (strict)" : "",
           getenv("PN_LLAMA_GPU_WEIGHTS") ? getenv("PN_LLAMA_GPU_WEIGHTS") : "native");
    cpu_ref ref;
    memset(&ref, 0, sizeof ref);
    if (ref_in && ref_read(ref_in, &ref) != 0) {
        printf("test_llama_cuda_dense: cannot read the reference %s -- FAIL\n", ref_in);
        return 1;
    }
    /* --cpu-ref: the host forward only (a CPU box has no die to place the model on). */
    pn_load_opts lo = { 0 };
    lo.cpu_only = true;
    pn_model *m = pn_load_ex(path, ref_out ? &lo : NULL);
    if (!m) {
        printf("test_llama_cuda_dense: cannot load %s -- FAIL\n", path);
        return 1;
    }
    int n = 0;
    int *ids = pn_bpe_encode(m->tokenizer, k_prompt, &n);
    uint32_t *prompt = malloc((size_t)n * sizeof *prompt);
    for (int i = 0; i < n; i++)
        prompt[i] = (uint32_t)ids[i];
    printf("  prompt %d tokens, decode %d\n", n, ref_in ? ref.n_gen : n_gen);
    if (ref_in)
        CHECK(ref.n_prompt == n && memcmp(ref.prompt, prompt, (size_t)n * sizeof *prompt) == 0 &&
              ref.n_vocab == m->config.n_vocab, "the reference was made from this prompt and vocab");
    else if (cpu_reference(m, prompt, n, n_gen, &ref) != 0)
        CHECK(0, "A: the CPU forward ran");
    if (ref_out) {
        CHECK(ref.n_top > 0 && ref_write(ref_out, &ref) == 0, "reference written");
    } else {
#ifdef USE_CUDA
        if (m->forward != pn_llama_forward_cuda) {
            CHECK(0, "the CUDA dense forward was selected");
        } else {
            printf("  attention arm: %s\n", pn_llama_cuda_attention_on_die(m) ? "on die" : "host");
            if (ref.n_top > 0)
                run_gpu(m, &ref, strict);
        }
#else
        printf("  no GPU runs: this is not a USE_CUDA=1 build (use --cpu-ref FILE)\n");
#endif
    }
    free(ids);
    free(prompt);
    free(ref.prompt);
    pn_model_free(m);
    if (g_failed) {
        printf("test_llama_cuda_dense: %d FAILED\n", g_failed);
        return 1;
    }
    printf("test_llama_cuda_dense: all passed\n");
    return 0;
}
