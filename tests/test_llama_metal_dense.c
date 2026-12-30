/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_llama_metal_dense.c
 * @brief  The dense Qwen3 forward on Metal (llama_forward_metal.c) against the CPU forward, on the tiny Qwen3-ASR
 *         model's decoder (2 layers, 128 wide, 2 heads x 64, 1 KV head, qk-norm, BF16): a prefill of mixed token and
 *         embedding rows then greedy steps (same tokens; logits within 1e-4 of the RMS at every step), a prefill
 *         longer than one Metal block, a rewind (state->pos back, the rest prefilled again) equal to the straight
 *         run, a state switched between the two forwards mid-sequence (the KV ring is shared), the greedy rows pass
 *         (pn_llama_prefill_argmax) giving each step's next token, unload restoring
 *         the CPU forward, and a refused upload leaving the model on the CPU.
 *
 * Without USE_METAL only the refusal runs.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/models/llama.h"
#include "../src/models/llama_metal.h"
#include "qwen3_asr_tiny.h"

#define DIR "build/test_llama_metal_dense"
#define TOL 1e-4
#define N_PROMPT 40
#define N_STEPS 24

static int g_failed;

static void check(int ok, const char *what)
{
    printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    g_failed |= !ok;
}

#ifdef USE_METAL
static double rel_err(const float *a, const float *b, size_t n)
{
    double ss = 0.0, worst = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (!(d == d))
            return 1e30;
        ss += (double)b[i] * b[i];
        worst = d > worst ? d : worst;
    }
    return ss > 0.0 ? worst / sqrt(ss / (double)n) : worst;
}

static int argmax(const float *v, int n)
{
    int b = 0;
    for (int i = 1; i < n; i++)
        b = v[i] > v[b] ? i : b;
    return b;
}

#endif

static pn_model *open_profile(const char *path, const char *profile)
{
    char err[256];
    pn_open_opts o = { .profile = profile };
    pn_model *m = pn_open(path, &o, err, sizeof err);
    if (!m)
        printf("    open %s: %s\n", profile, err);
    return m;
}

#ifdef USE_METAL
/* A prompt of N_PROMPT rows: tokens, rows 10 .. 19 replaced by embedding rows. */
static uint32_t g_tok[1024];
static float g_emb[10 * 128];
static const float *g_rows[1024];

static void make_prompt(int n)
{
    uint32_t s = 12345u;
    for (int i = 0; i < n; i++) {
        s = s * 1103515245u + 12345u;
        g_tok[i] = (s >> 8) % 500u;
        g_rows[i] = NULL;
    }
    for (int i = 0; i < 10 * 128; i++)
        g_emb[i] = 0.02f * sinf(0.37f * (float)i);
    for (int r = 0; r < 10 && n > 20; r++)
        g_rows[10 + r] = g_emb + r * 128;
}

/* Prefill then greedy steps; logits of every step into out[(N_STEPS + 1)][vocab], the chosen tokens into ids. */
static int run(pn_model *m, pn_state *st, int n_prompt, float *out, int *ids)
{
    int v = m->config.n_vocab;
    pn_state_reset(st);
    tm_tensor *t = pn_llama_prefill(m, g_tok, g_rows, n_prompt, st);
    for (int k = 0; t && k <= N_STEPS; k++) {
        memcpy(out + (size_t)k * v, t->data, (size_t)v * sizeof(float));
        ids[k] = argmax(t->data, v);
        tm_free(t);
        t = k < N_STEPS ? m->forward(m, (uint32_t)ids[k], st) : NULL;
        if (k < N_STEPS && !t)
            return -1;
    }
    return st->pos == n_prompt + N_STEPS ? 0 : -1;
}

static void test_metal_vs_cpu(pn_model *cpu, pn_model *mt)
{
    int v = cpu->config.n_vocab, ids0[N_STEPS + 1], ids1[N_STEPS + 1];
    float *l0 = malloc((size_t)(N_STEPS + 1) * v * sizeof(float)), *l1 = malloc((size_t)(N_STEPS + 1) * v * sizeof(float));
    pn_state *s0 = pn_state_new(cpu), *s1 = pn_state_new(mt);
    check(pn_llama_model_metal_loaded(mt) && !pn_llama_model_metal_loaded(cpu), "the Metal load runs the Metal forward");
    for (int pass = 0; pass < 2; pass++) {
        int n = pass ? 600 : N_PROMPT;   /* 600: more than one Metal prefill block */
        make_prompt(n);
        long rows0 = pn_llama_metal_rows(mt);
        int ok = l0 && l1 && s0 && s1 && run(cpu, s0, n, l0, ids0) == 0 && run(mt, s1, n, l1, ids1) == 0;
        double e = ok ? rel_err(l1, l0, (size_t)(N_STEPS + 1) * v) : 1e30;
        printf("    %d-row prefill + %d steps: logits worst |delta| / RMS %.3g\n", n, N_STEPS, e);
        check(ok && memcmp(ids0, ids1, sizeof ids0) == 0, pass ? "600 rows: same greedy tokens" : "same greedy tokens");
        check(pn_llama_metal_rows(mt) - rows0 == n + N_STEPS, "every prompt row and step ran on Metal");
        check(e <= TOL, pass ? "600 rows: logits within 1e-4" : "logits within 1e-4 at every step");
    }

    /* Rewind: 40 rows, back to 25, rows 25 .. 39 again, then the steps: as the straight run. */
    make_prompt(N_PROMPT);
    int v2 = v, ids2[N_STEPS + 1];
    float *l2 = malloc((size_t)(N_STEPS + 1) * v * sizeof(float));
    run(mt, s1, N_PROMPT, l1, ids1);
    pn_state_reset(s1);
    tm_tensor *t = pn_llama_prefill(mt, g_tok, g_rows, N_PROMPT, s1);
    tm_free(t);
    s1->pos = 25;
    t = pn_llama_prefill(mt, g_tok + 25, g_rows + 25, N_PROMPT - 25, s1);
    for (int k = 0; t && l2 && k <= N_STEPS; k++) {
        memcpy(l2 + (size_t)k * v2, t->data, (size_t)v2 * sizeof(float));
        ids2[k] = argmax(t->data, v2);
        tm_free(t);
        t = k < N_STEPS ? mt->forward(mt, (uint32_t)ids2[k], s1) : NULL;
    }
    check(l2 && memcmp(ids1, ids2, sizeof ids1) == 0 && rel_err(l2, l1, (size_t)(N_STEPS + 1) * v) <= TOL,
          "a rewind to row 25 and a prefill of the rest = the straight run");

    /* One state, prefill on Metal, steps on the CPU forward: the CPU reads the KV rows Metal wrote. */
    pn_state_reset(s1);
    t = pn_llama_prefill(mt, g_tok, g_rows, N_PROMPT, s1);
    pn_forward_fn metal_fwd = mt->forward;
    mt->forward = pn_llama_forward;
    for (int k = 0; t && l2 && k <= N_STEPS; k++) {
        memcpy(l2 + (size_t)k * v, t->data, (size_t)v * sizeof(float));
        ids2[k] = argmax(t->data, v);
        tm_free(t);
        t = k < N_STEPS ? mt->forward(mt, (uint32_t)ids2[k], s1) : NULL;
    }
    mt->forward = metal_fwd;
    run(cpu, s0, N_PROMPT, l0, ids0);
    check(l2 && memcmp(ids0, ids2, sizeof ids0) == 0 && rel_err(l2, l0, (size_t)(N_STEPS + 1) * v) <= TOL,
          "Metal prefill + CPU steps on one state = the CPU run (one shared KV ring)");

    /* Greedy rows: the prompt, then the steps' tokens in one batched pass: each row's greedy token is the next step's
     * (the straight run's ids1), and pos moves by the rows. */
    make_prompt(N_PROMPT);
    run(mt, s1, N_PROMPT, l1, ids1);
    pn_state_reset(s1);
    t = pn_llama_prefill(mt, g_tok, g_rows, N_PROMPT, s1);
    tm_free(t);
    uint32_t steps[N_STEPS];
    int am[N_STEPS];
    for (int k = 0; k < N_STEPS; k++)
        steps[k] = (uint32_t)ids1[k];
    int vrc = pn_llama_prefill_argmax(mt, steps, NULL, N_STEPS, 0, s1, am);
    check(vrc == 0 && s1->pos == N_PROMPT + N_STEPS && memcmp(am, ids1 + 1, sizeof am) == 0,
          "greedy rows on Metal: every row's greedy token is the next step's");

    /* The prompt (its embedding rows too) and the steps' tokens in ONE pass, greedy tokens from the prompt's last
     * row on: the prompt's own greedy token, then each step's. */
    uint32_t all[N_PROMPT + N_STEPS];
    const float *rows[N_PROMPT + N_STEPS];
    int am2[N_STEPS + 1];
    for (int k = 0; k < N_PROMPT; k++) {
        all[k] = g_tok[k];
        rows[k] = g_rows[k];
    }
    for (int k = 0; k < N_STEPS; k++) {
        all[N_PROMPT + k] = steps[k];
        rows[N_PROMPT + k] = NULL;
    }
    pn_state_reset(s1);
    vrc = pn_llama_prefill_argmax(mt, all, rows, N_PROMPT + N_STEPS, N_PROMPT - 1, s1, am2);
    check(vrc == 0 && s1->pos == N_PROMPT + N_STEPS && memcmp(am2, ids1, sizeof am2) == 0,
          "greedy rows on Metal from the prompt's last row: the prompt's greedy token, then each step's");

    pn_state_free(s0);
    pn_state_free(s1);
    pn_llama_metal_unload(mt);
    check(mt->forward == pn_llama_forward && !pn_llama_model_metal_loaded(mt), "unload: the CPU forward again");
    free(l0);
    free(l1);
    free(l2);
}
#endif

int main(void)
{
    char path[256];
    setvbuf(stdout, NULL, _IONBF, 0);
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    snprintf(path, sizeof path, "%s/tiny-qwen3asr.gguf", DIR);
    printf("test_llama_metal_dense\n");
    check(qwen3_asr_tiny_write(path) == 0, "the tiny Qwen3-ASR model is written");
    pn_model *cpu = open_profile(path, "mac-bf16");
    check(cpu && cpu->forward == pn_llama_forward, "mac-bf16: the CPU forward");
    char err[256] = "";
    setenv("PN_METAL_DISABLE", "1", 1);
    check(cpu && pn_llama_metal_upload(cpu, err, sizeof err) == -1 && cpu->forward == pn_llama_forward && err[0],
          "a refused upload leaves the CPU forward, with a reason");
    unsetenv("PN_METAL_DISABLE");
#ifdef USE_METAL
    pn_model *mt = open_profile(path, "mac-metal-bf16");
    if (cpu && mt)
        test_metal_vs_cpu(cpu, mt);
    else
        check(0, "both profiles load");
    pn_model_free(mt);
#endif
    pn_model_free(cpu);
    printf(g_failed ? "test_llama_metal_dense: FAILED\n" : "test_llama_metal_dense: all passed\n");
    return g_failed;
}
