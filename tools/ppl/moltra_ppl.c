/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file moltra_ppl.c
 * @brief llama-perplexity's PPL through Moltra's serving path: every chunk token by token through pn_infer (the
 *        forward pn_load picks: the CPU forward, or the CUDA dense forward on a die), scored as llama-perplexity
 *        scores it, on the tokens llama-perplexity scored.
 * @status complete
 * @issues None
 * @todo None
 *
 *   usage: moltra-ppl <model.gguf> --tokens FILE [--chunks N] [--cpu] [--batched] [--hash]
 *
 * --tokens is a llama.cpp logits file or its head (the 8-byte magic, n_ctx, n_vocab, n_chunk, then n_ctx * n_chunk
 * int32 tokens): the text as llama-perplexity tokenized it. Per chunk: a fresh sequence, token 0 replaced by BOS
 * when the GGUF's tokenizer.ggml.add_bos_token says so, rows n_ctx/2 .. n_ctx - 2 scored against the next token
 * (log-softmax in double). Prints llama-perplexity's "Final estimate: PPL = X +/- E". --cpu loads cpu_only; a CUDA
 * build otherwise places the model on a die, with f32 weights unless PN_LLAMA_GPU_WEIGHTS says otherwise. --hash
 * also prints LOGITHASH, FNV-1a 64 over every position's logits bytes: two builds with the same hash gave the same
 * logits bit for bit. --batched (with --cpu): each chunk's rows in one batched prefill (pn_llama_verify, the pass
 * pn_llama_prefill runs) instead of token by token.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "include/moltra.h"
#include "src/core/engine.h"
#include "src/formats/gguf.h"
#include "src/models/llama.h"

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* The header and tokens of a llama.cpp logits file (or its head). Caller frees *tokens. 0, or -1. */
static int read_tokens(const char *path, int *n_ctx, int *n_chunk, int32_t **tokens)
{
    FILE *f = fopen(path, "rb");
    char magic[8];
    uint32_t ctx = 0;
    int32_t vocab = 0, chunks = 0;
    int ok = f && fread(magic, 1, 8, f) == 8 && memcmp(magic, "_logits_", 8) == 0 && fread(&ctx, 4, 1, f) == 1 &&
             fread(&vocab, 4, 1, f) == 1 && fread(&chunks, 4, 1, f) == 1 && ctx >= 4 && ctx <= 1u << 20 &&
             chunks > 0 && chunks <= 1 << 16;
    size_t n = ok ? (size_t)ctx * (size_t)chunks : 0;
    *tokens = ok ? malloc(n * sizeof(int32_t)) : NULL;
    ok = ok && *tokens && fread(*tokens, sizeof(int32_t), n, f) == n;
    if (f)
        fclose(f);
    if (!ok) {
        fprintf(stderr, "moltra-ppl: %s is not a llama.cpp logits file (or is short)\n", path);
        return -1;
    }
    *n_ctx = (int)ctx;
    *n_chunk = chunks;
    return 0;
}

/* llama.cpp's add_bos: the GGUF key when present, else false. 1 / 0, or -1. */
static int gguf_add_bos(const char *path, uint32_t *bos)
{
    pn_gguf_file *g = pn_gguf_open(path);
    if (!g)
        return -1;
    pn_gguf_kv *kv = pn_gguf_find_kv(g, "tokenizer.ggml.add_bos_token");
    int add = kv && kv->type == GGUF_TYPE_BOOL ? (int)kv->value.b : 0;
    *bos = pn_gguf_get_u32(g, "tokenizer.ggml.bos_token_id", 0);
    pn_gguf_close(g);
    return add;
}

static uint64_t fnv1a(uint64_t h, const void *p, size_t n)
{
    const unsigned char *b = p;
    for (size_t i = 0; i < n; i++)
        h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

/* -log softmax(logits)[target], in double. */
static double nll_of(const float *logits, int n, int target)
{
    double mx = logits[0];
    for (int i = 1; i < n; i++)
        mx = logits[i] > mx ? logits[i] : mx;
    double sum = 0;
    for (int i = 0; i < n; i++)
        sum += exp((double)logits[i] - mx);
    return log(sum) + mx - (double)logits[target];
}

int main(int argc, char **argv)
{
    const char *model_path = NULL, *tokens_path = NULL;
    int chunks = -1, cpu = 0, hash = 0, batched = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--tokens") && v) tokens_path = argv[++i];
        else if (!strcmp(a, "--chunks") && v) chunks = atoi(argv[++i]);
        else if (!strcmp(a, "--cpu")) cpu = 1;
        else if (!strcmp(a, "--hash")) hash = 1;
        else if (!strcmp(a, "--batched")) batched = 1;
        else if (a[0] != '-' && !model_path) model_path = a;
        else {
            fprintf(stderr, "moltra-ppl: unknown argument %s\n", a);
            return 2;
        }
    }
    if (!model_path || !tokens_path) {
        fprintf(stderr, "usage: moltra-ppl <model.gguf> --tokens FILE [--chunks N] [--cpu] [--batched] [--hash]\n");
        return 2;
    }
    int n_ctx = 0, n_chunk = 0;
    int32_t *tokens = NULL;
    if (read_tokens(tokens_path, &n_ctx, &n_chunk, &tokens) != 0)
        return 1;
    if (chunks > 0 && chunks < n_chunk)
        n_chunk = chunks;
    const int first = n_ctx / 2;

    double t0 = now_s();
    setenv("PN_LLAMA_GPU_WEIGHTS", "f32", 0);
    uint32_t bos = 0;
    int add_bos = gguf_add_bos(model_path, &bos);
    pn_load_opts opts = { 0 };
    opts.ctx_cap = n_ctx;
    opts.cpu_only = cpu;
    pn_model *model = add_bos < 0 ? NULL : pn_load_ex(model_path, &opts);
    pn_state *state = model ? pn_state_new(model) : NULL;
    if (!state) {
        fprintf(stderr, "moltra-ppl: %s did not load\n", model_path);
        return 1;
    }
    if (batched && !cpu) {
        fprintf(stderr, "moltra-ppl: --batched needs --cpu\n");
        return 2;
    }
    const char *where = batched ? "cpu, batched prefill rows" : "cpu";
#ifdef USE_CUDA
    if (pn_llama_model_gpu_loaded(model))
        where = pn_llama_cuda_attention_on_die(model) ? "cuda (attention on die)" : "cuda (host attention)";
#endif
    printf("moltra-ppl: %s, n_ctx %d, %d chunks, n_vocab %d, add_bos %d, forward %s, load %.1f s\n", model_path, n_ctx,
           n_chunk, model->config.n_vocab, add_bos, where, now_s() - t0);

    uint64_t h = 0xcbf29ce484222325ull;
    double nll = 0, nll2 = 0, t1 = now_s();
    size_t count = 0;
    const int n_vocab = model->config.n_vocab;
    float *rows = batched ? malloc((size_t)(n_ctx - 1) * n_vocab * sizeof(float)) : NULL;
    uint32_t *ids = malloc((size_t)n_ctx * sizeof(uint32_t));
    if ((batched && !rows) || !ids) {
        fprintf(stderr, "moltra-ppl: out of memory\n");
        return 1;
    }
    for (int c = 0; c < n_chunk; c++) {
        const int32_t *ct = tokens + (size_t)c * n_ctx;
        pn_state_reset(state);
        for (int p = 0; p < n_ctx; p++)
            ids[p] = p == 0 && add_bos ? bos : (uint32_t)ct[p];
        if (batched && pn_llama_verify(model, ids, NULL, n_ctx - 1, state, rows) != 0) {
            fprintf(stderr, "moltra-ppl: pn_llama_verify failed at chunk %d\n", c);
            return 1;
        }
        for (int p = 0; p < n_ctx - 1; p++) {
            pn_output *o = batched ? NULL : pn_infer(model, state, ids[p]);
            const float *lg = batched ? rows + (size_t)p * n_vocab : o ? o->data : NULL;
            if (!lg || (o && o->n != n_vocab)) {
                fprintf(stderr, "moltra-ppl: pn_infer failed at chunk %d position %d\n", c, p);
                return 1;
            }
            if (hash)
                h = fnv1a(h, lg, (size_t)n_vocab * sizeof(float));
            if (p >= first) {
                double v = nll_of(lg, n_vocab, ct[p + 1]);
                nll += v;
                nll2 += v * v;
                count++;
            }
            pn_output_free(o);
        }
        if ((c + 1) % 10 == 0 || c + 1 == n_chunk)
            printf("[%d] %.4f (%.1f s)\n", c + 1, exp(nll / (double)count), now_s() - t1);
        fflush(stdout);
    }
    double m = nll / (double)count, m2 = nll2 / (double)count - m * m, ppl = exp(m);
    double err = m2 > 0 && count > 1 ? sqrt(m2 / (double)(count - 1)) * ppl : 0;
    printf("Final estimate: PPL = %.4f +/- %.5f\n", ppl, err);
    printf("moltra-ppl: %zu tokens scored, %.1f s forward\n", count, now_s() - t1);
    if (hash)
        printf("LOGITHASH %016llx (%d chunks)\n", (unsigned long long)h, n_chunk);
    pn_state_free(state);
    pn_model_free(model);
    free(rows);
    free(ids);
    free(tokens);
    return 0;
}
