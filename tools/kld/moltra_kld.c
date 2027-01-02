/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file moltra_kld.c
 * @brief llama-perplexity --kl-divergence on one CUDA die: a dense Qwen2 / Qwen3 GGUF through the batched on-die
 *        prefill (pn_llama_prefill_logits_cuda), the KL arithmetic of kld_math.c, llama.cpp's own base-file format.
 *
 *   usage: moltra-kld <model.gguf> --tokens FILE [--chunks N] --base-out BASE      (the reference model)
 *          moltra-kld <model.gguf> --base BASE [--chunks N]                          (a quantized arm)
 *          options: --check-host N (chunk 0's positions n_ctx/2 .. N-1 also through pn_infer, the serving path:
 *                   the largest logit difference and the argmax agreement are printed);
 *                   --verify-weights (after the last chunk, every device weight row read back and compared bit for
 *                   bit with the file: a weak die bit fails the run, exit 3)
 *
 * --tokens is a llama.cpp base file or its head (header + tokens: `head -c $((20 + 4*n_ctx*n_chunk))`): the text as
 * llama-perplexity tokenized it, so both runs score the same tokens. The chunking is llama-perplexity's: n_ctx tokens a
 * chunk from a fresh sequence, token 0 replaced by BOS when the GGUF's tokenizer.ggml.add_bos_token says so (else
 * none, the qwen2 pre-tokenizer's default), rows n_ctx/2 .. n_ctx - 2 scored. --base-out writes the base file
 * (llama-perplexity --kl-divergence reads it too); --base reads one (from this tool or llama-perplexity
 * --kl-divergence-base) and prints llama-perplexity's statistics block. Weights are uploaded as f32
 * (PN_LLAMA_GPU_WEIGHTS=f32 unless set): an F16 / BF16 GGUF's values exactly.
 *
 * @status complete
 * @issues None
 * @todo None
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
#include "tools/kld/kld_math.h"

#ifndef USE_CUDA
int main(void)
{
    fprintf(stderr, "moltra-kld: built without CUDA (make USE_CUDA=1 tools/kld/moltra-kld)\n");
    return 2;
}
#else

typedef struct {
    uint32_t n_ctx;
    int32_t n_vocab, n_chunk;
    int32_t *tokens;
} kld_text;

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* The header and tokens of a base file (or its head). f is left at the first base row. 0, or -1. */
static int read_text(FILE *f, const char *path, kld_text *t)
{
    char magic[8];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "_logits_", 8) != 0 || fread(&t->n_ctx, 4, 1, f) != 1 ||
        fread(&t->n_vocab, 4, 1, f) != 1 || fread(&t->n_chunk, 4, 1, f) != 1 || t->n_ctx < 4 || t->n_ctx > 1u << 20 ||
        t->n_chunk <= 0 || t->n_chunk > 1 << 16) {
        fprintf(stderr, "moltra-kld: %s is not a llama.cpp logits file\n", path);
        return -1;
    }
    size_t n = (size_t)t->n_ctx * (size_t)t->n_chunk;
    t->tokens = malloc(n * sizeof(int32_t));
    if (!t->tokens || fread(t->tokens, sizeof(int32_t), n, f) != n) {
        fprintf(stderr, "moltra-kld: %s: short token list\n", path);
        return -1;
    }
    return 0;
}

/* llama.cpp's add_bos for these vocabularies: the GGUF key when present, else false (qwen2 pre-tokenizer). */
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

/* --check-host: chunk 0's positions [first, upto) through pn_infer (a fresh state, one token at a time). */
static void check_host(pn_model *model, const uint32_t *tok, int first, int upto, int n_vocab, const float *logits)
{
    pn_state *s = pn_state_new(model);
    double worst = 0;
    int agree = 0, n = 0;
    for (int p = 0; s && p < upto; p++) {
        pn_output *o = pn_infer(model, s, tok[p]);
        if (!o || o->n != n_vocab) {
            fprintf(stderr, "moltra-kld: check-host: pn_infer failed at %d\n", p);
            pn_output_free(o);
            break;
        }
        if (p >= first) {
            const float *a = o->data, *b = logits + (size_t)(p - first) * n_vocab;
            int ia = 0, ib = 0;
            for (int i = 0; i < n_vocab; i++) {
                double d = fabs((double)a[i] - (double)b[i]);
                worst = d > worst ? d : worst;
                ia = a[i] > a[ia] ? i : ia;
                ib = b[i] > b[ib] ? i : ib;
            }
            agree += ia == ib;
            n++;
        }
        pn_output_free(o);
    }
    printf("check-host: %d rows, max |logit diff| %.6g, argmax agree %d/%d\n", n, worst, agree, n);
    pn_state_free(s);
}

int main(int argc, char **argv)
{
    const char *model_path = NULL, *tokens_path = NULL, *base_out = NULL, *base_in = NULL;
    int chunks = -1, check = 0, verify = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--tokens") && v) tokens_path = argv[++i];
        else if (!strcmp(a, "--base-out") && v) base_out = argv[++i];
        else if (!strcmp(a, "--base") && v) base_in = argv[++i];
        else if (!strcmp(a, "--chunks") && v) chunks = atoi(argv[++i]);
        else if (!strcmp(a, "--check-host") && v) check = atoi(argv[++i]);
        else if (!strcmp(a, "--verify-weights")) verify = 1;
        else if (a[0] != '-' && !model_path) model_path = a;
        else {
            fprintf(stderr, "moltra-kld: unknown or incomplete argument %s\n", a);
            return 2;
        }
    }
    if (!model_path || !!base_out == !!base_in || (base_out && !tokens_path)) {
        fprintf(stderr, "usage: moltra-kld <model.gguf> --tokens FILE [--chunks N] --base-out BASE\n"
                        "       moltra-kld <model.gguf> --base BASE [--chunks N]   [--check-host N] [--verify-weights]\n");
        return 2;
    }
    double t0 = now_s();
    const char *text_path = base_in ? base_in : tokens_path;
    FILE *tf = fopen(text_path, "rb");
    kld_text t = { 0 };
    if (!tf || read_text(tf, text_path, &t) != 0)
        return 1;
    if (!base_in)
        fclose(tf);
    const int n_ctx = (int)t.n_ctx, first = n_ctx / 2, rows = n_ctx - 1 - first;
    const int n_chunk = chunks > 0 && chunks < t.n_chunk ? chunks : t.n_chunk;

    setenv("PN_LLAMA_GPU_WEIGHTS", "f32", 0);
    uint32_t bos = 0;
    int add_bos = gguf_add_bos(model_path, &bos);
    pn_load_opts opts = { 0 };
    opts.ctx_cap = n_ctx;
    pn_model *model = add_bos < 0 ? NULL : pn_load_ex(model_path, &opts);
    if (!model || !pn_llama_model_gpu_loaded(model)) {
        fprintf(stderr, "moltra-kld: %s did not load onto a CUDA die\n", model_path);
        return 1;
    }
    const int n_vocab = model->config.n_vocab;
    if (base_in && n_vocab != t.n_vocab) {
        fprintf(stderr, "moltra-kld: the model has %d logits, the base file %d\n", n_vocab, t.n_vocab);
        return 1;
    }
    double t_load = now_s() - t0;
    printf("moltra-kld: %s, n_ctx %d, %d chunks, n_vocab %d, add_bos %d, weights %s, load %.1f s\n", model_path,
           n_ctx, n_chunk, n_vocab, add_bos, getenv("PN_LLAMA_GPU_WEIGHTS"), t_load);

    const size_t nv = KLD_NV(n_vocab);
    float *logits = malloc((size_t)(n_ctx - first) * n_vocab * sizeof(float));
    uint16_t *lp = malloc((size_t)rows * nv * sizeof(uint16_t));
    uint32_t *chunk_tok = malloc((size_t)n_ctx * sizeof(uint32_t));
    float *kld_v = base_in ? malloc((size_t)rows * n_chunk * sizeof(float)) : NULL;
    float *pd_v = base_in ? malloc((size_t)rows * n_chunk * sizeof(float)) : NULL;
    pn_state *state = pn_state_new(model);
    FILE *out = base_out ? fopen(base_out, "wb") : NULL;
    if (!logits || !lp || !chunk_tok || (base_in && (!kld_v || !pd_v)) || !state || (base_out && !out)) {
        fprintf(stderr, "moltra-kld: out of memory, or %s not writable\n", base_out ? base_out : "-");
        return 1;
    }
    if (out) {
        int32_t hdr[3] = { (int32_t)t.n_ctx, n_vocab, n_chunk };
        if (fwrite("_logits_", 1, 8, out) != 8 || fwrite(hdr, 4, 3, out) != 3 ||
            fwrite(t.tokens, 4, (size_t)n_ctx * n_chunk, out) != (size_t)n_ctx * n_chunk)
            return 1;
    }

    kld_acc acc = { 0 };
    double nll = 0, nll2 = 0, t_fwd = 0, t_math = 0;
    size_t count = 0;
    for (int c = 0; c < n_chunk; c++) {
        const int32_t *ct = t.tokens + (size_t)c * n_ctx;
        for (int i = 0; i < n_ctx; i++)
            chunk_tok[i] = (uint32_t)ct[i];
        if (add_bos)
            chunk_tok[0] = bos;
        double a = now_s();
        pn_state_reset(state);
        if (pn_llama_prefill_logits_cuda(model, chunk_tok, n_ctx, first, state, logits) != 0) {
            fprintf(stderr, "moltra-kld: the logits prefill refused chunk %d\n", c);
            return 1;
        }
        double b = now_s();
        t_fwd += b - a;
        if (c == 0 && check > first)
            check_host(model, chunk_tok, first, check < n_ctx ? check : n_ctx, n_vocab, logits);
        if (out) {
            for (int r = 0; r < rows; r++) {
                double v = kld_base_row(n_vocab, logits + (size_t)r * n_vocab, lp + (size_t)r * nv, ct[first + r + 1]);
                nll += v;
                nll2 += v * v;
            }
            count += rows;
            if (fwrite(lp, sizeof(uint16_t), (size_t)rows * nv, out) != (size_t)rows * nv) {
                fprintf(stderr, "moltra-kld: writing %s failed\n", base_out);
                return 1;
            }
            printf("[%d]%.4lf,", c + 1, exp(nll / count));
        } else {
            if (fread(lp, sizeof(uint16_t), (size_t)rows * nv, tf) != (size_t)rows * nv) {
                fprintf(stderr, "moltra-kld: %s: short base rows at chunk %d\n", base_in, c);
                return 1;
            }
            for (int r = 0; r < rows; r++) {
                size_t k = (size_t)c * rows + r;
                kld_v[k] = (float)kld_row(n_vocab, logits + (size_t)r * n_vocab, lp + (size_t)r * nv,
                                          ct[first + r + 1], &acc, &pd_v[k]);
            }
            double m, u;
            kld_mean_unc(acc.sum_kld, acc.sum_kld2, acc.count, &m, &u);
            printf("%4d  KLD %10.5lf ± %10.5lf  same top %6.3lf %%\n", c + 1, m, u, 100.0 * acc.n_same_top / acc.count);
        }
        t_math += now_s() - b;
        fflush(stdout);
    }
    printf("\n");
    if (out) {
        if (fclose(out) != 0)
            return 1;
        double mean = nll / count, var = nll2 / count - mean * mean;
        printf("Final estimate: PPL = %.4lf +/- %.5lf\n", exp(mean),
               exp(mean) * (var > 0 ? sqrt(var / (count - 1)) : 0.0));
    } else {
        fclose(tf);
        kld_summary s;
        if (kld_summarize(&acc, kld_v, pd_v, acc.count, &s) == 0)
            kld_print(stdout, &s, pd_v, acc.count);
    }
    double t_ver = now_s();
    long bad = verify ? pn_llama_cuda_verify_weights(model) : 0;
    t_ver = now_s() - t_ver;
    if (verify)
        printf("\nverify-weights: %ld rows differ from the file (%.1f s)\n", bad, t_ver);
    printf("\nmoltra-kld seconds: load %.1f forward %.1f math+io %.1f total %.1f (%.1f ms/chunk forward)\n", t_load,
           t_fwd, t_math, now_s() - t0, 1e3 * t_fwd / n_chunk);
    pn_state_free(state);
    pn_model_free(model);
    free(logits);
    free(lp);
    free(chunk_tok);
    free(kld_v);
    free(pd_v);
    free(t.tokens);
    return bad != 0 ? 3 : 0;
}
#endif /* USE_CUDA */
