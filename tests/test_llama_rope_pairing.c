/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_llama_rope_pairing.c
 * @brief  Every llama-family forward pairs q/k for RoPE the way llama.cpp does for the arch
 *         (pn_arch_rope_type): a qwen2 GGUF ropes NEOX, a llama GGUF interleaved.
 *
 * Two synthetic twins of one model: a `qwen2` GGUF with q/k rows in HF order (llama.cpp's
 * converter leaves Qwen2 unpermuted) and a `llama` GGUF whose q/k rows and biases carry the
 * converter's Llama permutation. llama.cpp runs the first NEOX and the second interleaved; the two
 * are one model (Q.K is invariant under a permutation of both), so every path must give the twins'
 * logits within float summation order: token by token (pn_llama_forward), the batched prefill rows
 * (pn_llama_verify), batched decode (pn_llama_forward_batch), the ragged verify (pn_llama_verify_batch),
 * the F32 fallback (pn_llama_forward_f32), and the qwen2 twin as HF safetensors. In a CUDA build with a
 * die the twins also load on it (the host-attention arm) and must agree there.
 *
 * Red proof: build with -DPN_ROPE_TYPE_RED (rope_type.c: qwen2 back to interleaved, the old
 * behaviour): every qwen2 GGUF check fails. Removing the NEOX gate on the safetensors permute in
 * llama.c fails the safetensors check.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/formats/gguf.h"
#include "../src/formats/gguf_kv_write.h"
#include "../src/models/llama.h"
#include "safetensors/safetensors.h"
#include "tensor/tensor.h"
#ifdef USE_CUDA
#include "cuda/fc_cuda.h"
#endif

#define DIR "build/test_llama_rope_pairing"
#define EMBD 64
#define HEADS 4
#define KV_HEADS 2
#define HD 16
#define FF 96
#define VOCAB 48
#define LAYERS 2
#define N 12                 /* positions: RoPE is the identity only at 0 */
#define TOL 1e-4             /* |logit| ~ 1: summation order moves the twins ~1e-5 at most */

static int g_failed;

static void check(int ok, const char *what)
{
    printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    g_failed += !ok;
}

static uint16_t bf16_of(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

static float bf16_exact(float f)
{
    uint32_t u = (uint32_t)bf16_of(f) << 16;
    memcpy(&f, &u, 4);
    return f;
}

/* Deterministic values in [-0.5, 0.5) keyed by a tensor index. */
static float value(int tensor, size_t i)
{
    uint32_t x = (uint32_t)(tensor * 2654435761u) ^ (uint32_t)(i * 40503u + 17u);
    x ^= x >> 13;
    x *= 0x5bd1e995u;
    x ^= x >> 15;
    return (float)(x & 0xffff) / 65536.0f - 0.5f;
}

/* One tensor of the model in HF order. kind: 0 a norm (f32 ~1), 1 a matrix (bf16), 2 a bias (f32). qk: the
 * heads when its rows are q or k (the converter permutes those for llama), else 0. */
typedef struct {
    const char *gguf, *hf;   /* "%d" = the layer */
    int cols, rows, kind, qk;
} spec;

static const spec SPECS[] = {
    { "token_embd.weight", "model.embed_tokens.weight", EMBD, VOCAB, 1, 0 },
    { "output_norm.weight", "model.norm.weight", EMBD, 0, 0, 0 },
    { "blk.%d.attn_norm.weight", "model.layers.%d.input_layernorm.weight", EMBD, 0, 0, 0 },
    { "blk.%d.ffn_norm.weight", "model.layers.%d.post_attention_layernorm.weight", EMBD, 0, 0, 0 },
    { "blk.%d.attn_q.weight", "model.layers.%d.self_attn.q_proj.weight", EMBD, HEADS * HD, 1, HEADS },
    { "blk.%d.attn_k.weight", "model.layers.%d.self_attn.k_proj.weight", EMBD, KV_HEADS * HD, 1, KV_HEADS },
    { "blk.%d.attn_v.weight", "model.layers.%d.self_attn.v_proj.weight", EMBD, KV_HEADS * HD, 1, 0 },
    { "blk.%d.attn_q.bias", "model.layers.%d.self_attn.q_proj.bias", HEADS * HD, 0, 2, HEADS },
    { "blk.%d.attn_k.bias", "model.layers.%d.self_attn.k_proj.bias", KV_HEADS * HD, 0, 2, KV_HEADS },
    { "blk.%d.attn_v.bias", "model.layers.%d.self_attn.v_proj.bias", KV_HEADS * HD, 0, 2, 0 },
    { "blk.%d.attn_output.weight", "model.layers.%d.self_attn.o_proj.weight", HEADS * HD, EMBD, 1, 0 },
    { "blk.%d.ffn_gate.weight", "model.layers.%d.mlp.gate_proj.weight", EMBD, FF, 1, 0 },
    { "blk.%d.ffn_up.weight", "model.layers.%d.mlp.up_proj.weight", EMBD, FF, 1, 0 },
    { "blk.%d.ffn_down.weight", "model.layers.%d.mlp.down_proj.weight", FF, EMBD, 1, 0 },
};
#define N_SPECS (int)(sizeof SPECS / sizeof SPECS[0])
#define PER_LAYER(s) (strstr(SPECS[s].gguf, "%d") != NULL)

/* llama.cpp's LlamaModel.permute: per head, row 2i <- row i and row 2i+1 <- row i + HD/2. */
static size_t src_row(const spec *p, int permute, size_t r)
{
    if (!permute || !p->qk)
        return r;
    size_t h = r / HD, j = r % HD;
    return h * HD + (j % 2 ? HD / 2 + j / 2 : j / 2);
}

/* Tensor t's element i (row-major), as the twin stores it. */
static float element(int s, int layer, int permute, size_t i)
{
    const spec *p = &SPECS[s];
    size_t cols = (size_t)p->cols, r = i / cols, c = i % cols;
    /* a 2-D tensor permutes its rows; a q/k bias (1-D) its elements */
    size_t at = p->rows ? src_row(p, permute, r) * cols + c : src_row(p, permute, i);
    float v = value(s * 16 + layer, at);
    /* bf16-exact, so the HF twin (all BF16) holds the GGUF twins' f32 norms and biases exactly */
    return bf16_exact(p->kind == 0 ? 1.0f + 0.1f * v : p->kind == 2 ? 0.2f * v : v);
}

static size_t numel(int s)
{
    return (size_t)SPECS[s].cols * (size_t)(SPECS[s].rows ? SPECS[s].rows : 1);
}

static void *tensor_bytes(int s, int layer, int permute)
{
    size_t n = numel(s);
    int bf = SPECS[s].kind == 1;
    void *d = malloc(n * (bf ? 2 : 4));
    for (size_t i = 0; d && i < n; i++) {
        float v = element(s, layer, permute, i);
        if (bf)
            ((uint16_t *)d)[i] = bf16_of(v);
        else
            ((float *)d)[i] = v;
    }
    return d;
}

/* The GGUF twin: arch "qwen2" (HF order) or "llama" (permuted). 0, or -1. */
static int write_gguf(const char *path, const char *arch)
{
    int permute = strcmp(arch, "llama") == 0;
    char key[96];
    ft_gguf_kv_buffer kv = { 0 };
    ft_gguf_kv_add_string(&kv, "general.architecture", arch);
#define KEY(k) (snprintf(key, sizeof key, "%s." k, arch), key)
    ft_gguf_kv_add_u32(&kv, KEY("embedding_length"), EMBD);
    ft_gguf_kv_add_u32(&kv, KEY("block_count"), LAYERS);
    ft_gguf_kv_add_u32(&kv, KEY("attention.head_count"), HEADS);
    ft_gguf_kv_add_u32(&kv, KEY("attention.head_count_kv"), KV_HEADS);
    ft_gguf_kv_add_u32(&kv, KEY("feed_forward_length"), FF);
    ft_gguf_kv_add_u32(&kv, KEY("context_length"), 256);
    ft_gguf_kv_add_f32(&kv, KEY("rope.freq_base"), 10000.0f);
    ft_gguf_kv_add_f32(&kv, KEY("attention.layer_norm_rms_epsilon"), 1e-6f);
#undef KEY
    enum { MAXT = N_SPECS * LAYERS };
    ft_gguf_write_tensor t[MAXT];
    char names[MAXT][64];
    int n = 0;
    memset(t, 0, sizeof t);
    for (int s = 0; s < N_SPECS; s++)
        for (int layer = 0; layer < (PER_LAYER(s) ? LAYERS : 1); layer++, n++) {
            snprintf(names[n], sizeof names[n], SPECS[s].gguf, layer);
            int bf = SPECS[s].kind == 1;
            t[n].name = names[n];
            t[n].n_dims = SPECS[s].rows ? 2 : 1;
            t[n].dims[0] = (uint64_t)SPECS[s].cols;
            t[n].dims[1] = (uint64_t)SPECS[s].rows;
            t[n].ggml_type = bf ? GGUF_QUANT_BF16 : GGUF_QUANT_F32;
            t[n].data = tensor_bytes(s, layer, permute);
            t[n].byte_count = numel(s) * (bf ? 2 : 4);
        }
    int rc = kv.failed || ft_gguf_write_file(path, kv.bytes, kv.used, kv.count, t, n, 32) != FT_GGUF_WRITE_OK ? -1 : 0;
    for (int i = 0; i < n; i++)
        free((void *)t[i].data);
    ft_gguf_kv_free(&kv);
    return rc;
}

/* The qwen2 twin as a HF checkpoint: model.safetensors + config.json. 0, or -1. */
static int write_hf(const char *st_path, const char *cfg_path)
{
    fs_writer *w = fs_writer_new();
    void *keep[N_SPECS * LAYERS];
    int n = 0;
    char name[96];
    for (int s = 0; s < N_SPECS; s++)
        for (int layer = 0; w && layer < (PER_LAYER(s) ? LAYERS : 1); layer++) {
            snprintf(name, sizeof name, SPECS[s].hf, layer);
            int64_t shape[2] = { SPECS[s].rows ? SPECS[s].rows : SPECS[s].cols, SPECS[s].cols };
            int bf = SPECS[s].kind == 1;
            keep[n] = tensor_bytes(s, layer, 0);
            if (!bf) {   /* the HF loader reads norms and biases as BF16 too */
                uint16_t *b = malloc(numel(s) * 2);
                for (size_t i = 0; i < numel(s); i++)
                    b[i] = bf16_of(((float *)keep[n])[i]);
                free(keep[n]);
                keep[n] = b;
            }
            fs_writer_add_tensor(w, name, FS_DTYPE_BF16, shape, SPECS[s].rows ? 2 : 1, keep[n]);
            n++;
        }
    int rc = w && fs_writer_save(w, st_path) ? 0 : -1;
    fs_writer_free(w);
    for (int i = 0; i < n; i++)
        free(keep[i]);
    FILE *f = fopen(cfg_path, "w");
    if (!f)
        return -1;
    fprintf(f, "{\"model_type\": \"qwen2\", \"hidden_size\": %d, \"num_attention_heads\": %d, "
               "\"num_key_value_heads\": %d, \"num_hidden_layers\": %d, \"intermediate_size\": %d, "
               "\"vocab_size\": %d, \"max_position_embeddings\": 256, \"rope_theta\": 10000.0, "
               "\"rms_norm_eps\": 1e-6, \"tie_word_embeddings\": true}\n",
            EMBD, HEADS, KV_HEADS, LAYERS, FF, VOCAB);
    return fclose(f) == 0 ? rc : -1;
}

static const uint32_t TOK[N] = { 3, 17, 29, 5, 41, 11, 2, 38, 23, 7, 44, 19 };

/* Logits of every position, token by token through model->forward: out [N][VOCAB]. 0, or -1. */
static int run_tokens(pn_model *m, float *out)
{
    pn_state *s = pn_state_new(m);
    int rc = s ? 0 : -1;
    for (int p = 0; rc == 0 && p < N; p++) {
        tm_tensor *l = m->forward(m, TOK[p], s);
        if (!l) {
            rc = -1;
            break;
        }
        memcpy(out + (size_t)p * VOCAB, l->data, VOCAB * sizeof(float));
        tm_free(l);   /* the forward advanced s->pos */
    }
    pn_state_free(s);
    return rc;
}

/* Every row's logits from one batched prefill (pn_llama_verify): out [N][VOCAB]. */
static int run_verify(pn_model *m, float *out)
{
    pn_state *s = pn_state_new(m);
    int rc = s ? pn_llama_verify(m, TOK, NULL, N, s, out) : -1;
    pn_state_free(s);
    return rc;
}

/* Two sequences prefilled (N - 1 and N - 5 rows), then one batched decode step: out [2][VOCAB]. */
static int run_decode_batch(pn_model *m, float *out)
{
    pn_state *s[2] = { pn_state_new(m), pn_state_new(m) };
    int rc = s[0] && s[1] ? 0 : -1;
    int len[2] = { N - 1, N - 5 };
    for (int b = 0; rc == 0 && b < 2; b++) {
        tm_tensor *l = pn_llama_prefill(m, TOK, NULL, len[b], s[b]);
        rc = l ? 0 : -1;
        tm_free(l);
    }
    uint32_t next[2] = { TOK[N - 1], TOK[N - 5] };
    if (rc == 0)
        rc = pn_llama_forward_batch(m, next, NULL, s, 2, out);
    pn_state_free(s[0]);
    pn_state_free(s[1]);
    return rc;
}

/* Ragged verify: N and N - 3 rows from position 0 in one pass: out [(2N - 3)][VOCAB]. */
static int run_verify_batch(pn_model *m, float *out)
{
    pn_state *s[2] = { pn_state_new(m), pn_state_new(m) };
    uint32_t tokens[2 * N];
    memcpy(tokens, TOK, sizeof TOK);
    memcpy(tokens + N, TOK, (N - 3) * sizeof(uint32_t));
    int n_tok[2] = { N, N - 3 };
    int rc = s[0] && s[1] ? pn_llama_verify_batch(m, tokens, s, n_tok, 2, out) : -1;
    pn_state_free(s[0]);
    pn_state_free(s[1]);
    return rc;
}

#define NO_RUN 1e30   /* a path that did not run, or a non-finite logit */

/* A NaN or an infinity, read off the bits (-ffast-math folds isnan away). */
static int not_finite(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    return (u & 0x7f800000u) == 0x7f800000u;
}

static double max_diff(const float *a, const float *b, size_t n)
{
    double d = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (not_finite(a[i]) || not_finite(b[i]))
            return NO_RUN;
        double e = fabs((double)a[i] - (double)b[i]);
        if (e > d)
            d = e;
    }
    return d;
}

/* One path on both twins; a twin path that fails to run is a failure. */
static void same(const char *what, int (*run)(pn_model *, float *), pn_model *q, pn_model *l, size_t rows)
{
    float *a = calloc(rows * VOCAB, sizeof(float)), *b = calloc(rows * VOCAB, sizeof(float));
    int ran = a && b && run(q, a) == 0 && run(l, b) == 0;
    double d = ran ? max_diff(a, b, rows * VOCAB) : NO_RUN;
    char msg[160];
    snprintf(msg, sizeof msg, "%s: qwen2 twin = llama twin (max |diff| %.3g, tol %.0e)", what, d, TOL);
    check(ran && d < TOL, msg);
    free(a);
    free(b);
}

/* The table is llama.cpp's llama_model_rope_type() for every arch the llama family loads. */
static void test_table(void)
{
    struct { pn_arch a; pn_rope_type t; const char *name; } want[] = {
        { PN_ARCH_LLAMA, PN_ROPE_NORM, "llama" },     { PN_ARCH_MISTRAL, PN_ROPE_NORM, "mistral" },
        { PN_ARCH_MIXTRAL, PN_ROPE_NORM, "mixtral" }, { PN_ARCH_QWEN2, PN_ROPE_NEOX, "qwen2" },
        { PN_ARCH_QWEN3, PN_ROPE_NEOX, "qwen3" },     { PN_ARCH_QWEN3_ASR, PN_ROPE_NEOX, "qwen3asr" },
        { PN_ARCH_QWEN3_TTS, PN_ROPE_NEOX, "qwen3tts" }, { PN_ARCH_PHI, PN_ROPE_NEOX, "phi3" },
        { PN_ARCH_QWEN35MOE, PN_ROPE_NEOX, "qwen35moe" }, { PN_ARCH_RWKVX, PN_ROPE_NONE, "rwkv" },
    };
    int bad = 0;
    for (size_t i = 0; i < sizeof want / sizeof want[0]; i++)
        if (pn_arch_rope_type(want[i].a) != want[i].t) {
            printf("    %s: rope type %d, llama.cpp says %d\n", want[i].name, pn_arch_rope_type(want[i].a), want[i].t);
            bad++;
        }
    check(bad == 0, "pn_arch_rope_type matches llama.cpp's table");
}

/* A twin on the quantized (mmap) llama path, as pn_load builds it (these tiny GGUFs carry no tokenizer, which
 * pn_load requires). die: upload it to the die and select the CUDA dense forward. NULL, or a pn_model_free'd model. */
static pn_model *load_q(const char *path, pn_arch arch, int die)
{
    pn_model *m = calloc(1, sizeof *m);
    pn_gguf_file *g = m ? pn_gguf_open(path) : NULL;
    if (!g) {
        free(m);
        return NULL;
    }
    m->config.arch = arch;
    m->weights = pn_llama_load_gguf_quantized(g, &m->config);
    m->forward = pn_llama_forward;
    if (!m->weights) {
        pn_gguf_close(g);
        free(m);
        return NULL;
    }
#ifdef USE_CUDA
    if (die) {
        fc_init_on(0);
        if (!fc_available() || pn_llama_gpu_upload(m) != 0 || !pn_llama_model_gpu_loaded(m)) {
            pn_model_free(m);
            return NULL;
        }
        m->forward = pn_llama_forward_cuda;
    }
#else
    (void)die;
#endif
    return m;
}

/* The F32 fallback loader + forward on a twin. NULL, or a model the caller frees. */
static pn_model *load_f32(const char *path, pn_arch arch)
{
    pn_model *m = calloc(1, sizeof *m);
    pn_gguf_file *g = pn_gguf_open(path);
    if (!m || !g) {
        free(m);
        return NULL;
    }
    m->config.arch = arch;
    m->weights = pn_llama_load_gguf(g, &m->config);
    m->forward = pn_llama_forward_f32;
    pn_gguf_close(g);
    if (!m->weights) {
        free(m);
        return NULL;
    }
    return m;
}

static void free_f32(pn_model *m)
{
    if (m) {
        pn_llama_weights_free(m->weights);
        free(m);
    }
}

int main(void)
{
    char qp[256], lp[256], sp[256], cp[256];
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    snprintf(qp, sizeof qp, "%s/tiny-qwen2.gguf", DIR);
    snprintf(lp, sizeof lp, "%s/tiny-llama.gguf", DIR);
    snprintf(sp, sizeof sp, "%s/model.safetensors", DIR);
    snprintf(cp, sizeof cp, "%s/config.json", DIR);
    printf("test_llama_rope_pairing\n");
    test_table();
    if (write_gguf(qp, "qwen2") != 0 || write_gguf(lp, "llama") != 0 || write_hf(sp, cp) != 0) {
        printf("test_llama_rope_pairing: could not write the twins -- FAIL\n");
        return 1;
    }

    pn_model *q = load_q(qp, PN_ARCH_QWEN2, 0), *l = load_q(lp, PN_ARCH_LLAMA, 0);
    check(q && l && q->config.arch == PN_ARCH_QWEN2 && l->config.arch == PN_ARCH_LLAMA,
          "both twins load on the CPU (qwen2, llama)");
    if (q && l) {
        same("token by token", run_tokens, q, l, N);
        same("batched prefill rows", run_verify, q, l, N);
        same("batched decode", run_decode_batch, q, l, 2);
        same("ragged verify", run_verify_batch, q, l, 2 * N - 3);
    }

    pn_model *qf = load_f32(qp, PN_ARCH_QWEN2), *lf = load_f32(lp, PN_ARCH_LLAMA);
    check(qf && lf, "both twins load on the F32 fallback");
    if (qf && lf)
        same("F32 fallback", run_tokens, qf, lf, N);
    free_f32(qf);
    free_f32(lf);

    pn_load_opts hf = { 0 };
    hf.cpu_only = true;
    hf.config_path = cp;
    pn_model *h = pn_load_ex(sp, &hf);
    check(h && h->config.arch == PN_ARCH_QWEN2, "the qwen2 twin loads as HF safetensors");
    if (h && l)
        same("HF safetensors (qwen2) vs llama GGUF", run_tokens, h, l, N);
    pn_model_free(h);

#ifdef USE_CUDA
    pn_model *qd = load_q(qp, PN_ARCH_QWEN2, 1), *ld = load_q(lp, PN_ARCH_LLAMA, 1);
    int on_die = qd && ld && qd->forward == pn_llama_forward_cuda && ld->forward == pn_llama_forward_cuda;
    check(on_die, "both twins load on the die (the CUDA dense forward)");
    if (on_die) {
        printf("  attention arm: %s\n", pn_llama_cuda_attention_on_die(qd) ? "on die" : "host");
        same("CUDA token by token", run_tokens, qd, ld, N);
        if (l) {   /* and the die agrees with the CPU */
            float *a = calloc(N * VOCAB, sizeof(float)), *b = calloc(N * VOCAB, sizeof(float));
            int ran = a && b && run_tokens(qd, a) == 0 && run_tokens(l, b) == 0;
            double d = ran ? max_diff(a, b, (size_t)N * VOCAB) : NO_RUN;
            printf("  CUDA qwen2 vs CPU llama: max |diff| %.3g\n", d);
            check(ran && d < TOL, "CUDA qwen2 twin = CPU llama twin");
            free(a);
            free(b);
        }
    }
    pn_model_free(qd);
    pn_model_free(ld);
#endif
    pn_model_free(q);
    pn_model_free(l);
    if (g_failed) {
        printf("test_llama_rope_pairing: %d FAILED\n", g_failed);
        return 1;
    }
    printf("test_llama_rope_pairing: all passed\n");
    return 0;
}
