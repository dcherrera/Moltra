/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_acestep_te.c
 * @brief  The ACE-Step text encoder on a tiny BF16 `qwen3` GGUF (2 layers, GQA 4/2 x 16, tied embeddings) against a
 *         plain double-precision causal Qwen3 reference: every position's state after the last layer and the final
 *         RMSNorm; the tokenizer's inline specials, the appended <|endoftext|> and the truncation that keeps it; the
 *         loader's refusals.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "tt/convert/ft_gguf_write.h"

#include "../src/formats/gguf_kv_write.h"
#include "../src/core/engine_pool.h"
#include "../src/models/acestep_te.h"
#include "../src/models/llama.h"

#define H 64
#define FF 128
#define NH 4
#define NKV 2
#define HD 16
#define NL 2
#define VOCAB 40
#define EOT 39
#define MAXT 40

static int failures;
#define CHECK(cond, ...)                                                                                     \
    do {                                                                                                     \
        if (!(cond)) {                                                                                       \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                      \
            printf(__VA_ARGS__);                                                                             \
            printf("\n");                                                                                    \
            failures++;                                                                                      \
        }                                                                                                    \
    } while (0)

static unsigned seed = 3u;
static float rnd(float scale)
{
    seed = seed * 1664525u + 1013904223u;
    return ((float)((seed >> 8) & 0xffff) / 32768.0f - 1.0f) * scale;
}

typedef struct {
    char name[MAXT][64];
    uint16_t *raw[MAXT];
    double *val[MAXT];
    ft_gguf_write_tensor t[MAXT];
    int n;
} model_t;
static model_t M;

/* A BF16 [rows][cols] (cols 0: a vector of rows) tensor. */
static void add(const char *name, int rows, int cols, float offset, float scale)
{
    const int n = rows * (cols ? cols : 1), i = M.n++;
    snprintf(M.name[i], sizeof(M.name[i]), "%s", name);
    M.raw[i] = malloc(sizeof(uint16_t) * n);
    M.val[i] = malloc(sizeof(double) * n);
    for (int k = 0; k < n; k++) {
        float f = offset + rnd(scale);
        uint32_t u;
        memcpy(&u, &f, 4);
        u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
        memcpy(&f, &u, 4);
        M.raw[i][k] = (uint16_t)(u >> 16);
        M.val[i][k] = f;
    }
    M.t[i] = (ft_gguf_write_tensor){ M.name[i], cols ? 2u : 1u, { (uint64_t)(cols ? cols : rows), cols ? (uint64_t)rows : 0, 0, 0 },
                                     30, M.raw[i], (uint64_t)n * 2, NULL, NULL };
}

static const double *V(const char *fmt, int l)
{
    char name[64];
    snprintf(name, sizeof(name), fmt, l);
    for (int i = 0; i < M.n; i++)
        if (strcmp(M.name[i], name) == 0)
            return M.val[i];
    printf("no tensor %s\n", name);
    exit(2);
}

static int write_model(const char *path, const char *arch)
{
    static const char *const toks[VOCAB] = { "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n",
                                             "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "0", "1",
                                             "2", "3", "4", "5", "6", "7", "8", "9", ".", ",", "<|im_end|>",
                                             "<|endoftext|>" };
    ft_gguf_kv_buffer kv = { 0 };
    ft_gguf_kv_add_string(&kv, "general.architecture", arch);
    ft_gguf_kv_add_u32(&kv, "qwen3.block_count", NL);
    ft_gguf_kv_add_u32(&kv, "qwen3.embedding_length", H);
    ft_gguf_kv_add_u32(&kv, "qwen3.feed_forward_length", FF);
    ft_gguf_kv_add_u32(&kv, "qwen3.attention.head_count", NH);
    ft_gguf_kv_add_u32(&kv, "qwen3.attention.head_count_kv", NKV);
    ft_gguf_kv_add_u32(&kv, "qwen3.attention.key_length", HD);
    ft_gguf_kv_add_u32(&kv, "qwen3.attention.value_length", HD);
    ft_gguf_kv_add_u32(&kv, "qwen3.context_length", 32768);
    ft_gguf_kv_add_f32(&kv, "qwen3.rope.freq_base", 1000000.0f);
    ft_gguf_kv_add_f32(&kv, "qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
    ft_gguf_kv_add_string(&kv, "tokenizer.ggml.model", "gpt2");
    ft_gguf_kv_add_string(&kv, "tokenizer.ggml.pre", "qwen2");
    pn_gguf_kv_add_arr_str(&kv, "tokenizer.ggml.tokens", toks, VOCAB);
    pn_gguf_kv_add_arr_str(&kv, "tokenizer.ggml.merges", toks, 0);
    ft_gguf_kv_add_u32(&kv, "tokenizer.ggml.eos_token_id", EOT);
    int rc = kv.failed ? -1 : ft_gguf_write_file(path, kv.bytes, kv.used, kv.count, M.t, (uint32_t)M.n, 32);
    ft_gguf_kv_free(&kv);
    return rc;
}

static void build_model(void)
{
    char n[64];
    add("token_embd.weight", VOCAB, H, 0, 1.0f);
    add("output_norm.weight", H, 0, 1, 0.3f);
    for (int l = 0; l < NL; l++) {
#define L(sfx, r, c, off, sc) snprintf(n, sizeof(n), "blk.%d." sfx, l), add(n, r, c, off, sc)
        L("attn_norm.weight", H, 0, 1, 0.2f);
        L("attn_q.weight", NH * HD, H, 0, 0.2f);
        L("attn_k.weight", NKV * HD, H, 0, 0.2f);
        L("attn_v.weight", NKV * HD, H, 0, 0.2f);
        L("attn_output.weight", H, NH * HD, 0, 0.2f);
        L("attn_q_norm.weight", HD, 0, 1, 0.3f);
        L("attn_k_norm.weight", HD, 0, 1, 0.3f);
        L("ffn_norm.weight", H, 0, 1, 0.2f);
        L("ffn_gate.weight", FF, H, 0, 0.2f);
        L("ffn_up.weight", FF, H, 0, 0.2f);
        L("ffn_down.weight", H, FF, 0, 0.2f);
#undef L
    }
}

#include "acestep_ref_ops.inc"

/* Causal Qwen3 (pre-norm, q/k norm, NEOX RoPE theta 1e6, SwiGLU), final RMSNorm, every row. */
static void ref_encode(const uint32_t *ids, int rows, double *h)
{
    const double *emb = V("token_embd.weight", 0);
    double n[16 * H], q[16 * NH * HD], k[16 * NKV * HD], v[16 * NKV * HD], att[16 * NH * HD], o[16 * H];
    double g[16 * FF], u[16 * FF];
    for (int r = 0; r < rows; r++)
        memcpy(h + r * H, emb + ids[r] * H, sizeof(double) * H);
    for (int l = 0; l < NL; l++) {
        memcpy(n, h, sizeof(double) * rows * H);
        ref_rms(n, rows, H, V("blk.%d.attn_norm.weight", l));
        ref_linear(n, rows, H, V("blk.%d.attn_q.weight", l), NULL, NH * HD, q);
        ref_linear(n, rows, H, V("blk.%d.attn_k.weight", l), NULL, NKV * HD, k);
        ref_linear(n, rows, H, V("blk.%d.attn_v.weight", l), NULL, NKV * HD, v);
        ref_heads(q, rows, NH, V("blk.%d.attn_q_norm.weight", l), 1);
        ref_heads(k, rows, NKV, V("blk.%d.attn_k_norm.weight", l), 1);
        for (int i = 0; i < rows; i++)  /* causal: row i sees rows 0..i */
            ref_attn(q + i * NH * HD, 1, k, v, i + 1, -1, att + i * NH * HD);
        ref_linear(att, rows, NH * HD, V("blk.%d.attn_output.weight", l), NULL, H, o);
        for (int i = 0; i < rows * H; i++)
            h[i] += o[i];
        memcpy(n, h, sizeof(double) * rows * H);
        ref_rms(n, rows, H, V("blk.%d.ffn_norm.weight", l));
        ref_linear(n, rows, H, V("blk.%d.ffn_gate.weight", l), NULL, FF, g);
        ref_linear(n, rows, H, V("blk.%d.ffn_up.weight", l), NULL, FF, u);
        for (int i = 0; i < rows * FF; i++)
            g[i] = silu(g[i]) * u[i];
        ref_linear(g, rows, FF, V("blk.%d.ffn_down.weight", l), NULL, H, o);
        for (int i = 0; i < rows * H; i++)
            h[i] += o[i];
    }
    ref_rms(h, rows, H, V("output_norm.weight", 0));
}

int main(void)
{
    const char *dir = "build/test_acestep_te";
    mkdir("build", 0755);
    mkdir(dir, 0755);
    build_model();
    char path[256];
    snprintf(path, sizeof(path), "%s/tiny.gguf", dir);
    CHECK(write_model(path, "qwen3") == 0, "write");
    pn_gguf_file *f = pn_gguf_open(path);
    const int users0 = pn_engine_pool_users();
    pn_ace_te te;
    CHECK(f && pn_ace_te_load(&te, f, 12, PN_LLAMA_VIEW_F32) == 0, "load");
#ifdef USE_THREADS
    CHECK(pn_engine_pool_users() == users0 + 1, "the encoder does not hold the shared pool (%d users)",
          pn_engine_pool_users());
#endif
    pn_ace_te bf;  /* the same file with its matrices kept BF16 */
    CHECK(f && pn_ace_te_load(&bf, f, 12, PN_LLAMA_VIEW_BF16) == 0, "load (bf16)");
    const pn_gguf_tensor_info *qt = bf.model ? pn_gguf_find_tensor(((pn_llama_qweights *)bf.model->weights)->gguf,
                                                                     "blk.0.attn_q.weight") : NULL;
    CHECK(qt && qt->type == GGUF_QUANT_BF16, "the bf16 view widened its matrices");
    if (f)
        pn_gguf_close(f);  /* the encoder keeps its own copies */
    if (failures) {
        printf("test_acestep_te: the tiny model does not load\n");
        return 1;
    }
    uint32_t *ids = NULL;
    int n = 0;
    CHECK(pn_ace_te_tokenize(&te, "ab<|endoftext|>c<|im_end|>", 12, &ids, &n) == 0 && n == 6 && ids[0] == 0 &&
              ids[1] == 1 && ids[2] == EOT && ids[3] == 2 && ids[4] == 38 && ids[5] == EOT,
          "tokenize: n %d", n);
    free(ids);
    CHECK(pn_ace_te_tokenize(&te, "abcdefghij", 4, &ids, &n) == 0 && n == 4 && ids[2] == 2 && ids[3] == EOT,
          "truncation keeps the end id: n %d", n);
    free(ids);

    CHECK(pn_ace_te_tokenize(&te, "hello.world,9", 12, &ids, &n) == 0, "tokenize");
    float out[16 * H];
    double want[16 * H];
    CHECK(pn_ace_te_encode(&te, ids, n, out) == 0, "encode");
    ref_encode(ids, n, want);
    double err = 0, mag = 0;
    for (int i = 0; i < n * H; i++) {
        err = fmax(err, fabs(out[i] - want[i]));
        mag = fmax(mag, fabs(want[i]));
    }
    CHECK(err <= 1e-4 * fmax(1.0, mag), "encode: max error %.3g (magnitude %.3g, %d rows)", err, mag, n);
    CHECK(pn_ace_te_encode(&te, ids, 13, out) == -1, "more ids than max_tokens accepted");
    float ob[16 * H];
    double eb = 0;
    CHECK(pn_ace_te_encode(&bf, ids, n, ob) == 0, "encode (bf16)");
    for (int i = 0; i < n * H; i++)
        eb = fmax(eb, fabs(ob[i] - out[i]));
    CHECK(eb <= 1e-6 * fmax(1.0, mag), "bf16 matrices vs f32: %.3g", eb);
    printf("test_acestep_te: bf16 view vs f32 max diff %.3g\n", eb);
    pn_ace_te_free(&bf);
    free(ids);
    pn_ace_te_free(&te);
    CHECK(pn_engine_pool_users() == users0, "the shared pool was not given back (%d users)", pn_engine_pool_users());

    snprintf(path, sizeof(path), "%s/wrong_arch.gguf", dir);
    CHECK(write_model(path, "llama") == 0, "write");
    f = pn_gguf_open(path);
    CHECK(f && pn_ace_te_load(&te, f, 12, PN_LLAMA_VIEW_F32) == -1, "wrong architecture accepted");
    if (f)
        pn_gguf_close(f);
    if (failures) {
        printf("test_acestep_te: %d FAILED\n", failures);
        return 1;
    }
    printf("test_acestep_te: all passed\n");
    return 0;
}
