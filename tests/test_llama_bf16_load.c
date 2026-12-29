/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_llama_bf16_load.c
 * @brief  A dense Qwen3 GGUF with BF16 projections loads on the quantized (mmap) llama path:
 *         weights keep their BF16 bytes, the norms and the embedding widen exactly, the tied head
 *         reuses token_embd, and pn_qmv over a BF16 weight equals an fp32 matvec of the widened
 *         values (within float summation order).
 *
 * The F32 loader's struct carries is_quantized == 0 at the offset pn_model_free reads.
 *
 * The file is a one-layer synthetic model written here. The comparison can fail: one widened
 * value changed in the reference must break the matvec check.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "lib/test.h"
#include "../src/core/qweight.h"
#include "../src/formats/gguf.h"
#include "../src/formats/gguf_kv_write.h"
#include "../src/models/llama.h"

#include <stdint.h>
#include <sys/stat.h>

#define DIR "build/test_llama_bf16_load"
#define EMBD 64
#define HEADS 2
#define KV_HEADS 1
#define HD 32
#define FF 96
#define VOCAB 48

static char g_path[256];

static uint16_t bf16_of(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

static float bf16_widen(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* Deterministic values in [-0.5, 0.5) keyed by a tensor index. */
static float value(int tensor, size_t i) {
    uint32_t x = (uint32_t)(tensor * 2654435761u) ^ (uint32_t)(i * 40503u + 17u);
    x ^= x >> 13;
    x *= 0x5bd1e995u;
    x ^= x >> 15;
    return (float)(x & 0xffff) / 65536.0f - 0.5f;
}

typedef struct {
    const char *name;
    uint64_t cols, rows; /* GGUF dims[0], dims[1]; rows 0: a 1-D tensor of cols */
    int bf16;
} spec;

static const spec SPECS[] = {
    { "token_embd.weight", EMBD, VOCAB, 1 },
    { "output_norm.weight", EMBD, 0, 0 },
    { "blk.0.attn_norm.weight", EMBD, 0, 0 },
    { "blk.0.ffn_norm.weight", EMBD, 0, 0 },
    { "blk.0.attn_q.weight", EMBD, HEADS * HD, 1 },
    { "blk.0.attn_k.weight", EMBD, KV_HEADS * HD, 1 },
    { "blk.0.attn_v.weight", EMBD, KV_HEADS * HD, 1 },
    { "blk.0.attn_output.weight", HEADS * HD, EMBD, 1 },
    { "blk.0.attn_q_norm.weight", HD, 0, 0 },
    { "blk.0.attn_k_norm.weight", HD, 0, 0 },
    { "blk.0.ffn_gate.weight", EMBD, FF, 1 },
    { "blk.0.ffn_up.weight", EMBD, FF, 1 },
    { "blk.0.ffn_down.weight", FF, EMBD, 1 },
};
#define N_SPECS (int)(sizeof SPECS / sizeof SPECS[0])

static void *g_data[N_SPECS];

static int write_model(void) {
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    snprintf(g_path, sizeof g_path, "%s/tiny-qwen3-bf16.gguf", DIR);
    ft_gguf_kv_buffer kv = { 0 };
    ft_gguf_kv_add_string(&kv, "general.architecture", "qwen3");
    ft_gguf_kv_add_u32(&kv, "qwen3.embedding_length", EMBD);
    ft_gguf_kv_add_u32(&kv, "qwen3.block_count", 1);
    ft_gguf_kv_add_u32(&kv, "qwen3.attention.head_count", HEADS);
    ft_gguf_kv_add_u32(&kv, "qwen3.attention.head_count_kv", KV_HEADS);
    ft_gguf_kv_add_u32(&kv, "qwen3.attention.key_length", HD);
    ft_gguf_kv_add_u32(&kv, "qwen3.feed_forward_length", FF);
    ft_gguf_kv_add_u32(&kv, "qwen3.context_length", 256);
    ft_gguf_kv_add_f32(&kv, "qwen3.rope.freq_base", 1000000.0f);
    ft_gguf_kv_add_f32(&kv, "qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
    ft_gguf_write_tensor t[N_SPECS];
    memset(t, 0, sizeof t);
    for (int s = 0; s < N_SPECS; s++) {
        size_t n = (size_t)SPECS[s].cols * (SPECS[s].rows ? SPECS[s].rows : 1);
        g_data[s] = malloc(n * (SPECS[s].bf16 ? 2 : 4));
        if (!g_data[s])
            return -1;
        for (size_t i = 0; i < n; i++) {
            float v = SPECS[s].bf16 ? value(s, i) : 1.0f + 0.1f * value(s, i);
            if (SPECS[s].bf16)
                ((uint16_t *)g_data[s])[i] = bf16_of(v);
            else
                ((float *)g_data[s])[i] = v;
        }
        t[s].name = SPECS[s].name;
        t[s].n_dims = SPECS[s].rows ? 2 : 1;
        t[s].dims[0] = SPECS[s].cols;
        t[s].dims[1] = SPECS[s].rows;
        t[s].ggml_type = SPECS[s].bf16 ? GGUF_QUANT_BF16 : GGUF_QUANT_F32;
        t[s].data = g_data[s];
        t[s].byte_count = n * (SPECS[s].bf16 ? 2 : 4);
    }
    int rc = kv.failed || ft_gguf_write_file(g_path, kv.bytes, kv.used, kv.count, t, N_SPECS, 32) !=
                              FT_GGUF_WRITE_OK
                 ? -1
                 : 0;
    ft_gguf_kv_free(&kv);
    return rc;
}

static int spec_index(const char *name) {
    for (int s = 0; s < N_SPECS; s++)
        if (strcmp(SPECS[s].name, name) == 0)
            return s;
    return -1;
}

/* Worst |pn_qmv - fp32 matvec of the widened weight| over rows, relative to the row's |sum|. */
static double qmv_error(const pn_qweight *w, const char *name, int corrupt) {
    int s = spec_index(name);
    const uint16_t *src = g_data[s];
    int rows = (int)SPECS[s].rows, cols = (int)SPECS[s].cols;
    float *vec = malloc((size_t)cols * sizeof(float));
    float *out = malloc((size_t)rows * sizeof(float));
    for (int i = 0; i < cols; i++)
        vec[i] = value(99, (size_t)i);
    pn_qmv(w, vec, out);
    double worst = 0.0;
    for (int r = 0; r < rows; r++) {
        double ref = 0.0, mag = 0.0;
        for (int c = 0; c < cols; c++) {
            float wv = bf16_widen(src[(size_t)r * cols + c]);
            if (corrupt && r == 3 && c == 5)
                wv += 0.25f;
            ref += (double)wv * vec[c];
            mag += fabs((double)wv * vec[c]);
        }
        double e = fabs((double)out[r] - ref) / (mag > 0 ? mag : 1.0);
        if (e > worst)
            worst = e;
    }
    free(vec);
    free(out);
    return worst;
}

static pn_gguf_file *g_gguf;
static pn_llama_qweights *g_qw;
static pn_config g_cfg;

static void test_loads_quantized(void) {
    ASSERT_NOT_NULL(g_qw);
    if (!g_qw)
        return;
    ASSERT_INT_EQ(1, g_qw->is_quantized);
    ASSERT_INT_EQ(VOCAB, g_cfg.n_vocab);
    ASSERT_INT_EQ(HD, pn_head_dim(&g_cfg));
    ASSERT_INT_EQ(GGUF_QUANT_BF16, g_qw->layers[0].wq.type);
    ASSERT_INT_EQ(GGUF_QUANT_BF16, g_qw->layers[0].w_down.type);
    ASSERT_INT_EQ(GGUF_QUANT_BF16, g_qw->output.type); /* tied: token_embd's own bytes */
    ASSERT_INT_EQ(VOCAB, g_qw->output.rows);
    ASSERT_INT_EQ(EMBD * 2, (int)g_qw->layers[0].wq.row_stride);
}

static void test_widened_exactly(void) {
    if (!g_qw)
        return;
    const uint16_t *e = g_data[spec_index("token_embd.weight")];
    int bad = 0;
    float row[EMBD];
    ASSERT_TRUE(g_qw->tok_embd == NULL);   /* rows decoded on lookup: no f32 table */
    for (int t = 0; t < VOCAB; t++) {
        bad += pn_llama_embd_row(g_qw, (uint32_t)t, row) != 0;
        for (int c = 0; c < EMBD; c++)
            bad += row[c] != bf16_widen(e[(size_t)t * EMBD + c]);
    }
    ASSERT_INT_EQ(0, bad);
    const float *n = g_data[spec_index("blk.0.attn_norm.weight")];
    for (int i = 0; i < EMBD; i++)
        bad += g_qw->layers[0].attn_norm[i] != n[i];
    ASSERT_INT_EQ(0, bad);
}

/* The F32 loader's struct reads is_quantized == 0 where pn_model_free looks (a pointer there
 * made it free the F32 weights as quantized ones). */
static void test_f32_struct_tag(void) {
    pn_config cfg = { .arch = PN_ARCH_QWEN3 };
    pn_llama_weights *w = g_gguf ? pn_llama_load_gguf(g_gguf, &cfg) : NULL;
    ASSERT_NOT_NULL(w);
    if (!w)
        return;
    ASSERT_INT_EQ(0, ((pn_llama_qweights *)w)->is_quantized);
    pn_llama_weights_free(w);
}

static void test_qmv_matches(void) {
    if (!g_qw)
        return;
    ASSERT_TRUE(qmv_error(&g_qw->layers[0].wq, "blk.0.attn_q.weight", 0) < 1e-5);
    ASSERT_TRUE(qmv_error(&g_qw->layers[0].w_down, "blk.0.ffn_down.weight", 0) < 1e-5);
    ASSERT_TRUE(qmv_error(&g_qw->output, "token_embd.weight", 0) < 1e-5);
    /* The comparison can fail: one changed reference value breaks it. */
    ASSERT_TRUE(qmv_error(&g_qw->layers[0].w_down, "blk.0.ffn_down.weight", 1) > 1e-3);
}

int main(void) {
    printf("test_llama_bf16_load\n");
    if (write_model() != 0) {
        printf("could not write %s\n", g_path);
        return 1;
    }
    g_gguf = pn_gguf_open(g_path);
    g_cfg.arch = PN_ARCH_QWEN3;
    g_qw = g_gguf ? pn_llama_load_gguf_quantized(g_gguf, &g_cfg) : NULL;
    RUN_TEST(loads_quantized);
    RUN_TEST(widened_exactly);
    RUN_TEST(qmv_matches);
    RUN_TEST(f32_struct_tag);
    pn_llama_qweights_free(g_qw);
    pn_gguf_close(g_gguf);
    for (int s = 0; s < N_SPECS; s++)
        free(g_data[s]);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
