/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_llama_q8_load.c
 * @brief  Q8_0 at load (llama_q8_load.h) on a one-layer synthetic Qwen3 GGUF (BF16 projections, one F32 one, a tied
 *         head): every matrix and the head become Q8_0, each row byte-equal to the reference quantizer of the
 *         widened source row, the mapped bytes untouched, and pn_qmv over the copy within the Q8_0 bound of an fp32
 *         matvec. The bound check can fail: a changed reference value breaks it.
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
#include "../src/models/llama_q8_load.h"
#include "../src/oracle/oracle_ops.h"

#include <stdint.h>
#include <sys/stat.h>

#define DIR "build/test_llama_q8_load"
#define EMBD 64
#define HEADS 2
#define KV_HEADS 1
#define HD 32
#define FF 96
#define VOCAB 48
#define N_MATRICES 8   /* seven projections + the tied head */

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
    int bf16;            /* 1 BF16, 0 F32 */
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
    { "blk.0.ffn_down.weight", FF, EMBD, 0 },   /* F32: the other source type */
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
            float v = SPECS[s].rows ? value(s, i) : 1.0f + 0.1f * value(s, i);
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

/* The widened source row r of a spec. */
static void source_row(int s, int r, float *out) {
    int cols = (int)SPECS[s].cols;
    for (int c = 0; c < cols; c++)
        out[c] = SPECS[s].bf16 ? bf16_widen(((const uint16_t *)g_data[s])[(size_t)r * cols + c])
                               : ((const float *)g_data[s])[(size_t)r * cols + c];
}

/* Rows of w that differ from the reference quantizer of the source row. */
static int rows_differing(const pn_qweight *w, const char *name) {
    int s = spec_index(name), cols = (int)SPECS[s].cols, bad = 0;
    float *row = malloc((size_t)cols * sizeof(float));
    uint8_t *ref = malloc((size_t)cols / 32 * 34);
    for (int r = 0; r < (int)SPECS[s].rows; r++) {
        source_row(s, r, row);
        pn_oracle_quantize_q8_0(cols, row, ref);
        bad += memcmp(ref, (const uint8_t *)w->data + (size_t)r * w->row_stride, (size_t)cols / 32 * 34) != 0;
    }
    free(row);
    free(ref);
    return bad;
}

/* Worst |pn_qmv - fp32 matvec of the source| over rows, over the Q8_0 bound sum_i |x_i| * amax_block(i) / 254
 * (round to nearest: each weight is off by at most half a step d = amax / 127). */
static double qmv_over_bound(const pn_qweight *w, const char *name, int corrupt) {
    int s = spec_index(name), rows = (int)SPECS[s].rows, cols = (int)SPECS[s].cols;
    float *vec = malloc((size_t)cols * sizeof(float)), *out = malloc((size_t)rows * sizeof(float));
    float *row = malloc((size_t)cols * sizeof(float));
    for (int i = 0; i < cols; i++)
        vec[i] = value(99, (size_t)i);
    pn_qmv(w, vec, out);
    double worst = 0.0;
    for (int r = 0; r < rows; r++) {
        source_row(s, r, row);
        double ref = corrupt && r == 3 ? 0.5 * vec[0] : 0.0, bound = 1e-6;   /* weight 0 off by 0.5; vec[0] ~ -0.40 */
        for (int b = 0; b < cols; b += 32) {
            double amax = 0.0;
            for (int c = b; c < b + 32; c++)
                amax = fabs((double)row[c]) > amax ? fabs((double)row[c]) : amax;
            for (int c = b; c < b + 32; c++) {
                ref += (double)row[c] * vec[c];
                bound += fabs((double)vec[c]) * amax / 254.0;
            }
        }
        double e = fabs((double)out[r] - ref) / bound;
        worst = e > worst ? e : worst;
    }
    free(vec);
    free(out);
    free(row);
    return worst;
}

static pn_gguf_file *g_gguf;
static pn_llama_qweights *g_qw;
static pn_config g_cfg;
static int g_converted;

typedef struct {
    const char *name;
    pn_qweight *w;
} named;

static int matrices(named *m) {
    pn_llama_qlayer *l = &g_qw->layers[0];
    named all[N_MATRICES] = {
        { "token_embd.weight", &g_qw->output },        { "blk.0.attn_q.weight", &l->wq },
        { "blk.0.attn_k.weight", &l->wk },             { "blk.0.attn_v.weight", &l->wv },
        { "blk.0.attn_output.weight", &l->wo },        { "blk.0.ffn_gate.weight", &l->w_gate },
        { "blk.0.ffn_up.weight", &l->w_up },           { "blk.0.ffn_down.weight", &l->w_down },
    };
    memcpy(m, all, sizeof all);
    return N_MATRICES;
}

static void test_all_converted(void) {
    ASSERT_NOT_NULL(g_qw);
    if (!g_qw)
        return;
    ASSERT_INT_EQ(N_MATRICES, g_converted);
    named m[N_MATRICES];
    for (int i = 0, n = matrices(m); i < n; i++) {
        ASSERT_INT_EQ(GGUF_QUANT_Q8_0, m[i].w->type);
        ASSERT_INT_EQ(m[i].w->cols / 32 * 34, (int)m[i].w->row_stride);
    }
    ASSERT_INT_EQ(N_MATRICES, g_qw->n_owned);
}

static void test_rows_are_reference(void) {
    if (!g_qw)
        return;
    named m[N_MATRICES];
    int bad = 0;
    for (int i = 0, n = matrices(m); i < n; i++)
        bad += rows_differing(m[i].w, m[i].name);
    ASSERT_INT_EQ(0, bad);
}

static void test_mapping_untouched(void) {
    if (!g_gguf)
        return;
    int bad = 0;
    for (int s = 0; s < N_SPECS; s++) {
        size_t n = (size_t)SPECS[s].cols * (SPECS[s].rows ? SPECS[s].rows : 1) * (SPECS[s].bf16 ? 2 : 4);
        const void *mapped = pn_gguf_tensor_data(g_gguf, SPECS[s].name);
        bad += !mapped || memcmp(mapped, g_data[s], n) != 0;
    }
    ASSERT_INT_EQ(0, bad);
}

static void test_qmv_within_bound(void) {
    if (!g_qw)
        return;
    named m[N_MATRICES];
    for (int i = 0, n = matrices(m); i < n; i++)
        ASSERT_TRUE(qmv_over_bound(m[i].w, m[i].name, 0) <= 1.0);
    /* The bound can fail: one changed reference value breaks it. */
    ASSERT_TRUE(qmv_over_bound(&g_qw->layers[0].w_down, "blk.0.ffn_down.weight", 1) > 1.0);
}

static void test_q8_input_kept(void) {
    if (!g_qw)
        return;
    ASSERT_INT_EQ(0, pn_llama_qweights_to_q8(g_qw));   /* already Q8_0: nothing more to do */
    ASSERT_INT_EQ(N_MATRICES, g_qw->n_owned);
}

int main(void) {
    printf("test_llama_q8_load\n");
    if (write_model() != 0) {
        printf("could not write %s\n", g_path);
        return 1;
    }
    g_gguf = pn_gguf_open(g_path);
    g_cfg.arch = PN_ARCH_QWEN3;
    g_qw = g_gguf ? pn_llama_load_gguf_quantized(g_gguf, &g_cfg) : NULL;
    g_converted = g_qw ? pn_llama_qweights_to_q8(g_qw) : -1;
    RUN_TEST(all_converted);
    RUN_TEST(rows_are_reference);
    RUN_TEST(mapping_untouched);
    RUN_TEST(qmv_within_bound);
    RUN_TEST(q8_input_kept);
    pn_llama_qweights_free(g_qw);
    pn_gguf_close(g_gguf);
    for (int s = 0; s < N_SPECS; s++)
        free(g_data[s]);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
