/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_qwen3_asr_decoder.c
 * @brief  The CPU pn_asr_decoder on a tiny dense model it writes (F32, output_norm = 1): prefill and step logits
 *         equal the LM head applied to the hidden_out they return, and that hidden state is RMS-normed; reset
 *         replays bit-identically; an embedding-override row equals the token it copies, and a row unlike every
 *         token changes the answer on the batched, per-token and all-F32 forwards alike; a Qwen3 model on the
 *         all-F32 forward is refused; state->hidden_out is cleared. BF16 layer matrices take the batched prefill.
 *         verify's batched rows give each row's greedy token as stepping does, move pos by n, and a rewind to a kept
 *         row steps as if the rest never ran. A speech-recognition model's KV ring holds one piece, not the session
 *         default.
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

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/formats/gguf_kv_write.h"
#include "../src/models/llama.h"
#include "../src/models/qwen3_asr.h"
#include "../src/models/qwen3_asr_load.h"
#include "tt/convert/ft_gguf_write.h"

#define DIR "build/test_qwen3_asr_decoder"
#define D 32
#define FF 64
#define V 8
#define L 2

static int failures;

#define CHECK(cond)                                                                                              \
    do {                                                                                                         \
        if (!(cond)) {                                                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                      \
            failures++;                                                                                          \
        }                                                                                                        \
    } while (0)

static float *noise(size_t n, unsigned seed, float scale)
{
    float *v = malloc(n * sizeof(float));
    for (size_t i = 0; v && i < n; i++) {
        seed = seed * 1103515245u + 12345u;
        v[i] = scale * ((float)((seed >> 8) & 0xffff) / 32768.0f - 1.0f);
    }
    return v;
}

static float *ones(size_t n)
{
    float *v = malloc(n * sizeof(float));
    for (size_t i = 0; v && i < n; i++)
        v[i] = 1.0f;
    return v;
}

/* The top half of each fp32 (the converter's BF16, truncated), in place: n floats become n uint16 at the front. */
static float *to_bf16(float *v, size_t n)
{
    uint16_t *h = (uint16_t *)v;
    for (size_t i = 0; v && i < n; i++) {
        uint32_t u;
        memcpy(&u, &v[i], sizeof(u));
        h[i] = (uint16_t)(u >> 16);
    }
    return v;
}

/* A two-layer llama-style model, an 8-token vocab; token_embd = noise(seed 1), output = noise(seed 2), both F32;
 * the layer matrices F32, or BF16 when bf16 (the type the converted checkpoint ships in). */
static int write_tiny(const char *path, int bf16)
{
    static const char *const tok[V] = { "a", "b", "c", "d", " ", "<|endoftext|>", "x", "y" };
    int32_t type[V] = { 1, 1, 1, 1, 1, 3, 1, 1 };
    ft_gguf_kv_buffer kv = { 0 };
    ft_gguf_kv_add_string(&kv, "general.architecture", "llama");
    ft_gguf_kv_add_u32(&kv, "llama.vocab_size", V);
    ft_gguf_kv_add_u32(&kv, "llama.embedding_length", D);
    ft_gguf_kv_add_u32(&kv, "llama.attention.head_count", 4);
    ft_gguf_kv_add_u32(&kv, "llama.attention.head_count_kv", 4);
    ft_gguf_kv_add_u32(&kv, "llama.block_count", L);
    ft_gguf_kv_add_u32(&kv, "llama.feed_forward_length", FF);
    ft_gguf_kv_add_u32(&kv, "llama.context_length", 64);
    ft_gguf_kv_add_f32(&kv, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    ft_gguf_kv_add_string(&kv, "tokenizer.ggml.model", "gpt2");
    pn_gguf_kv_add_arr_str(&kv, "tokenizer.ggml.tokens", tok, V);
    pn_gguf_kv_add_arr(&kv, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, type, V);
    pn_gguf_kv_add_arr_str(&kv, "tokenizer.ggml.merges", tok, 0);
    ft_gguf_kv_add_u32(&kv, "tokenizer.ggml.eos_token_id", 5);
    ft_gguf_write_tensor t[3 + 9 * L];
    float *bufs[3 + 9 * L];
    char names[9 * L][48];
    int n = 0;
#define TENSOR_T(nm, a, b, data, half)                                                                           \
    do {                                                                                                         \
        bufs[n] = (data);                                                                                        \
        t[n] = (ft_gguf_write_tensor){ (nm), (b) > 1 ? 2u : 1u, { (a), (b), 1, 1 }, (half) ? 30u : 0u, bufs[n], \
                                       (uint64_t)(a) * (b) * ((half) ? 2 : 4), NULL, NULL };                     \
        n++;                                                                                                     \
    } while (0)
#define TENSOR(nm, a, b, data) TENSOR_T(nm, a, b, data, 0)   /* F32 */
    TENSOR("token_embd.weight", D, V, noise((size_t)D * V, 1, 0.5f));
    TENSOR("output_norm.weight", D, 1, ones(D));
    TENSOR("output.weight", D, V, noise((size_t)D * V, 2, 0.5f));
    static const char *const per[9] = { "attn_norm", "attn_q", "attn_k", "attn_v", "attn_output",
                                        "ffn_norm", "ffn_gate", "ffn_up", "ffn_down" };
    for (int l = 0; l < L; l++) {
        for (int k = 0; k < 9; k++) {
            char *nm = names[l * 9 + k];
            snprintf(nm, 48, "blk.%d.%s.weight", l, per[k]);
            uint64_t a = k == 8 ? FF : D, b = k == 0 || k == 5 ? 1 : k >= 6 && k <= 7 ? FF : D;
            if (k == 0 || k == 5) {
                TENSOR(nm, a, b, ones(D));
            } else {
                float *w = noise((size_t)(a * b), (unsigned)(10 + l * 9 + k), 0.2f);
                TENSOR_T(nm, a, b, bf16 ? to_bf16(w, (size_t)(a * b)) : w, bf16);
            }
        }
    }
    int rc = ft_gguf_write_file(path, kv.bytes, kv.used, kv.count, t, (uint32_t)n, 32);
    for (int i = 0; i < n; i++)
        free(bufs[i]);
    ft_gguf_kv_free(&kv);
    return rc == FT_GGUF_WRITE_OK ? 0 : -1;
}

static float *g_head;   /* output.weight [V][D] */
static int g_forward_calls;

/* pn_llama_forward under another address: the batched prefill takes only pn_llama_forward, so this one forces the
 * per-token path. */
static tm_tensor *counting_forward(pn_model *m, uint32_t token, pn_state *st)
{
    g_forward_calls++;
    return pn_llama_forward(m, token, st);
}

/* logits == head . hidden, and hidden has unit RMS (output_norm is all ones). */
static int head_of_hidden(const float *logits, const float *hidden)
{
    double ss = 0;
    for (int c = 0; c < D; c++)
        ss += (double)hidden[c] * hidden[c];
    if (fabs(sqrt(ss / D) - 1.0) > 1e-3)
        return 0;
    for (int v = 0; v < V; v++) {
        double dot = 0;
        for (int c = 0; c < D; c++)
            dot += (double)g_head[(size_t)v * D + c] * hidden[c];
        if (fabs(dot - logits[v]) > 1e-4)
            return 0;
    }
    return 1;
}

static float max_diff(const float *a, const float *b, int n)
{
    float m = 0;
    for (int i = 0; i < n; i++)
        m = fmaxf(m, fabsf(a[i] - b[i]));
    return m;
}

int main(void)
{
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    const char *path = DIR "/tiny.gguf";
    g_head = noise((size_t)D * V, 2, 0.5f);
    float *embd = noise((size_t)D * V, 1, 0.5f);
    CHECK(g_head && embd && write_tiny(path, 0) == 0);
    char err[256];
    pn_open_opts o = { "cpu", 1, NULL, NULL, NULL, 0 };
    pn_model *m = pn_open(path, &o, err, sizeof(err));
    pn_state *st = m ? pn_state_new(m) : NULL;
    pn_asr_decoder dec;
    CHECK(st && pn_asr_decoder_cpu(&dec, m, st) == 0);
    if (!st)
        return 1;
    CHECK(dec.n_vocab == V && dec.d_model == D);
    pn_state *probe = pn_state_new(m);   /* the batched prefill takes this model, so both paths are covered */
    const uint32_t one = 1;
    tm_tensor *batched = probe ? pn_llama_prefill(m, &one, NULL, 1, probe) : NULL;
    CHECK(batched != NULL);
    tm_free(batched);
    pn_state_free(probe);

    const uint32_t toks[3] = { 1, 2, 3 };
    float l1[V], h1[D], l2[V], h2[D], again[V], over[V], h_over[D], slow[V], h_slow[D];
    memset(h1, 0, sizeof(h1));
    CHECK(dec.reset(dec.ctx) == 0 && dec.prefill(dec.ctx, toks, NULL, NULL, 3, l1, h1) == 0);
    CHECK(head_of_hidden(l1, h1));
    CHECK(st->hidden_out == NULL);
    CHECK(dec.step(dec.ctx, 4, l2, h2) == 0 && head_of_hidden(l2, h2));
    CHECK(dec.step(dec.ctx, 6, l2, NULL) == 0 && st->hidden_out == NULL);

    CHECK(dec.reset(dec.ctx) == 0 && dec.prefill(dec.ctx, toks, NULL, NULL, 3, again, NULL) == 0);
    CHECK(memcmp(again, l1, sizeof(l1)) == 0);

    /* Row 1 from embd (token 2's table row), packed as the only flagged row. */
    const uint32_t holes[3] = { 1, 0, 3 };
    const unsigned char use[3] = { 0, 1, 0 };
    CHECK(dec.reset(dec.ctx) == 0 && dec.prefill(dec.ctx, holes, embd + (size_t)2 * D, use, 3, over, h_over) == 0);
    CHECK(max_diff(over, l1, V) < 1e-5f && max_diff(h_over, h1, D) < 1e-5f);

    pn_forward_fn fast = m->forward;
    m->forward = counting_forward;
    CHECK(dec.reset(dec.ctx) == 0 && dec.prefill(dec.ctx, holes, embd + (size_t)2 * D, use, 3, slow, h_slow) == 0);
    CHECK(g_forward_calls == 3);
    CHECK(head_of_hidden(slow, h_slow) && max_diff(slow, l1, V) < 1e-4f);
    m->forward = fast;

    /* A row unlike every token's: a dropped override would give the placeholder token's answer instead. */
    float *fresh = noise(D, 99, 0.5f), lx[V], hx[D], lx_slow[V], lx32[V], hx32[D], lt[V];
    CHECK(fresh != NULL);
    CHECK(dec.reset(dec.ctx) == 0 && dec.prefill(dec.ctx, holes, fresh, use, 3, lx, hx) == 0 && head_of_hidden(lx, hx));
    for (uint32_t t = 0; t < V; t++) {
        const uint32_t row[3] = { 1, t, 3 };
        CHECK(dec.reset(dec.ctx) == 0 && dec.prefill(dec.ctx, row, NULL, NULL, 3, lt, NULL) == 0);
        CHECK(max_diff(lx, lt, V) > 1e-3f);
    }
    m->forward = counting_forward;
    CHECK(dec.reset(dec.ctx) == 0 && dec.prefill(dec.ctx, holes, fresh, use, 3, lx_slow, NULL) == 0);
    CHECK(max_diff(lx_slow, lx, V) < 1e-4f);
    m->forward = fast;

    /* The all-F32 forward (the path a weight type off the quantized list takes) on the same file. */
    pn_gguf_file *g = pn_gguf_open(path);
    pn_config cfg32 = m->config;
    pn_llama_weights *w32 = g ? pn_llama_load_gguf(g, &cfg32) : NULL;
    CHECK(w32 != NULL);
    if (w32) {
        void *qw = m->weights;
        m->weights = w32;
        m->forward = pn_llama_forward_f32;
        CHECK(dec.reset(dec.ctx) == 0 && dec.prefill(dec.ctx, holes, fresh, use, 3, lx32, hx32) == 0);
        CHECK(head_of_hidden(lx32, hx32) && max_diff(lx32, lx, V) < 1e-4f);
        pn_asr_decoder refused;
        m->config.arch = PN_ARCH_QWEN3;   /* no q/k norm on this path: a Qwen3 decoder is refused, not run wrong */
        CHECK(pn_asr_decoder_cpu(&refused, m, st) == -1);
        m->config.arch = PN_ARCH_LLAMA;
        m->weights = qw;
        m->forward = fast;
        pn_llama_weights_free(w32);
    }
    if (g)
        pn_gguf_close(g);
    free(fresh);

    /* BF16 layer matrices: the batched prefill takes them (one pass, not a forward per row) and agrees with the
     * per-token path. */
    const char *path16 = DIR "/tiny_bf16.gguf";
    CHECK(write_tiny(path16, 1) == 0);
    pn_model *m16 = pn_open(path16, &o, err, sizeof(err));
    pn_state *st16 = m16 ? pn_state_new(m16) : NULL;
    pn_asr_decoder dec16;
    CHECK(st16 && pn_asr_decoder_cpu(&dec16, m16, st16) == 0);
    if (st16) {
        CHECK(((pn_llama_qweights *)m16->weights)->layers[0].wq.type == GGUF_QUANT_BF16);
        float l16[V], l16_slow[V];
        tm_tensor *b16 = pn_llama_prefill(m16, toks, NULL, 3, st16);
        CHECK(b16 != NULL);
        if (b16)
            memcpy(l16, b16->data, sizeof(l16));
        tm_free(b16);
        pn_forward_fn fast16 = m16->forward;
        m16->forward = counting_forward;
        g_forward_calls = 0;
        CHECK(dec16.reset(dec16.ctx) == 0 && dec16.prefill(dec16.ctx, toks, NULL, NULL, 3, l16_slow, NULL) == 0);
        CHECK(g_forward_calls == 3);
        m16->forward = fast16;
        CHECK(b16 && max_diff(l16, l16_slow, V) < 1e-4f);
        pn_asr_decoder_close(&dec16);
    }
    pn_state_free(st16);
    pn_model_free(m16);

    /* verify: n rows in one batched pass, each row's greedy token equal to stepping the rows one by one; state->pos
     * moves n; a rewind to a kept row then steps as if the rejected rows had never run. */
    const uint32_t draft[5] = { 4, 6, 5, 2, 7 };
    int am[5], want[5];
    float ls[V], lw[V], lr[V];
    CHECK(dec.verify != NULL);
    CHECK(dec.reset(dec.ctx) == 0 && dec.prefill(dec.ctx, toks, NULL, NULL, 3, ls, NULL) == 0);
    for (int i = 0; i < 5; i++) {
        CHECK(dec.step(dec.ctx, draft[i], ls, NULL) == 0);
        want[i] = 0;
        for (int v = 1; v < V; v++)
            want[i] = ls[v] > ls[want[i]] ? v : want[i];
    }
    CHECK(dec.reset(dec.ctx) == 0 && dec.prefill(dec.ctx, toks, NULL, NULL, 3, ls, NULL) == 0);
    CHECK(dec.verify(dec.ctx, draft, NULL, NULL, 5, 0, NULL, 0, am) == 0 && st->pos == 8);
    CHECK(memcmp(am, want, sizeof(am)) == 0);

    st->pos = 5;   /* keep rows 4, 6; reject 5, 2, 7 */
    CHECK(dec.step(dec.ctx, 1, lr, NULL) == 0);
    CHECK(dec.reset(dec.ctx) == 0 && dec.prefill(dec.ctx, toks, NULL, NULL, 3, ls, NULL) == 0 &&
          dec.step(dec.ctx, 4, ls, NULL) == 0 && dec.step(dec.ctx, 6, ls, NULL) == 0 &&
          dec.step(dec.ctx, 1, lw, NULL) == 0);
    CHECK(max_diff(lr, lw, V) < 1e-5f);

    /* The prefill's own pass checks a draft: prompt rows (one an embedding row) and the draft in ONE verify from the
     * last prompt row on = the plain prefill's greedy token, then each stepped row's. */
    {
        float *row = noise(D, 7, 0.5f), lp[V];
        uint32_t all[8] = { holes[0], holes[1], holes[2] };
        unsigned char use8[8] = { 0 };
        memcpy(use8, use, 3);
        memcpy(all + 3, draft, 5 * sizeof(uint32_t));
        int g[6], w6[6];
        CHECK(dec.reset(dec.ctx) == 0 && dec.prefill(dec.ctx, holes, row, use, 3, lp, NULL) == 0);
        w6[0] = 0;
        for (int v = 1; v < V; v++)
            w6[0] = lp[v] > lp[w6[0]] ? v : w6[0];
        for (int i = 0; i < 5; i++) {
            CHECK(dec.step(dec.ctx, draft[i], lp, NULL) == 0);
            w6[1 + i] = 0;
            for (int v = 1; v < V; v++)
                w6[1 + i] = lp[v] > lp[w6[1 + i]] ? v : w6[1 + i];
        }
        CHECK(dec.reset(dec.ctx) == 0 && dec.verify(dec.ctx, all, row, use8, 8, 2, NULL, 0, g) == 0 && st->pos == 8);
        CHECK(memcmp(g, w6, sizeof(g)) == 0);
        free(row);
    }

    /* The KV ring of a speech-recognition model holds the longest piece, far below the 40k session default, and
     * an operator's smaller cap stays. */
    pn_asr_hparams hp = { 0 };
    hp.sample_rate = 16000;
    hp.hop = 160;
    pn_config c = { 0 };
    c.n_ctx = 65536;
    c.ctx_cap = pn_asr_ring_cap(0, &hp);
    int ring = pn_dense_session_max_seq(&c);
    CHECK(ring >= pn_asr_encoder_tokens(1210 * 100) + 1024 && ring <= 20000);
    c.ctx_cap = pn_asr_ring_cap(4096, &hp);
    CHECK(pn_dense_session_max_seq(&c) == 4096);

    /* Passes follow the ring: the default holds the reference's 1200 s, a ring made for 300 s holds 300 s, and each
     * pass is the longest whole-second piece whose rows (cut slack 10 s, prompt 256, new tokens 1024) fit. */
    CHECK(pn_asr_pass_seconds(pn_asr_ring_cap(0, &hp), &hp) == 1200.0);
    int ring300 = pn_asr_encoder_tokens(310 * 100 + 1) + 256 + 1024;
    CHECK(pn_asr_pass_seconds(ring300, &hp) == 300.0);
    int rings[] = { 2000, 4096, ring300, 9000 };
    for (int i = 0; i < 4; i++) {
        double s = pn_asr_pass_seconds(rings[i], &hp);
        int fits = pn_asr_encoder_tokens((int)(s + 10) * 100 + 1) + 1280 <= rings[i];
        int next = pn_asr_encoder_tokens((int)(s + 11) * 100 + 1) + 1280 <= rings[i];
        CHECK(s > 0 && fits && !next);
    }
    CHECK(pn_asr_pass_seconds(1280, &hp) <= 0);

    pn_asr_decoder_close(&dec);
    CHECK(dec.ctx == NULL);
    pn_state_free(st);
    pn_model_free(m);
    free(g_head);
    free(embd);
    printf("test_qwen3_asr_decoder: %s\n", failures ? "FAIL" : "ok");
    return failures ? 1 : 0;
}
