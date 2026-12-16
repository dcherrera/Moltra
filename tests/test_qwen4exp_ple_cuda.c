/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 port plan 5b, gate G2 on the tiny model: foundry's PLE / engram kernels vs this
 * engine's CPU reference (fp32 path) on ONE K80 die. The tiny model's own weights and
 * engram table; row ids from pn_qwen4exp_ple_rows over a token sequence with an EOS in
 * the middle; the table split into 2 and 3 shards by pn_qwen4exp_engram_plan, every
 * shard on this die. Per chunk (1,1,5,13,1,3,9,7 tokens: the fused decode step, the conv
 * kernel, a chunk past the 9-token ring) the engram vectors must equal
 * pn_qwen4exp_engram_gather bit for bit and the residual must match
 * pn_qwen4exp_ple_apply to PLE_TOL; the device ring must match the CPU history at the end.
 *
 * Build: make USE_CUDA=1 tests/test_qwen4exp_ple_cuda  (red proof: rebuild foundry's PTX
 * with -DFC_PLE_POISON=1..4 and this test must fail)
 */
#include "lib/test.h"
#include "../src/models/qwen4exp.h"
#include "../src/formats/gguf.h"
#include "../src/formats/gguf_dequant.h"
#include "cuda/fc_cuda.h"
#include "qwen4exp_tiny.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define DIR "build/test_qwen4exp/ple_cuda"
#define PLE_TOL 1e-4f
#define MAX_N 13
#define HCD (TINY_HC * TINY_N_EMBD)

static fc_cuda_ctx *g_ctx;

typedef struct {
    int n_shards;
    uint64_t begin[FC_PLE_MAX_SHARDS + 1];
    fc_buffer *table[FC_PLE_MAX_SHARDS], *part[FC_PLE_MAX_SHARDS], *mask[FC_PLE_MAX_SHARDS];
    fc_buffer *rows, *e, *err;
    fc_ple_weights w;
    fc_buffer *ring, *scratch, *x;
} dev_ple;

static float rel_diff(const float *gpu, const float *ref, size_t n) {
    float md = 0.0f, mr = 1.0f;
    for (size_t i = 0; i < n; i++) {
        const float d = fabsf(gpu[i] - ref[i]);
        if (!(d <= md))
            md = isnan(d) ? INFINITY : d;
        if (fabsf(ref[i]) > mr)
            mr = fabsf(ref[i]);
    }
    return md / mr;
}

static float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* The PLE layer's weights in foundry's device layout: [ple_key ; ple_value] stacked and
 * repacked, conv taps widened to f32. */
static int upload_layer(const pn_qwen4exp_model *m, dev_ple *d) {
    const pn_qwen4exp_layer *l = &m->layers[m->hp.ple_layer];
    const int e = m->hp.n_embd, kv_rows = HCD + e;
    const size_t raw_row = pn_gguf_type_size(GGUF_QUANT_Q8_0, (size_t)e);
    const size_t rp_row = fc_repack_row_bytes(8, e);
    if (l->ple_key.type != GGUF_QUANT_Q8_0 || l->ple_value.type != GGUF_QUANT_Q8_0 ||
        l->ple_conv1d.type != GGUF_QUANT_BF16 || rp_row == 0)
        return -1;
    uint8_t *raw = malloc(raw_row * kv_rows), *rp = malloc(rp_row * kv_rows);
    float conv[HCD * 4];
    if (!raw || !rp) {
        free(raw); free(rp);
        return -1;
    }
    memcpy(raw, l->ple_key.data, raw_row * HCD);
    memcpy(raw + raw_row * HCD, l->ple_value.data, raw_row * e);
    const int rc = fc_repack_weight(8, raw, rp, kv_rows, e);
    for (int i = 0; i < HCD * 4; i++)
        conv[i] = bf16_to_f32(((const uint16_t *)l->ple_conv1d.data)[i]);
    d->w.kv = rc == 0 ? fc_buffer_from_ptr_ctx(g_ctx, rp, rp_row * kv_rows) : NULL;
    d->w.norm_key = fc_buffer_from_ptr_ctx(g_ctx, l->ple_norm_key.data, sizeof(float) * HCD);
    d->w.norm_query = fc_buffer_from_ptr_ctx(g_ctx, l->ple_norm_query.data, sizeof(float) * HCD);
    d->w.norm_conv = fc_buffer_from_ptr_ctx(g_ctx, l->ple_norm_conv.data, sizeof(float) * HCD);
    d->w.conv = fc_buffer_from_ptr_ctx(g_ctx, conv, sizeof(conv));
    d->w.hc = m->hp.hc_count;
    d->w.n_embd = e;
    d->w.eps = m->hp.rms_eps;
    free(raw); free(rp);
    return d->w.kv && d->w.norm_key && d->w.norm_query && d->w.norm_conv && d->w.conv ? 0 : -1;
}

static int dev_init(const pn_qwen4exp_model *m, int n_shards, dev_ple *d) {
    const pn_qwen4exp_hparams *hp = &m->hp;
    const size_t row_bytes = pn_gguf_type_size(m->engram.type, (size_t)hp->ple_head_dim);
    uint64_t cap[FC_PLE_MAX_SHARDS];
    memset(d, 0, sizeof(*d));
    d->n_shards = n_shards;
    for (int s = 0; s < n_shards; s++)
        cap[s] = m->engram.ne[1] / (uint64_t)n_shards + (s == 0 ? 0 : 200);   /* uneven */
    if (pn_qwen4exp_engram_plan(m->engram.ne[1], n_shards, cap, d->begin) != 0)
        return -1;
    for (int s = 0; s < n_shards; s++) {
        d->table[s] = fc_buffer_from_ptr_ctx(g_ctx,
                                             (const uint8_t *)m->engram.data + d->begin[s] * row_bytes,
                                             (d->begin[s + 1] - d->begin[s]) * row_bytes);
        d->part[s] = fc_buffer_alloc_ctx(g_ctx, sizeof(float) * TINY_N_EMBD * MAX_N);
        d->mask[s] = fc_buffer_alloc_ctx(g_ctx, sizeof(uint64_t) * MAX_N);
        if (!d->table[s] || !d->part[s] || !d->mask[s])
            return -1;
    }
    float *ring0 = calloc((size_t)FC_PLE_RING_TOKENS * HCD, sizeof(float));
    d->rows = fc_buffer_alloc_ctx(g_ctx, sizeof(uint64_t) * hp->ple_n_heads * MAX_N);
    d->e = fc_buffer_alloc_ctx(g_ctx, sizeof(float) * TINY_N_EMBD * MAX_N);
    d->err = fc_buffer_alloc_ctx(g_ctx, sizeof(int));
    d->ring = ring0 ? fc_buffer_from_ptr_ctx(g_ctx, ring0, sizeof(float) * FC_PLE_RING_TOKENS * HCD)
                    : NULL;
    d->scratch = fc_buffer_alloc_ctx(g_ctx, fc_ple_scratch_bytes(TINY_HC, TINY_N_EMBD, MAX_N));
    d->x = fc_buffer_alloc_ctx(g_ctx, sizeof(float) * HCD * MAX_N);
    free(ring0);
    if (!d->rows || !d->e || !d->err || !d->ring || !d->scratch || !d->x)
        return -1;
    return upload_layer(m, d);
}

static void dev_free(dev_ple *d) {
    for (int s = 0; s < d->n_shards; s++) {
        fc_buffer_free(d->table[s]);
        fc_buffer_free(d->part[s]);
        fc_buffer_free(d->mask[s]);
    }
    fc_buffer_free(d->rows); fc_buffer_free(d->e); fc_buffer_free(d->err);
    fc_buffer_free(d->w.kv); fc_buffer_free(d->w.norm_key); fc_buffer_free(d->w.norm_query);
    fc_buffer_free(d->w.norm_conv); fc_buffer_free(d->w.conv);
    fc_buffer_free(d->ring); fc_buffer_free(d->scratch); fc_buffer_free(d->x);
}

/* One chunk on the device: gather on every shard, combine, the layer. 0 or -1. */
static int dev_chunk(const pn_qwen4exp_hparams *hp, dev_ple *d, const uint64_t *rows, float *x,
                     float *e_out, int n, int ring_pos) {
    const int zero = 0;
    int flag = -1;
    fc_buffer_from_cpu_n(d->rows, rows, sizeof(uint64_t) * hp->ple_n_heads * n);
    fc_buffer_from_cpu_n(d->err, &zero, sizeof(int));
    fc_buffer_from_cpu_n(d->x, x, sizeof(float) * HCD * n);
    for (int s = 0; s < d->n_shards; s++)
        if (fc_ple_gather_q80_ctx(g_ctx, d->table[s], d->rows, d->part[s], d->mask[s], n,
                                  hp->ple_n_heads, hp->ple_head_dim, d->begin[s],
                                  d->begin[s + 1]) != 0)
            return -1;
    if (fc_ple_combine_ctx(g_ctx, d->part, d->mask, d->n_shards, d->e, d->err, n,
                           hp->ple_n_heads, hp->ple_head_dim) != 0 ||
        fc_ple_apply_ctx(g_ctx, &d->w, d->e, d->x, d->ring, ring_pos, d->scratch, n) != 0)
        return -1;
    fc_sync_ctx(g_ctx);
    fc_buffer_to_cpu_n(d->err, &flag, sizeof(int));
    fc_buffer_to_cpu_n(d->e, e_out, sizeof(float) * TINY_N_EMBD * n);
    fc_buffer_to_cpu_n(d->x, x, sizeof(float) * HCD * n);
    return flag == 0 ? 0 : -1;
}

/* The token sequence: varied ids with the PLE EOS at positions 17 and 18. */
static uint32_t token_at(int p) {
    return p == 17 || p == 18 ? TINY_PLE_EOS : (uint32_t)((p * 131 + 7) % TINY_N_VOCAB);
}

/* Returns the worst relative difference (INFINITY on a refused launch or a gather that is
 * not bit-exact). */
static float run_tiny(const pn_qwen4exp_model *m, int n_shards) {
    static const int chunks[] = { 1, 1, 5, 13, 1, 3, 9, 7 };
    const pn_qwen4exp_hparams *hp = &m->hp;
    pn_qwen4exp_ple_ctx hctx;
    pn_qwen4exp_ple_state st = { 0 };
    dev_ple d = { 0 };
    float *scratch = malloc(sizeof(float) * pn_qwen4exp_ple_scratch_floats(hp));
    float *ring = malloc(sizeof(float) * FC_PLE_RING_TOKENS * HCD);
    static float x[MAX_N * HCD], xr[MAX_N * HCD], eg[MAX_N * TINY_N_EMBD], er[TINY_N_EMBD];
    uint64_t rows[MAX_N * PN_QWEN4EXP_MAX_PLE_HEADS];
    float worst = INFINITY;
    uint32_t seed = 12345;
    int done = 0;
    pn_qwen4exp_ple_ctx_init(&hctx, hp);
    if (!scratch || !ring || pn_qwen4exp_ple_state_init(&st, hp) != 0 || dev_init(m, n_shards, &d) != 0)
        goto out;
    worst = 0.0f;
    for (size_t ci = 0; ci < sizeof(chunks) / sizeof(chunks[0]); ci++) {
        const int n = chunks[ci];
        for (int t = 0; t < n; t++) {
            const uint32_t tok = token_at(done + t);
            pn_qwen4exp_ple_rows(hp, &hctx, tok, rows + t * hp->ple_n_heads);
            pn_qwen4exp_ple_ctx_push(&hctx, hp, tok);
        }
        for (int i = 0; i < n * HCD; i++) {
            seed = seed * 1664525u + 1013904223u;
            x[i] = xr[i] = (float)(int)(seed >> 9 & 0xffff) / 32768.0f - 1.0f;
        }
        if (dev_chunk(hp, &d, rows, x, eg, n, done % FC_PLE_RING_TOKENS) != 0) {
            worst = INFINITY;
            goto out;
        }
        for (int t = 0; t < n; t++) {
            const uint64_t all = (1ull << hp->ple_n_heads) - 1;
            if (pn_qwen4exp_engram_gather(hp, &m->engram, rows + t * hp->ple_n_heads, 0,
                                          m->engram.ne[1], er) != all ||
                memcmp(er, eg + t * TINY_N_EMBD, sizeof(er)) != 0 ||
                pn_qwen4exp_ple_apply(m, &st, er, xr + t * HCD, NULL, NULL, NULL, scratch) != 0) {
                worst = INFINITY;
                goto out;
            }
        }
        worst = fmaxf(worst, rel_diff(x, xr, (size_t)n * HCD));
        done += n;
    }
    fc_buffer_to_cpu_n(d.ring, ring, sizeof(float) * FC_PLE_RING_TOKENS * HCD);
    for (int k = 0; k < st.n_hist; k++)
        worst = fmaxf(worst, rel_diff(ring + (size_t)((done - st.n_hist + k) % 9) * HCD,
                                      st.hist + (size_t)k * HCD, HCD));
out:
    printf("    %d shards: worst rel diff %.3g (tolerance %.0e)\n", n_shards, (double)worst,
           (double)PLE_TOL);
    dev_free(&d);
    pn_qwen4exp_ple_state_free(&st);
    free(scratch); free(ring);
    return worst;
}

static pn_gguf_file *g_gguf;
static pn_qwen4exp_model *g_model;

static void test_tiny_2_shards(void) { ASSERT_TRUE(run_tiny(g_model, 2) <= PLE_TOL); }
static void test_tiny_3_shards(void) { ASSERT_TRUE(run_tiny(g_model, 3) <= PLE_TOL); }

int main(void) {
    printf("test_qwen4exp_ple_cuda\n");
    tiny_opts o = { 0 };
    tiny_paths p;
    g_ctx = fc_cuda_init_device(0);
    if (!g_ctx || qwen4exp_tiny_write(DIR, "tiny", &o, &p) != 0 ||
        !(g_gguf = pn_gguf_open(p.trunk)) || !(g_model = pn_qwen4exp_load(g_gguf, NULL))) {
        printf("test_qwen4exp_ple_cuda: no device or no tiny model\n");
        return 1;
    }
    if (g_model->hp.hc_count != TINY_HC || g_model->hp.n_embd != TINY_N_EMBD ||
        g_model->hp.ple_conv_kernel != 4 || g_model->hp.ple_dilation != 3) {
        printf("test_qwen4exp_ple_cuda: tiny model shape changed\n");
        return 1;
    }
    RUN_TEST(tiny_2_shards);
    RUN_TEST(tiny_3_shards);
    TEST_REPORT();
    pn_qwen4exp_free(g_model);
    pn_gguf_close(g_gguf);
    fc_cuda_ctx_free(g_ctx);
    return __ft_failed > 0 ? 1 : 0;
}
