/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_ops_cuda.c
 * @brief  The Qwen3-ASR encoder op table on one CUDA die (see qwen3_asr_ops_cuda.h).
 * @status complete
 * @issues None
 * @todo   None
 *
 * Kernels: Foundry's audio encoder set (LayerNorm + bias, GELU erf, row bias add with a period,
 * im2col 3x3 stride 2, windowed bidirectional attention: each bit-exact against its C
 * reference), the batched matvecs for the linear layers, cuBLAS SGEMM for the stem convs.
 *
 * Stem layout. Conv layer outputs are position-major [chunk][h][w][480] (one GEMM: rows =
 * positions, cols = channels, so the bias is per column). The last conv writes rows
 * (chunk, time, freq), so a chunk's 13 time steps are 13 rows of [freq][channel]; conv_out's
 * weight columns are permuted once (c * 16 + f -> f * 480 + c) and conv_out is one GEMM
 * straight from that buffer, giving [chunk * 13][d_model] with no runtime transpose.
 *
 * Position embedding: the table is built on the host with the CPU reference's own
 * arithmetic and added by the row-bias kernel (13 rows repeating when the chunks are 13
 * tokens apart, else one row per token), so the sum has the CPU's bits.
 *
 * Load (pn_qwen3_asr_cuda_attach): every weight goes to the die, the stem's fp32 conv copies
 * too. From a kept .ingot each encoder layer is decoded, uploaded and given back, and then the
 * whole tower's host bytes: host memory holds one layer at a time.
 */
#include "qwen3_asr_ops_cuda.h"

#ifdef USE_CUDA

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cuda/fc_cuda.h"
#include "../core/engine.h"
#include "../formats/gguf.h"
#include "../formats/gguf_dequant.h"
#include "../formats/gguf_ingot.h"
#include "llama.h"
#include "qwen3_asr_load.h"
#include "llama_cuda_prof.h"

#define ASR_STEM_CONVS 3
#define ASR_WEIGHTS_MAX 512

/* A weight's device copy (pn_asr_weight.dev). */
typedef struct {
    fc_buffer *buf;
    int gguf_type;      /* the device bytes' GGUF type */
    int row_stride;     /* bytes */
} asr_dev_weight;

typedef struct {
    pn_asr_ops ops;                     /* handed out; ops.ctx points here */
    fc_cuda_ctx *fc;
    fc_buffer *cu;                      /* window boundaries (ints) */
    int cu_cap;
    fc_buffer *pe;                      /* position table */
    int pe_rows, pe_d, pe_periodic;
    fc_buffer *col, *sa, *sb;           /* stem scratch */
    size_t col_n, sa_n, sb_n;
    const void *conv_host[ASR_STEM_CONVS + 1];   /* which weights the fp32 copies are of */
    fc_buffer *conv_f32[ASR_STEM_CONVS + 1];     /* conv1..3, conv_out (permuted) */
    asr_dev_weight *weights[ASR_WEIGHTS_MAX];    /* every upload_weight, freed with the table */
    int n_weights;
    fc_buffer *vecs[ASR_WEIGHTS_MAX];             /* a loaded model's vectors on the die (attach) */
    int n_vecs;
    int own_fc;                                  /* fc is this table's own context */
    int sgemm;                                   /* f32 weights, cuBLAS; 0: PN_ASR_CUDA_GEMM=nx */
    int rows_gemm;                               /* the f32 GEMMs row-invariant (fc_gemm_nt, the default where the die
                                                  * has it; PN_ASR_CUDA_GEMM=sgemm: cuBLAS), so a round's encoders
                                                  * stack (4 talkers 8.4 -> 7.6 s word lag p50) */
} asr_cuda;

static fc_buffer *B(const pn_asr_buf *b) { return (fc_buffer *)b->p; }

/* C[M][N] = A[M][K] . W[N][K]^T, f32: fc_gemm_nt (rows_gemm, a shape it takes) or cuBLAS. */
static int gemm_f32(asr_cuda *c, fc_buffer *A, fc_buffer *W, fc_buffer *C, int M, int N, int K)
{
    if (c->rows_gemm && fc_gemm_nt_ctx(c->fc, A, W, C, M, N, K, K * (int)sizeof(float), 0) == 0)
        return 0;
    return fc_sgemm_nt_ctx(c->fc, A, W, C, M, N, K);
}

/* ---- buffers ---- */

static int cu_alloc(void *ctx, pn_asr_buf *b, size_t n)
{
    asr_cuda *c = ctx;
    b->p = fc_buffer_alloc_ctx(c->fc, (n ? n : 1) * sizeof(float));
    b->n = n;
    return b->p ? 0 : -1;
}

static void cu_release(void *ctx, pn_asr_buf *b)
{
    (void)ctx;
    fc_buffer_free(B(b));
    b->p = NULL;
    b->n = 0;
}

static int cu_upload_op(void *ctx, pn_asr_buf *dst, const float *src, size_t n)
{
    (void)ctx;
    if (!dst->p || n > dst->n)
        return -1;
    fc_buffer_from_cpu_n(B(dst), src, n * sizeof(float));
    return 0;
}

static int cu_download_op(void *ctx, float *dst, const pn_asr_buf *src, size_t n)
{
    (void)ctx;
    if (!src->p || n > src->n)
        return -1;
    fc_buffer_to_cpu_n(B(src), dst, n * sizeof(float));
    return 0;
}

/* Scratch of at least n floats in *buf (grown, contents not kept). */
static int scratch(asr_cuda *c, fc_buffer **buf, size_t *have, size_t n)
{
    if (*have >= n)
        return 0;
    fc_buffer_free(*buf);
    *buf = fc_buffer_alloc_ctx(c->fc, n * sizeof(float));
    *have = *buf ? n : 0;
    return *buf ? 0 : -1;
}

/* ---- weights ---- */

static int gguf_type_of(pn_asr_wtype t)
{
    switch (t) {
    case PN_ASR_W_BF16: return GGUF_QUANT_BF16;
    case PN_ASR_W_F16:  return GGUF_QUANT_F16;
    case PN_ASR_W_Q8_0: return GGUF_QUANT_Q8_0;
    default:            return GGUF_QUANT_F32;
    }
}

static size_t host_row_bytes(const pn_asr_weight *w)
{
    switch (w->type) {
    case PN_ASR_W_BF16: case PN_ASR_W_F16: return (size_t)w->cols * 2;
    case PN_ASR_W_Q8_0: return (size_t)(w->cols / 32) * 34;
    default:            return (size_t)w->cols * 4;
    }
}

/* Row r of a host weight as fp32. */
static void host_row_f32(const pn_asr_weight *w, int r, float *out)
{
    const unsigned char *row = (const unsigned char *)w->host + (size_t)r * host_row_bytes(w);
    if (w->type == PN_ASR_W_BF16) {
        for (int i = 0; i < w->cols; i++) {
            uint32_t bits = (uint32_t)((const uint16_t *)row)[i] << 16;
            memcpy(&out[i], &bits, sizeof(float));
        }
    } else if (w->type == PN_ASR_W_F16) {
        for (int i = 0; i < w->cols; i++)
            out[i] = pn_half_to_float(((const uint16_t *)row)[i]);
    } else if (w->type == PN_ASR_W_Q8_0) {
        pn_dequantize(row, out, (size_t)w->cols, GGUF_QUANT_Q8_0);
    } else {
        memcpy(out, row, (size_t)w->cols * sizeof(float));
    }
}

static int cu_upload_weight(void *ctx, pn_asr_weight *w)
{
    asr_cuda *c = ctx;
    if (w->dev)
        return 0;
    if (!w->host || c->n_weights == ASR_WEIGHTS_MAX)
        return -1;
    asr_dev_weight *d = calloc(1, sizeof *d);
    if (!d)
        return -1;
    int type = gguf_type_of(w->type);
    size_t row = host_row_bytes(w), rows = (size_t)w->rows;
    if (c->sgemm ||
        (type == GGUF_QUANT_BF16 && !fc_matvec_bf16_available_ctx(c->fc)) ||
        (type == GGUF_QUANT_F16 && !fc_matvec_f16_available_ctx(c->fc))) {
        float *f = malloc(rows * (size_t)w->cols * sizeof(float));
        for (int r = 0; f && r < w->rows; r++)
            host_row_f32(w, r, f + (size_t)r * w->cols);
        d->buf = f ? fc_buffer_from_ptr_ctx(c->fc, f, rows * (size_t)w->cols * sizeof(float)) : NULL;
        free(f);
        type = GGUF_QUANT_F32;
        row = (size_t)w->cols * sizeof(float);
    } else if (type == GGUF_QUANT_Q8_0) {
        size_t rrow = fc_repack_row_bytes(GGUF_QUANT_Q8_0, w->cols);
        unsigned char *tmp = rrow ? malloc(rows * rrow) : NULL;
        if (tmp && fc_repack_weight(GGUF_QUANT_Q8_0, w->host, tmp, w->rows, w->cols) == 0)
            d->buf = fc_buffer_from_ptr_ctx(c->fc, tmp, rows * rrow);
        free(tmp);
        row = rrow;
    } else {
        d->buf = fc_buffer_from_ptr_ctx(c->fc, w->host, rows * row);
    }
    if (!d->buf) {
        free(d);
        return -1;
    }
    d->gguf_type = type;
    d->row_stride = (int)row;
    w->dev = d;
    c->weights[c->n_weights++] = d;
    return 0;
}

/* y[r][o] = W[o] . x[r] for `rows` token rows, the weight type's batched matvec. */
static int matvec_rows(asr_cuda *c, fc_buffer *y, fc_buffer *x, const pn_asr_weight *w, int rows)
{
    const asr_dev_weight *d = w->dev;
    if (!d)
        return -1;
    switch (d->gguf_type) {
    case GGUF_QUANT_BF16:
        fc_matvec_bf16_nx_ctx(c->fc, d->buf, x, y, w->rows, w->cols, d->row_stride, rows);
        return 0;
    case GGUF_QUANT_F16:
        fc_matvec_f16_nx_ctx(c->fc, d->buf, x, y, w->rows, w->cols, d->row_stride, rows);
        return 0;
    case GGUF_QUANT_Q8_0:
        fc_matvec_q80_nx_ctx(c->fc, d->buf, x, y, w->rows, w->cols, d->row_stride, rows);
        return 0;
    default:
        fc_matvec_f32_nx_ctx(c->fc, d->buf, x, y, w->rows, w->cols, d->row_stride, rows);
        return 0;
    }
}

static int cu_gemm_bias_op(void *ctx, pn_asr_buf *y, const pn_asr_buf *x, const pn_asr_weight *w,
                        const pn_asr_buf *b, int rows)
{
    asr_cuda *c = ctx;
    if ((size_t)rows * w->rows > y->n || (size_t)rows * w->cols > x->n ||
        !w->dev)
        return -1;
    const asr_dev_weight *d = w->dev;
    if (c->sgemm && d->gguf_type == GGUF_QUANT_F32) {
        if (gemm_f32(c, B(x), d->buf, B(y), rows, w->rows, w->cols) != 0)
            return -1;
    } else if (matvec_rows(c, B(y), B(x), w, rows) != 0) {
        return -1;
    }
    return b ? fc_bias_add_nx_ctx(c->fc, B(y), B(b), rows, w->rows, 1) : 0;
}

/* ---- elementwise, norm ---- */

static int cu_layer_norm_bias_op(void *ctx, pn_asr_buf *y, const pn_asr_buf *x, const pn_asr_buf *g,
                              const pn_asr_buf *b, int rows, int d, float eps)
{
    asr_cuda *c = ctx;
    return fc_layer_norm_bias_nx_ctx(c->fc, B(x), B(g), B(b), B(y), d, rows, eps);
}

static int cu_gelu_erf_op(void *ctx, pn_asr_buf *x, size_t n)
{
    asr_cuda *c = ctx;
    return fc_gelu_erf_ctx(c->fc, B(x), B(x), (int)n);
}

static int cu_add_op(void *ctx, pn_asr_buf *y, const pn_asr_buf *a, size_t n)
{
    asr_cuda *c = ctx;
    fc_add_ctx(c->fc, B(y), B(a), B(y), (int)n);
    return 0;
}

/* ---- the conv stem ---- */

/* fp32 device copy of a conv weight (built once). permute_f3 > 0: conv_out, columns moved
 * from c * f3 + f to f * (cols / f3) + c. */
static fc_buffer *conv_f32(asr_cuda *c, int slot, const pn_asr_weight *w, int permute_f3)
{
    if (c->conv_f32[slot] && c->conv_host[slot] == w->host)
        return c->conv_f32[slot];
    float *f = malloc((size_t)w->rows * w->cols * sizeof(float));
    float *row = malloc((size_t)w->cols * sizeof(float));
    for (int r = 0; f && row && r < w->rows; r++) {
        float *dst = f + (size_t)r * w->cols;
        host_row_f32(w, r, permute_f3 > 0 ? row : dst);
        if (permute_f3 > 0) {
            int ch = w->cols / permute_f3;
            for (int ci = 0; ci < ch; ci++)
                for (int fi = 0; fi < permute_f3; fi++)
                    dst[(size_t)fi * ch + ci] = row[(size_t)ci * permute_f3 + fi];
        }
    }
    fc_buffer_free(c->conv_f32[slot]);
    c->conv_f32[slot] = f && row ? fc_buffer_from_ptr_ctx(c->fc, f, (size_t)w->rows * w->cols * sizeof(float))
                                 : NULL;
    c->conv_host[slot] = c->conv_f32[slot] ? w->host : NULL;
    free(f);
    free(row);
    return c->conv_f32[slot];
}

/* One stem conv: im2col of `in` (shape s), GEMM with the conv weight, + bias, GELU, into out
 * [positions][c_out]. */
static int stem_conv(asr_cuda *c, fc_buffer *in, fc_buffer *out, const fc_im2col_shape *s,
                     fc_buffer *wf, const pn_asr_buf *bias, int c_out)
{
    int ho = (s->H - 1) / 2 + 1, wo = (s->W - 1) / 2 + 1;
    int pos = s->B * ho * wo, k = s->C * 9;
    if (scratch(c, &c->col, &c->col_n, (size_t)pos * k) != 0 ||
        fc_im2col_3x3s2_ctx(c->fc, in, c->col, s) != 0 ||
        gemm_f32(c, c->col, wf, out, pos, c_out, k) != 0)
        return -1;
    return fc_bias_gelu_erf_nx_ctx(c->fc, out, B(bias), pos, c_out, 1);
}

/* The stem's fp32 conv weights (built on first use, or by attach before the host bytes go). */
static int stem_weights(asr_cuda *c, const struct pn_asr_encoder_weights *w, int n_mels,
                        fc_buffer *wf[ASR_STEM_CONVS + 1])
{
    int h1 = (n_mels - 1) / 2 + 1, h2 = (h1 - 1) / 2 + 1, h3 = (h2 - 1) / 2 + 1;
    for (int i = 0; i < ASR_STEM_CONVS; i++)
        wf[i] = conv_f32(c, i, &w->conv[i], 0);
#if defined(QWEN3_ASR_CUDA_RED) && QWEN3_ASR_CUDA_RED == 1   /* red: conv_out not permuted */
    wf[ASR_STEM_CONVS] = conv_f32(c, ASR_STEM_CONVS, &w->conv_out, 0);
#else
    wf[ASR_STEM_CONVS] = conv_f32(c, ASR_STEM_CONVS, &w->conv_out, h3);
#endif
    return wf[0] && wf[1] && wf[2] && wf[3] ? 0 : -1;
}

static int cu_stem_op(void *ctx, pn_asr_buf *y, const pn_asr_buf *mel,
                   const struct pn_asr_encoder_weights *w, int n, int n_mels, int chunk_frames)
{
    asr_cuda *c = ctx;
    int ch = w->conv[0].rows;
    int h1 = (n_mels - 1) / 2 + 1, w1 = (chunk_frames - 1) / 2 + 1;
    int h2 = (h1 - 1) / 2 + 1, w2 = (w1 - 1) / 2 + 1;
    int h3 = (h2 - 1) / 2 + 1, w3 = (w2 - 1) / 2 + 1;
    fc_buffer *wf[ASR_STEM_CONVS + 1];
    if (stem_weights(c, w, n_mels, wf) != 0 || w->conv_out.cols != ch * h3 ||
        (size_t)n * w3 * w->conv_out.rows > y->n || w3 != PN_ASR_CHUNK_TOKENS ||
        scratch(c, &c->sa, &c->sa_n, (size_t)n * h1 * w1 * ch) != 0 ||
        scratch(c, &c->sb, &c->sb_n, (size_t)n * h2 * w2 * ch) != 0)
        return -1;
    /* conv1 on the mel chunks [n][freq][time], one channel; out rows (chunk, h, w) */
    fc_im2col_shape s1 = { n, 1, n_mels, chunk_frames, n_mels * chunk_frames, 0, chunk_frames, 1, 0 };
    /* conv2 reads conv1's rows (chunk, h, w) x channel */
    fc_im2col_shape s2 = { n, ch, h1, w1, h1 * w1 * ch, 1, w1 * ch, ch, 0 };
    /* conv3 likewise, writing rows (chunk, w, h): a chunk's time step is a [freq][channel] row */
    fc_im2col_shape s3 = { n, ch, h2, w2, h2 * w2 * ch, 1, w2 * ch, ch, 1 };
    if (stem_conv(c, B(mel), c->sa, &s1, wf[0], &w->conv_b[0], ch) != 0 ||
        stem_conv(c, c->sa, c->sb, &s2, wf[1], &w->conv_b[1], ch) != 0 ||
        stem_conv(c, c->sb, c->sa, &s3, wf[2], &w->conv_b[2], ch) != 0)
        return -1;
    /* conv_out: [n * 13][h3 * ch] x permuted W^T, no bias */
    return gemm_f32(c, c->sa, wf[3], B(y), n * w3, w->conv_out.rows, h3 * ch);
}

/* ---- attention, position embedding ---- */

static int cu_attn_window_bidir_op(void *ctx, pn_asr_buf *out, const pn_asr_buf *q,
                                const pn_asr_buf *k, const pn_asr_buf *v, int n_tok, int n_head,
                                int head_dim, const int *win, int n_win)
{
    asr_cuda *c = ctx;
    if (n_win <= 0 || win[n_win] != n_tok)
        return -1;
    if (c->cu_cap < n_win + 1) {
        fc_buffer_free(c->cu);
        c->cu = fc_buffer_alloc_ctx(c->fc, (size_t)(n_win + 1) * sizeof(int));
        c->cu_cap = c->cu ? n_win + 1 : 0;
        if (!c->cu)
            return -1;
    }
    fc_buffer_from_cpu_n(c->cu, win, (size_t)(n_win + 1) * sizeof(int));
    int ld = n_head * head_dim;
    return fc_attn_window_bidir_ctx(c->fc, B(q), B(k), B(v), B(out), ld, ld, c->cu, n_win, n_head,
                                    1.0f / sqrtf((float)head_dim));
}

/* Row p of the reference table: [sin(p f_i) | cos(p f_i)], f_i = exp(-ln(1e4) i / (d/2 - 1)),
 * the CPU op's own arithmetic. */
static void pe_row(float *row, int p, int d)
{
    int half = d / 2;
    double inc = log(10000.0) / (double)(half - 1);
    float pos = (float)p;
    for (int i = 0; i < half; i++) {
        float st = pos * (float)exp(-inc * (double)i);
        row[i] = sinf(st);
        row[half + i] = cosf(st);
    }
}

/* Upload the table: `periodic` = PN_ASR_CHUNK_TOKENS rows by position, else one row per token. */
static int pe_table(asr_cuda *c, int n_tok, int d, const int *chunk_start, int n_chunks,
                    int periodic)
{
    int rows = periodic ? PN_ASR_CHUNK_TOKENS : n_tok;
    if (periodic && c->pe && c->pe_periodic && c->pe_d == d)
        return 0;
    float *t = malloc((size_t)rows * d * sizeof(float));
    if (!t)
        return -1;
    for (int k = 0, r = 0; r < rows; r++) {
        while (!periodic && k + 1 < n_chunks && r >= chunk_start[k + 1])
            k++;
#if defined(QWEN3_ASR_CUDA_RED) && QWEN3_ASR_CUDA_RED == 2   /* red: periodic table one row off */
        pe_row(t + (size_t)r * d, periodic ? r + 1 : r - chunk_start[k], d);
#else
        pe_row(t + (size_t)r * d, periodic ? r : r - chunk_start[k], d);
#endif
    }
    fc_buffer_free(c->pe);
    c->pe = fc_buffer_from_ptr_ctx(c->fc, t, (size_t)rows * d * sizeof(float));
    free(t);
    c->pe_rows = rows;
    c->pe_d = d;
    c->pe_periodic = periodic;
    return c->pe ? 0 : -1;
}

static int cu_sinusoid_pe_add_op(void *ctx, pn_asr_buf *x, int n_tok, int d, const int *chunk_start,
                              int n_chunks)
{
    asr_cuda *c = ctx;
    int periodic = n_chunks > 0 && n_tok - chunk_start[n_chunks - 1] <= PN_ASR_CHUNK_TOKENS;
    for (int k = 0; periodic && k < n_chunks; k++)
        periodic = chunk_start[k] == k * PN_ASR_CHUNK_TOKENS;
    if (n_tok <= 0 || pe_table(c, n_tok, d, chunk_start, n_chunks, periodic) != 0)
        return -1;
    return fc_bias_add_nx_ctx(c->fc, B(x), c->pe, n_tok, d, c->pe_rows);
}

/* ---- the op profile (llama_cuda_prof.h): each op timed alone, the host between ops left out ---- */

#define PROF_OP(name, cat, params, args)                             \
    static int name params                                          \
    {                                                               \
        asr_cuda *pc = ctx;                                         \
        pn_cuda_prof_begin(pc->fc);                                 \
        int rc = name##_op args;                                    \
        pn_cuda_prof_mark(pc->fc, cat);                             \
        return rc;                                                  \
    }
PROF_OP(cu_upload, PF_ENC_OTHER, (void *ctx, pn_asr_buf *dst, const float *src, size_t n), (ctx, dst, src, n))
PROF_OP(cu_download, PF_ENC_OTHER, (void *ctx, float *dst, const pn_asr_buf *src, size_t n), (ctx, dst, src, n))
PROF_OP(cu_gemm_bias, PF_ENC_GEMM,
        (void *ctx, pn_asr_buf *y, const pn_asr_buf *x, const pn_asr_weight *w, const pn_asr_buf *b, int rows),
        (ctx, y, x, w, b, rows))
PROF_OP(cu_layer_norm_bias, PF_ENC_OTHER,
        (void *ctx, pn_asr_buf *y, const pn_asr_buf *x, const pn_asr_buf *g, const pn_asr_buf *b, int rows, int d,
         float eps),
        (ctx, y, x, g, b, rows, d, eps))
PROF_OP(cu_gelu_erf, PF_ENC_OTHER, (void *ctx, pn_asr_buf *x, size_t n), (ctx, x, n))
PROF_OP(cu_add, PF_ENC_OTHER, (void *ctx, pn_asr_buf *y, const pn_asr_buf *a, size_t n), (ctx, y, a, n))
PROF_OP(cu_stem, PF_ENC_STEM,
        (void *ctx, pn_asr_buf *y, const pn_asr_buf *mel, const struct pn_asr_encoder_weights *w, int n, int n_mels,
         int chunk_frames),
        (ctx, y, mel, w, n, n_mels, chunk_frames))
PROF_OP(cu_attn_window_bidir, PF_ENC_ATTN,
        (void *ctx, pn_asr_buf *out, const pn_asr_buf *q, const pn_asr_buf *k, const pn_asr_buf *v, int n_tok,
         int n_head, int head_dim, const int *win, int n_win),
        (ctx, out, q, k, v, n_tok, n_head, head_dim, win, n_win))
PROF_OP(cu_sinusoid_pe_add, PF_ENC_OTHER,
        (void *ctx, pn_asr_buf *x, int n_tok, int d, const int *chunk_start, int n_chunks),
        (ctx, x, n_tok, d, chunk_start, n_chunks))
#undef PROF_OP

/* ---- the table ---- */

/* A table on context fc; own_fc: the table frees fc with itself. */
static pn_asr_ops *ops_new(fc_cuda_ctx *fc, int own_fc, char *err, size_t err_cap)
{
    if (!fc || !fc_encoder_available_ctx(fc)) {
        snprintf(err, err_cap, fc ? "this build's kernels have no audio encoder set" : "no CUDA context");
        if (fc && own_fc)
            fc_cuda_ctx_free(fc);
        return NULL;
    }
    asr_cuda *c = calloc(1, sizeof *c);
    if (!c) {
        snprintf(err, err_cap, "out of memory");
        if (own_fc)
            fc_cuda_ctx_free(fc);
        return NULL;
    }
    c->fc = fc;
    c->own_fc = own_fc;
    const char *gemm = getenv("PN_ASR_CUDA_GEMM");
    c->sgemm = !(gemm && strcmp(gemm, "nx") == 0);   /* G1c: SGEMM keeps token parity and is faster */
    c->rows_gemm = !(gemm && (strcmp(gemm, "sgemm") == 0 || strcmp(gemm, "nx") == 0)) &&
                   fc_gemm_rows_available_ctx(fc);   /* row-invariant unless PN_ASR_CUDA_GEMM=sgemm / nx */
    pn_asr_ops o = { "cuda", c, cu_alloc, cu_release, cu_upload, cu_download, cu_upload_weight,
                     cu_gemm_bias, cu_layer_norm_bias, cu_gelu_erf, cu_add, cu_stem,
                     cu_attn_window_bidir, cu_sinusoid_pe_add, 0 };
    o.rows_invariant = c->rows_gemm;   /* fc_gemm_nt, per-row norms and bias, per-window attention */
    c->ops = o;
    return &c->ops;
}

pn_asr_ops *pn_asr_ops_cuda_new(int die, char *err, size_t err_cap)
{
    fc_cuda_ctx *fc = fc_cuda_init_device(die);
    if (!fc) {
        snprintf(err, err_cap, "no CUDA context on GPU die %d", die);
        return NULL;
    }
    return ops_new(fc, 1, err, err_cap);
}

void pn_asr_ops_cuda_free(pn_asr_ops *ops)
{
    if (!ops)
        return;
    asr_cuda *c = ops->ctx;
    for (int i = 0; i < c->n_weights; i++) {
        fc_buffer_free(c->weights[i]->buf);
        free(c->weights[i]);
    }
    for (int i = 0; i <= ASR_STEM_CONVS; i++)
        fc_buffer_free(c->conv_f32[i]);
    fc_buffer_free(c->cu);
    fc_buffer_free(c->pe);
    fc_buffer_free(c->col);
    fc_buffer_free(c->sa);
    fc_buffer_free(c->sb);
    for (int i = 0; i < c->n_vecs; i++)
        fc_buffer_free(c->vecs[i]);
    if (c->own_fc)
        fc_cuda_ctx_free(c->fc);
    free(c);
}

/* ---- a loaded model's encoder on its decoder's die ---- */

/* b (a host f32 vector of the model) -> a device copy the table frees. */
static int vec_to_die(asr_cuda *c, pn_asr_buf *b)
{
    if (!b->p || b->n == 0)
        return 0;
    if (c->n_vecs == ASR_WEIGHTS_MAX)
        return -1;
    fc_buffer *d = fc_buffer_alloc_ctx(c->fc, b->n * sizeof(float));
    if (!d)
        return -1;
    fc_buffer_from_cpu_n(d, b->p, b->n * sizeof(float));
    c->vecs[c->n_vecs++] = d;
    b->p = d;   /* the host copy stays in the model's owned list */
    return 0;
}

/* A coded GGUF (.ingot): the engine decoded only what loading reads on the host
 * (pn_qwen3_asr_host_pick); each encoder layer's matrices decode here, upload and go back. */
static bool pick_enc_layer(const char *name, void *ctx)
{
    char p[40];
    int n = snprintf(p, sizeof p, "audio_tower.layers.%d.", *(const int *)ctx);
    return strncmp(name, p, (size_t)n) == 0;
}

static bool pick_tower(const char *name, void *ctx)
{
    (void)ctx;
    return strncmp(name, "audio_tower.", 12) == 0;
}

bool pn_qwen3_asr_host_pick(const char *name, void *gguf)
{
    const pn_gguf_tensor_info *t = pn_gguf_find_tensor(gguf, name);
    if (t && t->n_dims <= 1)
        return true;   /* vectors: the loaders keep f32 copies */
    return strncmp(name, "blk.", 4) != 0 && strncmp(name, "audio_tower.layers.", 19) != 0 &&
           strcmp(name, "output.weight") != 0;
}

static int weights_to_die(asr_cuda *c, pn_gguf_file *g, pn_asr_encoder_weights *w,
                          const pn_asr_hparams *hp)
{
    int rc = 0;
    fc_buffer *wf[ASR_STEM_CONVS + 1];
    for (int i = 0; i < ASR_STEM_CONVS; i++)
        rc |= vec_to_die(c, &w->conv_b[i]);
    rc |= stem_weights(c, w, hp->n_mels, wf);   /* conv matrices: the stem's fp32 copies */
    for (int l = 0; l < hp->n_layer && rc == 0; l++) {
        pn_asr_enc_layer *L = &w->layer[l];
        pn_asr_buf *v[] = { &L->ln1_g, &L->ln1_b, &L->ln2_g, &L->ln2_b, &L->bq, &L->bk, &L->bv,
                            &L->bo, &L->b1, &L->b2 };
        for (size_t i = 0; i < sizeof v / sizeof v[0]; i++)
            rc |= vec_to_die(c, v[i]);
        if (pn_gguf_acquire(g, pick_enc_layer, &l, 0) != 0)
            return -1;
        pn_asr_weight *m[] = { &L->wq, &L->wk, &L->wv, &L->wo, &L->w1, &L->w2 };
        for (size_t i = 0; i < sizeof m / sizeof m[0]; i++)
            rc |= cu_upload_weight(c, m[i]);
        pn_gguf_release(g, pick_enc_layer, &l);
    }
    pn_asr_buf *v[] = { &w->ln_post_g, &w->ln_post_b, &w->proj1_b, &w->proj2_b };
    for (size_t i = 0; i < sizeof v / sizeof v[0]; i++)
        rc |= vec_to_die(c, v[i]);
    rc |= cu_upload_weight(c, &w->proj1) | cu_upload_weight(c, &w->proj2);
    if (rc == 0)
        pn_gguf_release(g, pick_tower, NULL);   /* the encoder reads only the die from here */
    return rc ? -1 : 0;
}

static void model_ops_free(pn_qwen3_asr_model *m)
{
    pn_asr_ops_cuda_free((pn_asr_ops *)m->ops);
    m->ops = NULL;
    m->ops_free = NULL;
}

int pn_qwen3_asr_cuda_attach(void *model, pn_qwen3_asr_model *m, char *err, size_t err_cap)
{
    pn_model *pm = model;
    if (!pn_llama_model_gpu_loaded(pm))
        return 0;   /* the decoder runs on the host: so does the encoder */
    pn_asr_ops *ops = ops_new(pn_llama_cuda_ctx(pm), 0, err, err_cap);
    if (!ops)
        return -1;
    m->ops = ops;
    m->ops_free = model_ops_free;
    pn_gguf_file *g = ((pn_llama_qweights *)pm->weights)->gguf;
    if (weights_to_die(ops->ctx, g, &m->enc, &m->hp) != 0) {
        snprintf(err, err_cap, "the audio encoder's weights do not fit on the die");
        return -1;   /* the caller frees the model, and with it the table */
    }
    return 0;
}

#endif /* USE_CUDA */
