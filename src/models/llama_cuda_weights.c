/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file llama_cuda_weights.c
 * @brief Dense-forward weight upload (with the pn_llama_gpu_format conversions) and the
 *        matvec dispatch, one column and batched, for the single-die CUDA forward.
 *
 * Conversions run on the host in row chunks of about 16 MB (one chunk live at once):
 * BF16 -> F32 is the top-16-bits reinterpret (exact); BF16 / F32 -> F16 is exact for every
 * value binary16 holds, and a tensor with any value it does not hold (range, or a
 * subnormal that loses bits) is uploaded as F32 instead, with one log line; dense ->
 * Q8_0 is the ggml block quantizer (pn_oracle_quantize_q8_0) then the device repack.
 *
 * @status complete
 * @issues None
 * @todo None
 */
#include "llama_cuda_internal.h"

#ifdef USE_CUDA

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf.h"
#include "../formats/gguf_dequant.h"
#include "../oracle/oracle_ops.h"

#define LLAMA_GPU_UPLOAD_CHUNK ((size_t)16 << 20)   /* host bytes per upload chunk */

pn_llama_gpu_format llama_gpu_format_from_env(void)
{
    const char *v = getenv("PN_LLAMA_GPU_WEIGHTS");
    if (!v || !*v || strcmp(v, "native") == 0)
        return PN_LLAMA_GPU_NATIVE;
    if (strcmp(v, "f16") == 0)
        return PN_LLAMA_GPU_F16;
    if (strcmp(v, "f32") == 0)
        return PN_LLAMA_GPU_F32;
    if (strcmp(v, "q8_0") == 0)
        return PN_LLAMA_GPU_Q8_0;
    fprintf(stderr, "llama: PN_LLAMA_GPU_WEIGHTS=%s unknown; using native\n", v);
    return PN_LLAMA_GPU_NATIVE;
}

static int is_dense(int type)
{
    return type == GGUF_QUANT_F32 || type == GGUF_QUANT_F16 || type == GGUF_QUANT_BF16;
}

/* Row r of a dense weight widened to fp32. */
/* One dense row (F32, F16 or BF16 bytes) as f32. */
static void dense_bytes_f32(int type, const unsigned char *row, int cols, float *out)
{
    if (type == GGUF_QUANT_F32) {
        memcpy(out, row, (size_t)cols * sizeof(float));
    } else if (type == GGUF_QUANT_F16) {
        const uint16_t *h = (const uint16_t *)row;
        for (int c = 0; c < cols; c++)
            out[c] = pn_half_to_float(h[c]);
    } else {
        const uint16_t *b = (const uint16_t *)row;
        for (int c = 0; c < cols; c++) {
            uint32_t bits = (uint32_t)b[c] << 16;
            memcpy(&out[c], &bits, sizeof(float));
        }
    }
}

static void dense_row_f32(const pn_qweight *w, int r, float *out)
{
    dense_bytes_f32((int)w->type, (const unsigned char *)w->data + (size_t)r * w->row_stride, w->cols, out);
}

int llama_gpu_host_row_f32(const pn_qweight *w, int r, float *out)
{
    if (!w || !w->data || !is_dense((int)w->type) || r < 0 || r >= w->rows)
        return -1;
    dense_row_f32(w, r, out);
    return 0;
}

/* The stored values, whichever matvec kernel reads them (warp_rows changes the products' rounding, not the rows). */
int llama_gpu_weight_row_exact(const llama_gpu_weight *g)
{
    return g->bytes && (g->type == GGUF_QUANT_F32 || g->type == GGUF_QUANT_F16 || g->type == GGUF_QUANT_BF16);
}

int llama_gpu_weight_row_f32(const llama_gpu_weight *g, int r, unsigned char *raw, float *out)
{
    if (!llama_gpu_weight_row_exact(g) || r < 0 || r >= g->rows)
        return -1;
    size_t bytes = (size_t)g->cols * (g->type == GGUF_QUANT_F32 ? sizeof(float) : sizeof(uint16_t));
    unsigned char *dst = g->type == GGUF_QUANT_F32 ? (unsigned char *)out : raw;
    fc_buffer_to_cpu_at(g->bytes, dst, (size_t)r * (size_t)g->row_stride, bytes);
    if (g->type != GGUF_QUANT_F32)
        dense_bytes_f32(g->type, raw, g->cols, out);
    return 0;
}

/* Upload `bytes` host bytes as g's device weight, as they are. */
static int upload_bytes(fc_cuda_ctx *ctx, llama_gpu_weight *g, const void *host, size_t bytes,
                        int type, int row_stride)
{
    g->bytes = fc_buffer_from_ptr_ctx(ctx, host, bytes);
    g->type = type;
    g->row_stride = row_stride;
    return g->bytes ? 0 : -1;
}

typedef enum { CONV_F32, CONV_F16, CONV_Q8_0, CONV_REPACK } conv_kind;

/* Rows [r0, r0+n) of w converted to the device layout `kind` into dst (n * dev_row bytes);
 * q8 is a scratch of n Q8_0 rows (CONV_Q8_0 only). 0, or -1. */
static int convert_rows(const pn_qweight *w, conv_kind kind, int r0, int n, unsigned char *dst,
                        size_t dev_row, unsigned char *q8, float *row)
{
    size_t q8_row = (size_t)(w->cols / 32) * 34;
    for (int i = 0; i < n; i++) {
        unsigned char *out = dst + (size_t)i * dev_row;
        if (kind == CONV_REPACK)
            break;
        dense_row_f32(w, r0 + i, kind == CONV_F32 ? (float *)out : row);
        if (kind == CONV_F16)
            for (int c = 0; c < w->cols; c++)
                ((uint16_t *)out)[c] = pn_float_to_half(row[c]);
        else if (kind == CONV_Q8_0)
            pn_oracle_quantize_q8_0(w->cols, row, q8 + (size_t)i * q8_row);
    }
    if (kind == CONV_Q8_0)
        return fc_repack_weight(GGUF_QUANT_Q8_0, q8, dst, n, w->cols);
    if (kind == CONV_REPACK)
        return fc_repack_weight((int)w->type, (const unsigned char *)w->data +
                                (size_t)r0 * w->row_stride, dst, n, w->cols);
    return 0;
}

/* Convert w to `kind` (device rows of dev_row bytes, device type `type`) and upload it in
 * chunks of about LLAMA_GPU_UPLOAD_CHUNK bytes: host RAM holds one chunk, not the tensor. */
static int upload_converted(fc_cuda_ctx *ctx, llama_gpu_weight *g, const pn_qweight *w,
                            conv_kind kind, int type, size_t dev_row)
{
    int per = (int)(LLAMA_GPU_UPLOAD_CHUNK / dev_row);
    if (per < 1)
        per = 1;
    if (per > w->rows)
        per = w->rows;
    fc_buffer *buf = fc_buffer_alloc_ctx(ctx, (size_t)w->rows * dev_row);
    unsigned char *tmp = malloc((size_t)per * dev_row);
    unsigned char *q8 = kind == CONV_Q8_0 ? malloc((size_t)per * (w->cols / 32) * 34) : NULL;
    float *row = malloc((size_t)w->cols * sizeof(float));
    int rc = (buf && tmp && row && (kind != CONV_Q8_0 || q8)) ? 0 : -1;
    for (int r0 = 0; rc == 0 && r0 < w->rows; r0 += per) {
        int n = w->rows - r0 < per ? w->rows - r0 : per;
        rc = convert_rows(w, kind, r0, n, tmp, dev_row, q8, row);
        if (rc == 0)
            fc_buffer_from_cpu_at(buf, (size_t)r0 * dev_row, tmp, (size_t)n * dev_row);
    }
    free(tmp);
    free(q8);
    free(row);
    if (rc != 0) {
        fc_buffer_free(buf);
        return -1;
    }
    g->bytes = buf;
    g->type = type;
    g->row_stride = (int)dev_row;
    return 0;
}

/* Values of a dense tensor that binary16 does not hold exactly. */
static size_t f16_inexact_count(const pn_qweight *w)
{
    float *row = malloc((size_t)w->cols * sizeof(float));
    size_t inexact = 0;
    for (int r = 0; row && r < w->rows; r++) {
        dense_row_f32(w, r, row);
        for (int c = 0; c < w->cols; c++) {
            float back = pn_half_to_float(pn_float_to_half(row[c]));
            inexact += memcmp(&back, &row[c], sizeof(float)) != 0;
        }
    }
    free(row);
    return row ? inexact : (size_t)-1;
}

static int upload_as_f32(fc_cuda_ctx *ctx, llama_gpu_weight *g, const pn_qweight *w)
{
    return upload_converted(ctx, g, w, CONV_F32, GGUF_QUANT_F32, (size_t)w->cols * sizeof(float));
}

/* Dense -> F16 when every value round-trips; else F32. */
static int upload_as_f16(fc_cuda_ctx *ctx, llama_gpu_weight *g, const pn_qweight *w)
{
    size_t inexact = f16_inexact_count(w);
    if (inexact == 0)
        return upload_converted(ctx, g, w, CONV_F16, GGUF_QUANT_F16, (size_t)w->cols * 2);
    fprintf(stderr, "llama: a %dx%d weight has %zu values binary16 cannot hold; kept fp32\n",
            w->rows, w->cols, inexact);
    return upload_as_f32(ctx, g, w);
}

/* Dense -> Q8_0 (ggml blocks of 32), in the device's repacked Q8_0 layout. */
static int upload_as_q8_0(fc_cuda_ctx *ctx, llama_gpu_weight *g, const pn_qweight *w)
{
    size_t dev_row = w->cols % 32 == 0 ? fc_repack_row_bytes(GGUF_QUANT_Q8_0, w->cols) : 0;
    if (!dev_row)
        return upload_as_f32(ctx, g, w);
    return upload_converted(ctx, g, w, CONV_Q8_0, GGUF_QUANT_Q8_0, dev_row);
}

/* A quantized GGUF tensor in its repacked device layout; 1 when the type has none. */
static int upload_repacked(fc_cuda_ctx *ctx, llama_gpu_weight *g, const pn_qweight *w)
{
    size_t dev_row = fc_repack_row_bytes((int)w->type, w->cols);
    if (!dev_row)
        return 1;
    return upload_converted(ctx, g, w, CONV_REPACK, (int)w->type, dev_row);
}

int llama_gpu_weight_upload(fc_cuda_ctx *ctx, llama_gpu_weight *g, const pn_qweight *w,
                            pn_llama_gpu_format fmt)
{
    memset(g, 0, sizeof *g);
    g->cpu = w;
    g->type = w->type;
    g->rows = w->rows;
    g->cols = w->cols;
    g->row_stride = (int)w->row_stride;
    if (!w->data || w->rows <= 0)
        return 0;
    int type = (int)w->type;
    if (!is_dense(type)) {   /* quantized: its own repacked kernel, or the host fallback */
        int rc = upload_repacked(ctx, g, w);
        return rc == 1 ? 0 : rc;
    }
    if (fmt == PN_LLAMA_GPU_F32)
        return upload_as_f32(ctx, g, w);
    if (fmt == PN_LLAMA_GPU_Q8_0)
        return upload_as_q8_0(ctx, g, w);
    if (fmt == PN_LLAMA_GPU_F16 && type != GGUF_QUANT_F16)
        return fc_matvec_f16_available_ctx(ctx) ? upload_as_f16(ctx, g, w) : upload_as_f32(ctx, g, w);
    /* NATIVE (and F16 of an F16 tensor): the stored bytes, when the die has the kernel. */
    if (type == GGUF_QUANT_F32 ||
        (type == GGUF_QUANT_F16 && fc_matvec_f16_available_ctx(ctx)) ||
        (type == GGUF_QUANT_BF16 && fc_matvec_bf16_available_ctx(ctx)))
        return upload_bytes(ctx, g, w->data, (size_t)w->rows * w->row_stride, type,
                            (int)w->row_stride);
    return upload_as_f32(ctx, g, w);
}

fc_buffer *llama_gpu_vec_upload(fc_cuda_ctx *ctx, const float *src, int n)
{
    if (!src || n <= 0)
        return NULL;
    return fc_buffer_from_ptr_ctx(ctx, src, (size_t)n * sizeof(float));
}

void llama_gpu_matvec(fc_cuda_ctx *ctx, const llama_gpu_weight *w, fc_buffer *x, fc_buffer *y,
                      float *x_host, float *y_host)
{
    if (w->warp_rows && w->bytes) {   /* opted in (llama_gpu_weight); a shape the kernel refuses falls through */
        int rc = -1;
        if (w->type == GGUF_QUANT_F32)
            rc = fc_matvec_f32_wr_ctx(ctx, w->bytes, x, y, w->rows, w->cols, w->row_stride);
        else if (w->type == GGUF_QUANT_F16)
            rc = fc_matvec_f16_wr_ctx(ctx, w->bytes, x, y, w->rows, w->cols, w->row_stride);
        else if (w->type == GGUF_QUANT_BF16)
            rc = fc_matvec_bf16_wr_ctx(ctx, w->bytes, x, y, w->rows, w->cols, w->row_stride);
        if (rc == 0)
            return;
    }
    if (w->bytes) {
        switch (w->type) {
        case GGUF_QUANT_Q3_K:
            fc_matvec_q3k_ctx(ctx, w->bytes, x, y, w->rows, w->cols, w->row_stride);
            return;
        case GGUF_QUANT_Q4_K:
            fc_matvec_q4k_ctx(ctx, w->bytes, x, y, w->rows, w->cols, w->row_stride);
            return;
        case GGUF_QUANT_Q5_K:
            fc_matvec_q5k_ctx(ctx, w->bytes, x, y, w->rows, w->cols, w->row_stride);
            return;
        case GGUF_QUANT_Q6_K:
            fc_matvec_q6k_ctx(ctx, w->bytes, x, y, w->rows, w->cols, w->row_stride);
            return;
        case GGUF_QUANT_Q8_0:
            fc_matvec_q80_ctx(ctx, w->bytes, x, y, w->rows, w->cols, w->row_stride);
            return;
        case GGUF_QUANT_F32:
            fc_matvec_f32_ctx(ctx, w->bytes, x, y, w->rows, w->cols, w->row_stride);
            return;
        case GGUF_QUANT_F16:
            fc_matvec_f16_ctx(ctx, w->bytes, x, y, w->rows, w->cols, w->row_stride);
            return;
        case GGUF_QUANT_BF16:
            fc_matvec_bf16_ctx(ctx, w->bytes, x, y, w->rows, w->cols, w->row_stride);
            return;
        default:
            break;
        }
    }
    /* Host fallback (exotic quant only). */
    fc_sync_ctx(ctx);
    fc_buffer_to_cpu(x, x_host);
    pn_qmv(w->cpu, x_host, y_host);
    fc_buffer_from_cpu(y, y_host);
}

int llama_gpu_weight_has_nx(const llama_gpu_weight *w)
{
    if (!w->bytes)
        return 0;
    switch (w->type) {
    case GGUF_QUANT_Q3_K: case GGUF_QUANT_Q4_K: case GGUF_QUANT_Q5_K: case GGUF_QUANT_Q6_K:
    case GGUF_QUANT_Q8_0: case GGUF_QUANT_F32: case GGUF_QUANT_F16: case GGUF_QUANT_BF16:
        return 1;
    default:
        return 0;
    }
}

int llama_gpu_matvec_nx(fc_cuda_ctx *ctx, const llama_gpu_weight *w, fc_buffer *x, fc_buffer *y,
                        int n)
{
    if (!llama_gpu_weight_has_nx(w))
        return -1;
    switch (w->type) {
    case GGUF_QUANT_Q3_K: fc_matvec_q3k_nx_ctx(ctx, w->bytes, x, y, w->rows, w->cols, w->row_stride, n); break;
    case GGUF_QUANT_Q4_K: fc_matvec_q4k_nx_ctx(ctx, w->bytes, x, y, w->rows, w->cols, w->row_stride, n); break;
    case GGUF_QUANT_Q5_K: fc_matvec_q5k_nx_ctx(ctx, w->bytes, x, y, w->rows, w->cols, w->row_stride, n); break;
    case GGUF_QUANT_Q6_K: fc_matvec_q6k_nx_ctx(ctx, w->bytes, x, y, w->rows, w->cols, w->row_stride, n); break;
    case GGUF_QUANT_Q8_0: fc_matvec_q80_nx_ctx(ctx, w->bytes, x, y, w->rows, w->cols, w->row_stride, n); break;
    case GGUF_QUANT_F32:  fc_matvec_f32_nx_ctx(ctx, w->bytes, x, y, w->rows, w->cols, w->row_stride, n); break;
    case GGUF_QUANT_F16:  fc_matvec_f16_nx_ctx(ctx, w->bytes, x, y, w->rows, w->cols, w->row_stride, n); break;
    default:              fc_matvec_bf16_nx_ctx(ctx, w->bytes, x, y, w->rows, w->cols, w->row_stride, n); break;
    }
    return 0;
}

#endif /* USE_CUDA */
