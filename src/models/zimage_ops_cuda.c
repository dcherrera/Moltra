/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_ops_cuda.c
 * @brief  CUDA backend of Z-Image's VAE ops, on the die the DiT table picked: GroupNorm (+ SiLU),
 *         conv2d (3x3 as row-chunked im2col + cuBLAS; 1x1 as cuBLAS), nearest 2x upsample, transpose.
 *
 * @status None
 * @issues Kernel sizes other than 1 and 3 are refused (-1): the VAE has none.
 * @todo   None
 *
 * A conv writes pixel-major rows [pixels][out] (each im2col chunk's GEMM is a row slice), adds the
 * bias per column, then transposes once to the planar [out][pixels] the orchestration uses.
 */
#include "zimage.h"

#ifndef USE_CUDA

const zim_vae_ops *zim_vae_ops_cuda(void) { return NULL; }
void zim_vae_cuda_set_chunk_floats(size_t n) { (void)n; }
int zim_te_cuda_attach(struct pn_model *te) { (void)te; return -1; }

#else

#include <stdio.h>
#include <stdlib.h>

#include "../core/engine.h"
#include "../diffusion/pn_dit_ops_cuda.h"
#include "../diffusion/pn_dit_ops_cuda_internal.h"
#include "llama.h"

#ifndef ZC_RED
#define ZC_RED 0   /* red mutations for tests/test_zimage_cuda.c */
#endif

static size_t g_col_floats = (size_t)16 << 20;   /* im2col floats per chunk (64 MB) */

void zim_vae_cuda_set_chunk_floats(size_t n) { g_col_floats = n ? n : (size_t)16 << 20; }

static int cu_group_norm(void *be, pn_dit_buf *y, const pn_dit_buf *x, const pn_dit_buf *gamma, const pn_dit_buf *beta,
                         int c, size_t hw, int groups, float eps, int silu) {
    (void)be;
    if (!y || !x || !gamma || !beta || c < 1 || groups < 1 || c % groups || hw < 1 || hw > 0x7fffffff ||
        pn_dit_cuda_len(x) < (size_t)c * hw || pn_dit_cuda_len(y) < (size_t)c * hw || pn_dit_cuda_len(gamma) < (size_t)c ||
        pn_dit_cuda_len(beta) < (size_t)c)
        return -1;
    const size_t sb = fc_group_norm_scratch_bytes(c, (int)hw, groups), sn = (sb + 3) / 4;
    fc_buffer *scratch = sb ? pn_dit_cuda_tmp(sn) : NULL;
    if (!scratch)
        return -1;
#if ZC_RED == 8
    silu = 0;   /* red: SiLU dropped */
#endif
    int rc = fc_group_norm_ctx(pn_dit_cuda_fc(), pn_dit_cuda_buf(x), pn_dit_cuda_buf(gamma), pn_dit_cuda_buf(beta),
                               pn_dit_cuda_buf(y), c, (int)hw, groups, eps, silu, scratch);
    pn_dit_cuda_tmp_put(scratch, sn);
    return pn_dit_cuda_rc(rc, "group_norm");
}

/* yt [n][out] (pixel-major) += bias per column, then y [out][n] = yt^T. */
static int finish(fc_buffer *yt, fc_buffer *bias, pn_dit_buf *y, int n, int out) {
    if (bias && pn_dit_cuda_rc(fc_bias_add_nx_ctx(pn_dit_cuda_fc(), yt, bias, n, out, 1), "conv bias"))
        return -1;
    return pn_dit_cuda_rc(fc_voc_transpose_ctx(pn_dit_cuda_fc(), yt, pn_dit_cuda_buf(y), 1, n, out), "conv transpose");
}

static int cu_conv2d(void *be, pn_dit_buf *y, const pn_dit_buf *x, const pn_dit_weight *w, int c, int h, int wd, int k,
                     int s, int pt, int pl, int pb, int pr) {
    (void)be;
    if (!y || !x || !w || !w->data || c < 1 || h < 1 || wd < 1 || (k != 1 && k != 3) || s < 1 || pt < 0 || pl < 0 ||
        pb < 0 || pr < 0 || w->in != c * k * k || pn_dit_cuda_len(x) < (size_t)c * h * wd)
        return -1;
    const int ho = (h + pt + pb - k) / s + 1, wo = (wd + pl + pr - k) / s + 1, K = w->in, out = w->out;
    const size_t hwo = (size_t)ho * wo;
    if (ho < 1 || wo < 1 || hwo > 0x7fffffff || pn_dit_cuda_len(y) < (size_t)out * hwo ||
        (k == 1 && (s != 1 || pt || pl || pb || pr)))
        return -1;
    fc_cuda_ctx *fc = pn_dit_cuda_fc();
    fc_buffer *bias = NULL, *wf = pn_dit_cuda_weight_f32(w, &bias), *yt = pn_dit_cuda_tmp((size_t)out * hwo);
    int rc = wf && yt ? 0 : -1;
    if (rc == 0 && k == 1) {   /* xt [pixels][c] = x^T; yt = xt W^T */
        fc_buffer *xt = pn_dit_cuda_tmp((size_t)c * hwo);
        rc = xt ? pn_dit_cuda_rc(fc_voc_transpose_ctx(fc, pn_dit_cuda_buf(x), xt, 1, c, (int)hwo), "conv1x1 transpose")
                : -1;
        rc = rc ? rc : pn_dit_cuda_rc(fc_sgemm_nt_ctx(fc, xt, wf, yt, (int)hwo, out, K), "conv1x1 sgemm");
        pn_dit_cuda_tmp_put(xt, (size_t)c * hwo);
    } else if (rc == 0) {      /* per chunk of output rows: col [rows * wo][K], yt rows += col W^T */
        int rows_per = (int)(g_col_floats / ((size_t)K * wo));
        rows_per = rows_per < 1 ? 1 : rows_per > ho ? ho : rows_per;
        fc_buffer *col = pn_dit_cuda_tmp((size_t)K * rows_per * wo);
        rc = col ? 0 : -1;
        fc_im2col_ex_shape e = { 0 };
        e.in = (fc_im2col_shape){ 1, c, h, wd, c * h * wd, h * wd, wd, 1, 0 };
        e.stride = s, e.pad_t = pt, e.pad_b = pb, e.pad_l = pl, e.pad_r = pr;
#if ZC_RED == 12
        if (s == 2)
            e.pad_t = pb, e.pad_b = pt;   /* red: the encoder's downsample padded at the top, not the bottom */
#endif
        for (int oy0 = 0; rc == 0 && oy0 < ho; oy0 += rows_per) {
            const int nr = ho - oy0 < rows_per ? ho - oy0 : rows_per;
            e.ho0 = oy0, e.n_ho = nr;
#if ZC_RED == 7
            fc_buffer *yv = fc_buffer_offset_view(yt, (size_t)(oy0 ? oy0 - 1 : 0) * wo * out * sizeof(float));   /* red */
#else
            fc_buffer *yv = fc_buffer_offset_view(yt, (size_t)oy0 * wo * out * sizeof(float));
#endif
            rc = yv ? pn_dit_cuda_rc(fc_im2col_3x3_ctx(fc, pn_dit_cuda_buf(x), col, &e), "im2col_3x3") : -1;
            rc = rc ? rc : pn_dit_cuda_rc(fc_sgemm_nt_ctx(fc, col, wf, yv, nr * wo, out, K), "conv3x3 sgemm");
            fc_buffer_free_view(yv);
        }
        pn_dit_cuda_tmp_put(col, (size_t)K * rows_per * wo);
    }
    rc = rc ? rc : finish(yt, bias, y, (int)hwo, out);
    pn_dit_cuda_tmp_put(yt, (size_t)out * hwo);
    return rc;
}

static int cu_upsample2x(void *be, pn_dit_buf *y, const pn_dit_buf *x, int c, int h, int w) {
    (void)be;
    if (!y || !x || c < 1 || h < 1 || w < 1 || pn_dit_cuda_len(x) < (size_t)c * h * w ||
        pn_dit_cuda_len(y) < (size_t)c * 4 * h * w)
        return -1;
    return pn_dit_cuda_rc(fc_upsample2x_nearest_ctx(pn_dit_cuda_fc(), pn_dit_cuda_buf(x), pn_dit_cuda_buf(y), c, h, w),
                          "upsample2x_nearest");
}

static int cu_transpose(void *be, pn_dit_buf *y, const pn_dit_buf *x, int rows, int cols) {
    (void)be;
    if (!y || !x || x == y || rows < 1 || cols < 1 || pn_dit_cuda_len(x) < (size_t)rows * cols ||
        pn_dit_cuda_len(y) < (size_t)rows * cols)
        return -1;
    return pn_dit_cuda_rc(fc_voc_transpose_ctx(pn_dit_cuda_fc(), pn_dit_cuda_buf(x), pn_dit_cuda_buf(y), 1, rows, cols),
                          "transpose");
}

const zim_vae_ops *zim_vae_ops_cuda(void) {
    static const zim_vae_ops ops = { cu_group_norm, cu_conv2d, cu_upsample2x, cu_transpose };
    return pn_dit_cuda_fc() ? &ops : NULL;
}

/* The encoder's weights stay as the view holds them (Q8_0 matrices, F32 vectors), on the tables' context. */
int zim_te_cuda_attach(struct pn_model *te) {
    fc_cuda_ctx *fc = pn_dit_cuda_fc();
    size_t free0 = 0, free1 = 0, total = 0;
    pn_dit_cuda_mem(&free0, &total);
    if (!fc || !te || pn_llama_gpu_upload_rows(te, PN_LLAMA_GPU_NATIVE, fc) != 0 || !pn_llama_model_gpu_loaded(te))
        return -1;
    te->forward = pn_llama_forward_cuda;   /* pn_llama_hidden_rows on the die; the CPU forward has no matrices */
    pn_dit_cuda_mem(&free1, &total);
    fprintf(stderr, "zimage: text encoder on the die: %.0f MiB, %.0f of %.0f MiB free\n",
            (double)(free0 - free1) / 1048576.0, (double)free1 / 1048576.0, (double)total / 1048576.0);
    return 0;
}

#endif /* USE_CUDA */
