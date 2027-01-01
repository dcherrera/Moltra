/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_ops_cuda_conv.c
 * @brief  The CUDA vocoder table's GEMM convolutions: conv1d as im2col of the channel-first x -> cuBLAS straight
 *         into the channel-first y -> bias (where the PTX has fc_im2col_1d_cf; else, or PN_VOC_CUDA_CONV_ROWS=1,
 *         transpose -> im2col -> cuBLAS -> bias -> transpose: the same bits), conv_transpose1d as transpose ->
 *         cuBLAS -> col2im (+ bias) -> transpose (vocoder_ops_cuda.h). groups 1 only; the direct kernels cover the
 *         rest.
 * @status complete
 * @issues None
 * @todo   None
 *
 * Tensors are channel-first [B][C][T]; Foundry's row im2col / col2im and cuBLAS work on time-major rows, hence
 * the transposes on the conv_transpose path and the old conv path. cuBLAS's reduction order
 * is its own, so these paths are not bit-exact with the direct kernels (error bounded like any
 * f32 GEMM; the CPU parity test bounds it). im2col runs in row chunks of at most
 * VC_COL_FLOATS floats.
 */
#ifdef USE_CUDA

#include <stdlib.h>
#include <string.h>

#include "vocoder_ops_cuda_internal.h"

#ifndef VC_RED
#define VC_RED 0   /* red mutations for tests/test_vocoder_ops_cuda.c */
#endif
#define VC_COL_FLOATS ((size_t)16 << 20)   /* 64 MB of im2col rows at a time */

int vc_conv_mode(void)   /* read every call, so a test can switch paths */
{
    const char *e = getenv("PN_VOC_CUDA_CONV");
    return e && !strcmp(e, "direct") ? VC_CONV_DIRECT : e && !strcmp(e, "gemm") ? VC_CONV_GEMM : VC_CONV_AUTO;
}

/* x [C][T] of batch b -> xt [T][C]. */
static int to_rows(fc_buffer *x, size_t off, fc_buffer *xt, int C, int T)
{
    fc_buffer *v = fc_buffer_offset_view(x, off * sizeof(float));
    int rc = v ? fc_voc_transpose_ctx(vc_g.fc, v, xt, 1, C, T) : -1;
    vc_put(v);
    vc_rc(rc, "conv gemm: transpose in");
    return rc;
}

/* yt [T][C] -> y [C][T] of batch b. */
static int from_rows(fc_buffer *yt, fc_buffer *y, size_t off, int C, int T)
{
    fc_buffer *v = fc_buffer_offset_view(y, off * sizeof(float));
    int rc = v ? fc_voc_transpose_ctx(vc_g.fc, yt, v, 1, T, C) : -1;
    vc_put(v);
    vc_rc(rc, "conv gemm: transpose out");
    return rc;
}

/* Channel-first: im2col straight from x [C][T] (fc_im2col_1d_cf) and the GEMM straight into y [Cout][T] (ldc T), the
 * bias a per-channel add after: no transposes and no copy of x or y in scratch, the same bits as the time-major path
 * (Foundry's test_dit_audio). */
static int conv1d_gemm_cf(const fc_voc_conv1d_shape *s, fc_buffer *x, fc_buffer *w, fc_buffer *bias, fc_buffer *y,
                          int chunk)
{
    const size_t ck = (size_t)s->Cin * s->K;
    fc_buffer *col = vc_tmp((size_t)chunk * ck);
    int rc = col ? 0 : -1;
    fc_conv1d_shape is = { s->T_in, s->Cin, s->K, s->stride, s->pad_left, s->dilation, s->T_in };
    for (int b = 0; rc == 0 && b < s->B; b++) {
        fc_buffer *xb = fc_buffer_offset_view(x, (size_t)b * s->Cin * s->T_in * sizeof(float));
        rc = xb ? 0 : -1;
        for (int t0 = 0; rc == 0 && t0 < s->T_out; t0 += chunk) {
            int n = s->T_out - t0 < chunk ? s->T_out - t0 : chunk;
            fc_buffer *yv = fc_buffer_offset_view(y, ((size_t)b * s->Cout * s->T_out + (size_t)t0) * sizeof(float));
            rc = fc_im2col_1d_cf_ctx(vc_g.fc, xb, col, &is, t0, n);
            vc_rc(rc, "conv gemm: im2col");
            if (rc == 0 && yv) {
#if VC_RED == 9
                rc = fc_sgemm_nn_ctx(vc_g.fc, w, (int)ck, col, n, yv, n, s->Cout, n, (int)ck);   /* red: ldc n */
#else
                rc = fc_sgemm_nn_ctx(vc_g.fc, w, (int)ck, col, n, yv, s->T_out, s->Cout, n, (int)ck);
#endif
                vc_rc(rc, "conv gemm: cuBLAS");
            }
            rc = yv ? rc : -1;
            vc_put(yv);
        }
        vc_put(xb);
        if (rc == 0 && bias) {
            fc_buffer *yb = fc_buffer_offset_view(y, (size_t)b * s->Cout * s->T_out * sizeof(float));
            rc = yb ? fc_voc_channel_affine_ctx(vc_g.fc, yb, yb, NULL, bias, 1, s->Cout, s->T_out) : -1;
            vc_rc(rc, "conv gemm: bias");
            vc_put(yb);
        }
    }
    vc_tmp_put(col, (size_t)chunk * ck);
    return rc;
}

/* PN_VOC_CUDA_CONV_ROWS=1: the time-major path even where the channel-first one runs (a measurement arm; the tests
 * compare the two). Read every call. */
static int rows_forced(void)
{
    const char *e = getenv("PN_VOC_CUDA_CONV_ROWS");
    return e && e[0] == '1';
}

int vc_conv1d_gemm(const fc_voc_conv1d_shape *s, fc_buffer *x, fc_buffer *w, fc_buffer *bias,
                   fc_buffer *y)
{
    size_t ck = (size_t)s->Cin * s->K;
    int chunk = (int)(VC_COL_FLOATS / ck);
    if (chunk > s->T_out)
        chunk = s->T_out;
    if (chunk < 1)
        return 1;
    if (fc_im2col_1d_cf_available_ctx(vc_g.fc) && ck <= 65535 && !rows_forced())
        return conv1d_gemm_cf(s, x, w, bias, y, chunk);
    fc_buffer *xt = vc_tmp((size_t)s->T_in * s->Cin), *col = vc_tmp((size_t)chunk * ck);
    fc_buffer *yt = vc_tmp((size_t)s->T_out * s->Cout);
    int rc = xt && col && yt ? 0 : -1;
#if VC_RED == 5
    fc_conv1d_shape is = { s->T_in, s->Cin, s->K, s->stride, s->pad_left + 1, s->dilation, s->Cin };   /* red */
#else
    fc_conv1d_shape is = { s->T_in, s->Cin, s->K, s->stride, s->pad_left, s->dilation, s->Cin };
#endif
    for (int b = 0; rc == 0 && b < s->B; b++) {
        rc = to_rows(x, (size_t)b * s->Cin * s->T_in, xt, s->Cin, s->T_in);
        for (int t0 = 0; rc == 0 && t0 < s->T_out; t0 += chunk) {
            int n = s->T_out - t0 < chunk ? s->T_out - t0 : chunk;
            fc_buffer *yv = fc_buffer_offset_view(yt, (size_t)t0 * s->Cout * sizeof(float));
            rc = fc_im2col_1d_ctx(vc_g.fc, xt, col, &is, t0, n);
            vc_rc(rc, "conv gemm: im2col");
            if (rc == 0 && yv) {
                rc = fc_sgemm_nt_ctx(vc_g.fc, col, w, yv, n, s->Cout, (int)ck);
                vc_rc(rc, "conv gemm: cuBLAS");
            }
            rc = yv ? rc : -1;
            vc_put(yv);
        }
        if (rc == 0 && bias) {
            rc = fc_bias_add_nx_ctx(vc_g.fc, yt, bias, s->T_out, s->Cout, 1);
            vc_rc(rc, "conv gemm: bias");
        }
        if (rc == 0)
            rc = from_rows(yt, y, (size_t)b * s->Cout * s->T_out, s->Cout, s->T_out);
    }
    vc_tmp_put(xt, (size_t)s->T_in * s->Cin);
    vc_tmp_put(col, (size_t)chunk * ck);
    vc_tmp_put(yt, (size_t)s->T_out * s->Cout);
    return rc;
}

int vc_convt1d_gemm(const fc_voc_conv1d_shape *s, fc_buffer *x, fc_buffer *w, fc_buffer *bias,
                    fc_buffer *y)
{
    /* col2im covers any output window inside the full length: PyTorch's padding, and a causal
     * convolution's right trim (t_out = T_in * stride); not output_padding */
    const int full = (s->T_in - 1) * s->stride - s->pad_left + s->K;
    if (s->T_out < 1 || s->T_out > full)
        return 1;   /* not this path */
#if VC_RED == 8
    const int rows = s->T_out < full - s->pad_left ? s->T_out - 1 : s->T_out;   /* red: a trimmed one short */
#else
    const int rows = s->T_out;
#endif
    size_t nk = (size_t)s->Cout * s->K;
    /* Y for the input frames a window of output rows reads, VC_COL_FLOATS at a time (a whole-tile Y is twice the
     * output); one window when it all fits, or with PN_VOC_CUDA_CONVT_WHOLE=1 (the tests compare the two) */
    int in_cap = (int)(VC_COL_FLOATS / nk), n_out = rows;
    const char *whole = getenv("PN_VOC_CUDA_CONVT_WHOLE");
    if (in_cap < s->T_in && !(whole && whole[0] == '1') &&
        (in_cap - (s->K + s->stride - 1) / s->stride - 2) * s->stride >= 1)
        n_out = (in_cap - (s->K + s->stride - 1) / s->stride - 2) * s->stride;
    else
        in_cap = s->T_in;
    fc_buffer *xt = vc_tmp((size_t)s->T_in * s->Cin), *ym = vc_tmp((size_t)in_cap * nk);
    fc_buffer *yt = vc_tmp((size_t)s->T_out * s->Cout);
    int rc = xt && ym && yt ? 0 : -1;
    fc_convt1d_shape cs = { s->T_in, s->Cout, s->K, s->stride, s->pad_left, (int)nk, s->Cout };
    for (int b = 0; rc == 0 && b < s->B; b++) {
        rc = to_rows(x, (size_t)b * s->Cin * s->T_in, xt, s->Cin, s->T_in);
#if VC_RED == 10
        for (int t0 = 0; rc == 0 && t0 < rows; t0 += n_out + (n_out < rows)) {   /* red: a row skipped a window */
#else
        for (int t0 = 0; rc == 0 && t0 < rows; t0 += n_out) {
#endif
            const int n = rows - t0 < n_out ? rows - t0 : n_out;
            int first, last;
            fc_col2im_1d_rows(t0, n, s->T_in, s->K, s->stride, s->pad_left, &first, &last);
            if (first > last)   /* rows no input frame reaches: col2im writes the bias alone */
                first = 0, last = 0;
            const int m = last - first + 1;
            fc_buffer *xv = m <= in_cap ? fc_buffer_offset_view(xt, (size_t)first * s->Cin * sizeof(float)) : NULL;
            /* Y [m][Cout K] = xt [first, last][Cin] x W [Cin][Cout K] */
            rc = xv ? fc_sgemm_nn_ctx(vc_g.fc, xv, s->Cin, w, (int)nk, ym, (int)nk, m, (int)nk, s->Cin) : -1;
            vc_rc(rc, "conv_t gemm: cuBLAS");
            vc_put(xv);
            if (rc == 0) {
                rc = fc_col2im_1d_ctx(vc_g.fc, ym, bias, yt, &cs, t0, n, first, m);
                vc_rc(rc, "conv_t gemm: col2im");
            }
        }
        if (rc == 0)
            rc = from_rows(yt, y, (size_t)b * s->Cout * s->T_out, s->Cout, s->T_out);
    }
    vc_tmp_put(xt, (size_t)s->T_in * s->Cin);
    vc_tmp_put(ym, (size_t)in_cap * nk);
    vc_tmp_put(yt, (size_t)s->T_out * s->Cout);
    return rc;
}

#endif /* USE_CUDA */
