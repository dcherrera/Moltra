/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_ops_cuda_internal.h
 * @brief  Shared state of the CUDA vocoder op table (vocoder_ops_cuda.c, vocoder_ops_cuda_dsp.c).
 * @status complete
 * @issues None
 * @todo   None
 */
#ifndef PN_MODELS_VOCODER_OPS_CUDA_INTERNAL_H
#define PN_MODELS_VOCODER_OPS_CUDA_INTERNAL_H

#ifdef USE_CUDA

#include <stddef.h>
#include <stdint.h>

#include "cuda/fc_cuda.h"
#include "vocoder_ops.h"

/* One device allocation behind its synthetic address range [base, base + bytes). */
typedef struct {
    uintptr_t base;
    size_t bytes;
    fc_buffer *buf;
    size_t cls;                /* the buffer's real size (its cache class) */
} vc_alloc;

/* A freed buffer kept for reuse (cudaFree synchronises the device and cuMemAlloc is slow; the
 * models allocate around nearly every op). */
typedef struct {
    size_t cls;
    fc_buffer *buf;
} vc_cached;

typedef struct {
    fc_cuda_ctx *fc;
    int device;                /* the CUDA device fc was made on (valid when fc is set) */
    vc_alloc *allocs;          /* sorted by base (bases only grow) */
    size_t n_allocs, cap_allocs;
    uintptr_t next_base;
    size_t bytes, peak;
    vc_cached *cache;
    size_t n_cache, cap_cache, cache_bytes;
    size_t cache_max;          /* bytes of freed buffers kept (PN_VOC_CUDA_CACHE_MB, default 2 GiB) */
    unsigned long long launches;
    int failed;
    char err[256];
    /* scratch, grown on demand */
    fc_buffer *scratch_a, *scratch_b;
    size_t scratch_a_n, scratch_b_n;
    fc_buffer *window;         /* periodic Hann of window_n */
    int window_n;
    fc_buffer *cu;             /* attention window bounds {0, cu_t} (ints) */
    int cu_t;
    /* PN_VOC_CUDA_PROFILE=1: every launch synced, wall time per op (vc_rc's name) */
    int prof;
    double prof_last;
    struct { const char *what; unsigned long long calls; double s; } prof_ops[64];
    int n_prof;
} vc_state;

extern vc_state vc_g;

/* A view of the device memory behind p (count floats from p): NULL (and the error set) when
 * p is not inside one allocation. Free with vc_put. */
fc_buffer *vc_view(const pn_vbuf *p, size_t count, const char *what);
fc_buffer *vc_view_opt(const pn_vbuf *p, size_t count, const char *what, int *bad);
void vc_put(fc_buffer *v);
/* Record the first failure (printf format). */
void vc_fail(const char *fmt, ...);
/* rc of a foundry launch: counts it, records a failure. */
void vc_rc(int rc, const char *what);
/* Scratch of n floats (a or b), contents not kept; NULL on failure. */
fc_buffer *vc_scratch(int which, size_t n);
/* The periodic Hann window of n on the die (cached for the last n). */
fc_buffer *vc_hann(int n);

/* A device buffer of at least n floats from the cache (contents not kept), and back. */
fc_buffer *vc_tmp(size_t n);
void vc_tmp_put(fc_buffer *b, size_t n);

/* vocoder_ops_cuda_conv.c: PN_VOC_CUDA_CONV=direct|gemm (default auto) and the GEMM convolutions
 * (groups 1). 0 when done, 1 when the shape is not for this path (run the direct kernel), -1 on
 * a failure (the error is set). */
#define VC_CONV_AUTO 0
#define VC_CONV_DIRECT 1
#define VC_CONV_GEMM 2
int vc_conv_mode(void);
int vc_conv1d_gemm(const fc_voc_conv1d_shape *s, fc_buffer *x, fc_buffer *w, fc_buffer *bias,
                   fc_buffer *y);
int vc_convt1d_gemm(const fc_voc_conv1d_shape *s, fc_buffer *x, fc_buffer *w, fc_buffer *bias,
                    fc_buffer *y);

/* vocoder_ops_cuda_dsp.c */
void vc_lstm_seq(int t, int hidden, int reverse, const pn_vbuf *gates_x, const pn_vbuf *w_hh,
                 pn_vbuf *y, int out_row);
void vc_attn(const pn_voc_attn *p, const pn_vbuf *q, const pn_vbuf *k, const pn_vbuf *v,
             const pn_vbuf *bias, pn_vbuf *out);
void vc_transpose(int batch, int rows, int cols, const pn_vbuf *x, pn_vbuf *y);
void vc_upsample_nearest(int rows, int t_in, int factor, const pn_vbuf *x, pn_vbuf *y);
void vc_interp_linear(int rows, int t_in, int t_out, const pn_vbuf *x, pn_vbuf *y);
void vc_pad_reflect(int rows, int t, int left, int right, const pn_vbuf *x, pn_vbuf *y);
void vc_concat_rows(int batch, int rows1, int rows2, int t, const pn_vbuf *x1, const pn_vbuf *x2,
                    pn_vbuf *y);
void vc_sinegen(const pn_voc_sinegen *p, const pn_vbuf *f0, const pn_vbuf *phases,
                const pn_vbuf *noise, const pn_vbuf *merge_w, float merge_b, pn_vbuf *out,
                pn_vbuf *uv);
void vc_stft_mag_phase(int batch, int n_fft, int hop, int t, const pn_vbuf *x, pn_vbuf *mag,
                       pn_vbuf *phase);
void vc_istft_head(const pn_voc_istft *p, const pn_vbuf *x, pn_vbuf *y);

#endif /* USE_CUDA */
#endif /* PN_MODELS_VOCODER_OPS_CUDA_INTERNAL_H */
