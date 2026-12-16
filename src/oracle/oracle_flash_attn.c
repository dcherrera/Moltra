/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   oracle_flash_attn.c
 * @brief  ggml CPU flash attention, one query row: the one_chunk and tiled kernels.
 *
 * Read from ggml-cpu ops.cpp at llama.cpp 74e7f44: ggml_compute_forward_flash_attn_ext_f16_
 * one_chunk and _tiled, with the scalar simd_gemm (no GGML_SIMD on the oracle build). F16's
 * vec_dot_type is F32 there, so both kernels keep q in f32.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "oracle_flash_attn.h"

#include <math.h>
#include <string.h>

#include "oracle_libm.h"
#include "oracle_ops.h"

#if defined(__FAST_MATH__)
#error "oracle_flash_attn.c must be built without -ffast-math (see ORACLE_CFLAGS)"
#endif

#define FA_TILE_KV 64

/* Online soft-max over the kept cells of [c0, c1): expf rescale on a new max, f32 V sums;
 * out is left unscaled (the caller divides by *S_out). */
static void fa_partial(int dim, int c0, int c1, const uint16_t *k, const uint16_t *v,
                       size_t stride, const uint8_t *keep, const float *q, float scale,
                       float *M_out, float *S_out, float *out) {
    float S = 0.0f, M = -INFINITY;
    for (int i = 0; i < dim; i++)
        out[i] = 0.0f;
    for (int c = c0; c < c1; c++) {
        if (!keep[c])
            continue;
        float s = pn_oracle_dot_f16_f32(dim, k + (size_t)c * stride, q);
        s = s * scale;
        s += 0.0f;
        const float Mold = M;
        float ms = 1.0f, vs = 1.0f;
        if (s > M) {
            M = s;
            ms = pn_oracle_expf(Mold - M);
            for (int i = 0; i < dim; i++)
                out[i] *= ms;
        } else {
            vs = pn_oracle_expf(s - M);
        }
        const uint16_t *vr = v + (size_t)c * stride;
        for (int i = 0; i < dim; i++)
            out[i] += pn_oracle_fp16_to_fp32(vr[i]) * vs;
        S = S * ms + vs;
    }
    *M_out = M;
    *S_out = S;
}

static void fa_one_chunk(int dim, int n_cells, const uint16_t *k, const uint16_t *v, size_t stride,
                         const uint8_t *keep, const float *q, float scale, float *out) {
    float M = 0.0f, S = 0.0f;
    fa_partial(dim, 0, n_cells, k, v, stride, keep, q, scale, &M, &S, out);
    const float inv = S == 0.0f ? 0.0f : 1.0f / S;
    for (int i = 0; i < dim; i++)
        out[i] *= inv;
}

void pn_oracle_flash_attn_row_split(int dim, int n_kv, int n_threads, int n_cells,
                                    const uint16_t *k, const uint16_t *v, size_t stride,
                                    const uint8_t *keep, const float *q, float scale, float *out) {
    const int chunk = (n_kv + n_threads - 1) / n_threads;
    float part[1024];
    float M = -INFINITY, S = 0.0f;
    for (int i = 0; i < dim; i++)
        out[i] = 0.0f;
    for (int t = 0; t < n_threads && dim <= 1024; t++) {
        const int c0 = t * chunk, c1 = c0 + chunk < n_cells ? c0 + chunk : n_cells;
        if (c0 >= n_kv || c0 >= c1)
            continue;   /* past the view, or only masked cells: S = 0, skipped */
        float Mc = 0.0f, Sc = 0.0f;
        fa_partial(dim, c0, c1, k, v, stride, keep, q, scale, &Mc, &Sc, part);
        if (Sc == 0.0f)
            continue;
        const float Mn = fmaxf(M, Mc);
        const float so = pn_oracle_expf(M - Mn), sn = pn_oracle_expf(Mc - Mn);
        for (int i = 0; i < dim; i++)
            out[i] = out[i] * so + part[i] * sn;
        S = S * so + Sc * sn;
        M = Mn;
    }
    if (S != 0.0f) {
        const float inv = 1.0f / S;
        for (int i = 0; i < dim; i++)
            out[i] *= inv;
    }
}

/* ggml_vec_soft_max_f32 on a whole number of SSE2 vectors (a tile row): exp in place. */
static double soft_max_lanes(int n, float *x, float max) {
    double sum = 0.0;
    for (int i = 0; i < n; i += 4) {
        for (int l = 0; l < 4; l++)
            x[i + l] = pn_oracle_vexpf(x[i + l] - max);
        sum += (double)((x[i] + x[i + 1]) + (x[i + 2] + x[i + 3]));
    }
    return sum;
}

/* One tile of 64 cells: scores (scalar gemm, f32 sums from 0), mask, soft-max, V gemm. */
static void fa_tile(int dim, int c0, int n_tile, const uint16_t *k, const uint16_t *v,
                    size_t stride, const uint8_t *keep, const float *q, float scale, float *S,
                    float *M, float *out) {
    float kq[FA_TILE_KV];
    for (int t = 0; t < FA_TILE_KV; t++) {
        float sum = 0.0f;
        for (int d = 0; t < n_tile && d < dim; d++)
            sum += q[d] * pn_oracle_fp16_to_fp32(k[(size_t)(c0 + t) * stride + d]);
        kq[t] = sum * scale;
    }
    float tile_max = -INFINITY;
    for (int t = 0; t < FA_TILE_KV; t++) {
        kq[t] = t < n_tile ? kq[t] + (keep[c0 + t] ? 0.0f : -INFINITY) : -INFINITY;
        tile_max = tile_max > kq[t] ? tile_max : kq[t];
    }
    if (tile_max == -INFINITY)
        return;
    const float Mold = *M, Mnew = fmaxf(Mold, tile_max);
    if (Mnew > Mold) {
        const float ms = pn_oracle_expf(Mold - Mnew);
        for (int i = 0; i < dim; i++)
            out[i] *= ms;
        *S *= ms;
    }
    *M = Mnew;
    *S = (float)((double)*S + soft_max_lanes(FA_TILE_KV, kq, Mnew));
    for (int i = 0; i < dim; i++) {
        float sum = out[i];
        for (int t = 0; t < n_tile; t++)
            sum += kq[t] * pn_oracle_fp16_to_fp32(v[(size_t)(c0 + t) * stride + i]);
        out[i] = sum;
    }
}

void pn_oracle_flash_attn_row(pn_oracle_fa_kernel kernel, int dim, int n_cells, const uint16_t *k,
                              const uint16_t *v, size_t stride, const uint8_t *keep, const float *q,
                              float scale, float *out) {
    if (kernel == PN_ORACLE_FA_ONE_CHUNK) {
        fa_one_chunk(dim, n_cells, k, v, stride, keep, q, scale, out);
        return;
    }
    float S = 0.0f, M = -INFINITY;
    for (int i = 0; i < dim; i++)
        out[i] = 0.0f;
    for (int c0 = 0; c0 < n_cells; c0 += FA_TILE_KV) {
        const int n_tile = n_cells - c0 < FA_TILE_KV ? n_cells - c0 : FA_TILE_KV;
        fa_tile(dim, c0, n_tile, k, v, stride, keep, q, scale, &S, &M, out);
    }
    const float inv = S == 0.0f ? 0.0f : 1.0f / S;
    for (int i = 0; i < dim; i++)
        out[i] *= inv;
}
