/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   oracle_flash_attn.h
 * @brief  ggml's CPU flash attention (f16 K/V cache, 0 / -inf mask) for one query row.
 *
 * ggml_compute_forward_flash_attn_ext_f16 picks its kernel per call, and the kernels round
 * differently: the tiled kernel when the ubatch has >= 64 query rows (GGML_FA_TILE_Q), the
 * one_chunk kernel otherwise, and for a one-row ubatch over >= 512 KV cells the split-KV
 * kernel (its result depends on llama.cpp's thread count). Each query row's result depends
 * only on its own row, so a caller that knows llama.cpp's ubatch split and threads
 * reproduces it token by token.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PANTHEON_ORACLE_FLASH_ATTN_H
#define PANTHEON_ORACLE_FLASH_ATTN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Which ggml CPU flash-attention kernel produced the reference. */
typedef enum {
    PN_ORACLE_FA_ONE_CHUNK = 0,   /* ubatch < 64 query rows: online soft-max per cell */
    PN_ORACLE_FA_TILED = 1,       /* ubatch >= 64 query rows: 64-cell tiles, v_expf soft-max */
} pn_oracle_fa_kernel;

/** Rows of a query tile in ggml's tiled kernel (GGML_FA_TILE_Q): a ubatch this big tiles. */
#define PN_ORACLE_FA_TILE_Q 64

/**
 * One query row (one head) over cells 0 .. n_cells - 1 of an f16 K/V cache; cells with
 * keep[c] == 0 carry a -inf mask.
 *
 * @param k, v      cell c's row at k + c * stride (head offset already applied)
 * @param q         [dim] f32 query (both kernels dot the f16 K row against f32 q)
 * @param out       [dim]
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
void pn_oracle_flash_attn_row(pn_oracle_fa_kernel kernel, int dim, int n_cells, const uint16_t *k,
                              const uint16_t *v, size_t stride, const uint8_t *keep, const float *q,
                              float scale, float *out);

/** KV cells from which a one-row ubatch takes ggml's split-KV kernel. */
#define PN_ORACLE_FA_SPLIT_KV_MIN 512

/**
 * The split-KV kernel of a one-row ubatch: the n_kv cells of the cache view cut into
 * ceil(n_kv / n_threads)-cell chunks, one_chunk partials (max, sum, unscaled V) per chunk,
 * merged in chunk order with expf rescales, then divided by the sum. Cells past n_cells
 * are masked. With one thread it equals the one_chunk kernel.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
void pn_oracle_flash_attn_row_split(int dim, int n_kv, int n_threads, int n_cells,
                                    const uint16_t *k, const uint16_t *v, size_t stride,
                                    const uint8_t *keep, const float *q, float scale, float *out);

#ifdef __cplusplus
}
#endif

#endif /* PANTHEON_ORACLE_FLASH_ATTN_H */
