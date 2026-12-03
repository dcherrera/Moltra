/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_kv_rows.h
 * @brief THE VERIFY KV APPEND ROW BATCH: a speculative verify's K (then V) rows appended by one
 *        descriptor a position tile instead of one a row.
 *
 * A verify's rows 0..R-1 are positions base..base+R-1. The walk appends each with its own
 * descriptor; on a block-float cache every one of those is a partial append, so the memory
 * writer reads the packed tile, patches one row and writes it back, R times over the same
 * tiles. foundry's KV_APPEND already takes 1..32 rows with a free source row and position, as
 * long as neither range crosses a tile row (`ft_tt_op_kv_append_split()`), so the batch is
 * one descriptor, or two when the positions straddle a multiple of 32.
 *
 * EXACT: a packed face row is a function of that row's values alone (one exponent a face row,
 * foundry `ft_kv_bf_pack_tile_rows`), and kept rows are written back unchanged on both paths,
 * so the cache bytes after a verify are the walk's.
 *
 * Knob: `PN_TT_SPEC_KV_BATCH` (default on, card-gated; `0` = the per-row walk).
 *
 * @status None
 * @issues None
 * @todo None
 */
#ifndef PN_TT_KV_ROWS_H
#define PN_TT_KV_ROWS_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PN_TT_SPEC_KV_BATCH_ENV "PN_TT_SPEC_KV_BATCH"
/** Most descriptors one batch needs: R <= 32 rows from source row 0 cross at most one
 *  position tile boundary. */
#define PN_TT_KV_ROWS_MAX_PIECES 2u

/** One descriptor of a batch: rows [source_row0, +rows) to positions [position, +rows). */
typedef struct pn_tt_kv_rows_piece {
    uint32_t position;
    uint32_t source_row0;
    uint32_t rows;
} pn_tt_kv_rows_piece;

/**
 * Is the verify KV row batch on, for a `PN_TT_SPEC_KV_BATCH` value? DEFAULT ON (card-gated);
 * only a number parsing to 0 turns it off.
 *
 * Thread-safe: yes    Reentrant: yes    Signal-safe: yes
 */
bool pn_tt_spec_kv_batch_enabled(const char *value);

/**
 * The descriptors that append source rows [source_row0, +rows) at positions [first_position,
 * +rows): foundry's split rule (ft_tt_op_kv_append_split(), restated here so this file needs
 * no TT build), so every piece stays inside one tile row at both ends.
 *
 * @return 0 with `*out_count` pieces, or -1 for 0 rows, more than 32, or more pieces than
 *         `capacity`
 *
 * Thread-safe: yes    Reentrant: yes    Signal-safe: yes
 */
int pn_tt_kv_rows_plan(uint32_t first_position, uint32_t source_row0, uint32_t rows,
                       pn_tt_kv_rows_piece *out, uint32_t capacity, uint32_t *out_count);

#ifdef __cplusplus
}
#endif

#endif /* PN_TT_KV_ROWS_H */
