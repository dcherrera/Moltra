/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_kv_rows.c
 * @brief The verify KV append row batch (pn_tt_kv_rows.h): the knob and the descriptor plan.
 *
 * @status None
 * @issues None
 * @todo None
 */

#include "pn_tt_kv_rows.h"

#include <stdlib.h>

/** Rows of one tile: foundry's KV_APPEND ranges may not cross it (FT_TT_OP_MEMORY_MAX_ROWS). */
#define KV_ROWS_TILE 32u

bool pn_tt_spec_kv_batch_enabled(const char *value)
{
    char *end = NULL;
    unsigned long parsed;

    if (!value || !*value)
        return true;
    parsed = strtoul(value, &end, 0);
    return end == value || *end != '\0' || parsed != 0ul;
}

int pn_tt_kv_rows_plan(uint32_t first_position, uint32_t source_row0, uint32_t rows,
                       pn_tt_kv_rows_piece *out, uint32_t capacity, uint32_t *out_count)
{
    uint32_t count = 0u;

    if (!out || !out_count || rows == 0u || rows > KV_ROWS_TILE)
        return -1;
    /* foundry's split rule (ft_tt_op_kv_append_split(), checked against it by the host test):
     * each piece runs to the nearer tile-row end of its source rows and of its positions. */
    while (rows > 0u) {
        const uint32_t position_room = KV_ROWS_TILE - first_position % KV_ROWS_TILE;
        const uint32_t source_room = KV_ROWS_TILE - source_row0 % KV_ROWS_TILE;
        uint32_t piece = position_room < source_room ? position_room : source_room;

        if (piece > rows)
            piece = rows;
        if (count == capacity)
            return -1;
        out[count].position = first_position;
        out[count].source_row0 = source_row0;
        out[count].rows = piece;
        count++;
        first_position += piece;
        source_row0 += piece;
        rows -= piece;
    }
    *out_count = count;
    return 0;
}
