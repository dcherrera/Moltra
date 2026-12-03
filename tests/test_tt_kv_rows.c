/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_tt_kv_rows.c
 * @brief The verify KV append row batch (pn_tt_kv_rows.h): the knob, and the descriptor plan
 *        against the row-by-row walk on a host model of the cache. No card.
 *
 *   1. Knob: default on; only `0` off.
 *   2. Plan: for every base position 0..95 and 1..8 rows, foundry's own split piece for piece;
 *      the pieces cover (base+r, row r) exactly once, each piece inside one tile row at both ends, one piece when the rows fit
 *      the position tile and two when they straddle it; refusals for 0 / 33 rows and a
 *      capacity too small.
 *   3. Model: a cache of 128 positions, every row a distinct value; the walk (one row a
 *      descriptor) and the batch leave it byte-identical; the shift red (source row 1) DIFFERS.
 *
 * Build: `make tests/test_tt_kv_rows` (in `make test`; no USE_TT, no card).
 *
 * @status None
 * @issues None
 * @todo None
 */

#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../src/accel/tt/pn_tt_kv_rows.h"
#include "tt/ft_tt_device.h"
#include "tt/ft_tt_op_dispatch.h"
#include "tt/ft_tt_op_memory.h"

#define CACHE_POSITIONS 128u
#define SOURCE_ROWS 32u

static int g_checks, g_failures;

/* ft_tt_op_memory.c's CB placement is never called here; these keep the link to its split. */
int ft_tt_op_cb_place(const ft_tt_op_cb_request *requests, unsigned count,
                      ft_tt_launch_cb_entry *out_entries, void *buffer, size_t buffer_bytes,
                      uint64_t *out_mask)
{
    (void)requests, (void)count, (void)out_entries, (void)buffer, (void)buffer_bytes;
    (void)out_mask;
    return FT_TT_EINVAL;
}

const ft_tt_launch_cb_entry *ft_tt_op_cb_find(const ft_tt_launch_cb_entry *entries,
                                              unsigned count, unsigned index)
{
    (void)entries, (void)count, (void)index;
    return NULL;
}

/* ft_tt_op_memory.c logs a refusal through the device file; this keeps the link pure. */
void ft_tt_log_error(const char *fmt, ...)
{
    va_list args;

    va_start(args, fmt);
    vfprintf(stderr, fmt, args);
    va_end(args);
    fputc('\n', stderr);
}

static void check(bool ok, const char *what)
{
    g_checks++;
    if (!ok) {
        g_failures++;
        printf("FAIL %s\n", what);
    }
}

static void test_knob(void)
{
    printf("knob: default on\n");
    check(pn_tt_spec_kv_batch_enabled(NULL) && pn_tt_spec_kv_batch_enabled(""),
          "PN_TT_SPEC_KV_BATCH unset or empty is on (default on)");
    check(!pn_tt_spec_kv_batch_enabled("0"), "PN_TT_SPEC_KV_BATCH=0 is off");
    check(pn_tt_spec_kv_batch_enabled("1"), "PN_TT_SPEC_KV_BATCH=1 is on");
}

/** Do the pieces cover (base + r, r) for r < rows exactly once, each inside one tile row? */
static bool plan_covers(const pn_tt_kv_rows_piece *pieces, uint32_t count, uint32_t base,
                        uint32_t rows)
{
    uint32_t seen[SOURCE_ROWS];
    uint32_t index, r;

    memset(seen, 0, sizeof(seen));
    for (index = 0; index < count; index++) {
        const pn_tt_kv_rows_piece *piece = &pieces[index];

        if (piece->rows == 0u || piece->position % 32u + piece->rows > 32u ||
            piece->source_row0 % 32u + piece->rows > 32u ||
            piece->position - piece->source_row0 != base)
            return false;
        for (r = 0; r < piece->rows; r++)
            if (piece->source_row0 + r >= SOURCE_ROWS || seen[piece->source_row0 + r]++ != 0u)
                return false;
    }
    for (r = 0; r < rows; r++)
        if (seen[r] != 1u)
            return false;
    return true;
}

static void test_plan(void)
{
    pn_tt_kv_rows_piece pieces[PN_TT_KV_ROWS_MAX_PIECES];
    uint32_t base, rows, count;
    bool covers = true, counts = true;

    printf("plan: every base 0..95, 1..8 rows\n");
    for (base = 0; base < 96u; base++)
        for (rows = 1; rows <= 8u; rows++) {
            if (pn_tt_kv_rows_plan(base, 0u, rows, pieces, PN_TT_KV_ROWS_MAX_PIECES,
                                   &count) != 0) {
                covers = false;
                continue;
            }
            if (!plan_covers(pieces, count, base, rows))
                covers = false;
            if (count != (base % 32u + rows <= 32u ? 1u : 2u))
                counts = false;
        }
    check(covers, "the pieces cover (base+r, row r) once each, inside one tile row");
    {
        uint32_t fp[4], fr[4], fc[4], fcount, row0, index;
        bool agrees = true;

        for (base = 0; base < 96u; base++)
            for (row0 = 0; row0 < 3u; row0++)
                for (rows = 1; rows <= 8u; rows++) {
                    if (ft_tt_op_kv_append_split(base, rows, row0, fp, fr, fc, 4u, &fcount) !=
                            FT_TT_OK ||
                        pn_tt_kv_rows_plan(base, row0, rows, pieces, PN_TT_KV_ROWS_MAX_PIECES,
                                           &count) != 0 ||
                        count != fcount) {
                        agrees = false;
                        continue;
                    }
                    for (index = 0; index < count; index++)
                        if (pieces[index].position != fp[index] ||
                            pieces[index].source_row0 != fr[index] || pieces[index].rows != fc[index])
                            agrees = false;
                }
        check(agrees, "the plan is foundry's ft_tt_op_kv_append_split, piece for piece");
    }
    check(counts, "one piece inside a position tile, two across a boundary");
    check(pn_tt_kv_rows_plan(30u, 0u, 4u, pieces, PN_TT_KV_ROWS_MAX_PIECES, &count) == 0 &&
              count == 2u && pieces[0].position == 30u && pieces[0].rows == 2u &&
              pieces[1].position == 32u && pieces[1].source_row0 == 2u && pieces[1].rows == 2u,
          "base 30, 4 rows: [30,32) from rows 0-1, [32,34) from rows 2-3");
    check(pn_tt_kv_rows_plan(5u, 0u, 0u, pieces, PN_TT_KV_ROWS_MAX_PIECES, &count) != 0,
          "0 rows refused");
    check(pn_tt_kv_rows_plan(0u, 0u, 33u, pieces, PN_TT_KV_ROWS_MAX_PIECES, &count) != 0,
          "33 rows refused");
    check(pn_tt_kv_rows_plan(30u, 0u, 4u, pieces, 1u, &count) != 0,
          "two pieces into a one-piece capacity refused");
}

/** Row `row` of position `position`'s source: a distinct value per (row, salt). */
static uint32_t source_value(uint32_t row, uint32_t salt)
{
    return 0x1000u * salt + row + 1u;
}

/** The walk: one append a row, row r at base + r. */
static void walk(uint32_t *cache, uint32_t base, uint32_t rows, uint32_t salt)
{
    uint32_t r;

    for (r = 0; r < rows; r++)
        cache[base + r] = source_value(r, salt);
}

/** The batch: the plan's pieces, each a run of rows. false = refused. */
static bool batch(uint32_t *cache, uint32_t base, uint32_t row0, uint32_t rows, uint32_t salt)
{
    pn_tt_kv_rows_piece pieces[PN_TT_KV_ROWS_MAX_PIECES];
    uint32_t count, index, r;

    if (pn_tt_kv_rows_plan(base, row0, rows, pieces, PN_TT_KV_ROWS_MAX_PIECES, &count) != 0)
        return false;
    for (index = 0; index < count; index++)
        for (r = 0; r < pieces[index].rows; r++)
            cache[pieces[index].position + r] =
                source_value(pieces[index].source_row0 + r, salt);
    return true;
}

static void test_model(void)
{
    uint32_t walked[CACHE_POSITIONS], batched[CACHE_POSITIONS];
    uint32_t base, rows, salt = 1u;
    bool same = true, red_differs = true;

    printf("model: batch == walk on a cache, every base and 2..8 rows\n");
    for (base = 0; base + 8u < CACHE_POSITIONS; base++)
        for (rows = 2; rows <= 8u; rows++, salt++) {
            memset(walked, 0, sizeof(walked));
            memset(batched, 0, sizeof(batched));
            walk(walked, base, rows, salt);
            if (!batch(batched, base, 0u, rows, salt) ||
                memcmp(walked, batched, sizeof(walked)) != 0)
                same = false;
            memset(batched, 0, sizeof(batched));
            if (batch(batched, base, 1u, rows, salt) &&
                memcmp(walked, batched, sizeof(walked)) == 0)
                red_differs = false;
        }
    check(same, "the batch leaves the walk's cache, byte for byte");
    check(red_differs, "the shift red (source row 1) DIFFERS");
}

int main(void)
{
    test_knob();
    test_plan();
    test_model();
    printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
