/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_tt_moe_split.c
 * @brief The MoE expert stacks split over DRAM banks (PN_TT_MOE_EXPERT_BANKS), no card. A host device (the
 *   production allocator over eight banks, the bulk writes recorded) places a small NVFP4 layer; every tile is
 *   then read back at the address the expert readers compute from the descriptor the issue path builds
 *   (pn_tt_moe_stack_locate: B base + expert x stride + column x Kt tiles + k tiles, the gate/up EPILOGUE's
 *   up offset a2) and must be the tile the artifact holds there:
 *   - gate/up: every expert, pair, gate and up column, K tile, from a descriptor starting at any pair;
 *   - down: every expert, column, K tile, from a descriptor starting at any column;
 *   - split: the parts sit in distinct banks, a run never leaves its part, the stride is the layer's / parts;
 *   - whole (PN_TT_MOE_EXPERT_BANKS unset or 0): the one-bank layout as before.
 * One parts value a process (the knob is read once): the default run sets 6; run it again with
 * PN_TT_MOE_EXPERT_BANKS=0 / 3. RED: PN_TT_RED=moe_split_swap (a part's gate and up columns trade places) must
 * fail. Needs USE_TT=1, NOT a card.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef USE_TT

#include "../src/accel/tt/pn_tt_device_internal.h"
#include "../src/accel/tt/pn_tt_moe.h"
#include "tt/ft_tt_buffer.h"

#define BANKS 8u
#define EXPERTS 5u
#define PAIRS 6u /* gate/up: 12 columns, down: 12 columns, so 2, 3 and 6 parts divide both */
#define GATE_KT 4u
#define DOWN_KT 2u
#define DOWN_NT 12u
#define TILE 576u
#define MAX_WRITES 4096u

static int g_checks, g_failures;

static void check(bool ok, const char *what)
{
    g_checks++;
    if (!ok) {
        g_failures++;
        printf("FAIL %s\n", what);
    }
}

/** The bulk writes as recorded: (x, y, address, bytes) and a copy. */
static struct {
    uint16_t x, y;
    uint64_t address;
    size_t bytes;
    unsigned char *data;
} g_writes[MAX_WRITES];
static uint32_t g_write_count;

static int record_write(void *user, uint16_t x, uint16_t y, uint64_t address, const void *src, size_t bytes)
{
    (void)user;
    if (g_write_count == MAX_WRITES)
        return FT_TT_ERROR;
    g_writes[g_write_count].x = x;
    g_writes[g_write_count].y = y;
    g_writes[g_write_count].address = address;
    g_writes[g_write_count].bytes = bytes;
    g_writes[g_write_count].data = malloc(bytes);
    if (!g_writes[g_write_count].data)
        return FT_TT_ERROR;
    memcpy(g_writes[g_write_count].data, src, bytes);
    g_write_count++;
    return FT_TT_OK;
}

/** `bytes` at (x, y, address) from the recorded writes (the last writer wins); false if any byte is unwritten. */
static bool read_back(uint16_t x, uint16_t y, uint64_t address, unsigned char *out, size_t bytes)
{
    for (size_t i = 0; i < bytes; i++) {
        bool found = false;

        for (uint32_t w = g_write_count; w-- > 0 && !found;)
            if (g_writes[w].x == x && g_writes[w].y == y && address + i >= g_writes[w].address &&
                address + i < g_writes[w].address + g_writes[w].bytes) {
                out[i] = g_writes[w].data[address + i - g_writes[w].address];
                found = true;
            }
        if (!found)
            return false;
    }
    return true;
}

static pn_tt_device *host_device(void)
{
    pn_tt_device *d = calloc(1, sizeof(*d));
    ft_tt_grid_info grid;

    memset(&grid, 0, sizeof(grid));
    grid.valid = true;
    grid.arch = ft_tt_arch_blackhole();
    grid.dram_bank_count = BANKS;
    if (!d || ft_tt_allocator_init(&d->allocator, NULL, &grid, 0u) != FT_TT_OK) {
        free(d);
        return NULL;
    }
    d->dram_bank_count = BANKS;
    for (uint32_t b = 0; b < BANKS; b++) {
        d->dram[b].x = (uint16_t)(1u + b);
        d->dram[b].y = (uint16_t)(20u + 2u * b);
    }
    d->runtime.bulk_dram.write = record_write;
    return d;
}

/** A tile that names itself: stack (0 gate/up, 1 down), expert, column, K tile, then a byte counter. */
static void fill_tile(unsigned char *t, uint32_t stack, uint32_t e, uint32_t column, uint32_t k)
{
    for (uint32_t i = 0; i < TILE; i++)
        t[i] = (unsigned char)(i * 7u + 1u);
    t[0] = (unsigned char)stack;
    t[1] = (unsigned char)e;
    t[2] = (unsigned char)column;
    t[3] = (unsigned char)k;
}

static bool tile_at(const pn_tt_moe_stack *s, uint16_t x, uint16_t y, uint64_t address, uint32_t stack, uint32_t e,
                    uint32_t column, uint32_t k)
{
    unsigned char got[TILE], want[TILE];

    (void)s;
    fill_tile(want, stack, e, column, k);
    return read_back(x, y, address, got, TILE) && memcmp(got, want, TILE) == 0;
}

int main(void)
{
    const uint32_t w13_tiles = GATE_KT * 2u * PAIRS, w2_tiles = DOWN_KT * DOWN_NT;
    unsigned char *gate_up = malloc((size_t)EXPERTS * w13_tiles * TILE);
    unsigned char *down = malloc((size_t)EXPERTS * w2_tiles * TILE);
    pn_tt_device *d;
    pn_tt_moe_stack g, dn;
    uint32_t parts, bad_gate = 0u, bad_down = 0u, bad_runs = 0u;

    if (!getenv("PN_TT_MOE_EXPERT_BANKS"))
        setenv("PN_TT_MOE_EXPERT_BANKS", "6", 1);
    parts = pn_tt_moe_expert_banks_selected();
    d = host_device();
    if (!gate_up || !down || !d) {
        printf("FAIL setup\n");
        return 1;
    }
    /* The artifact's layout: gate column j at j x Kt tiles, up column j at (PAIRS + j) x Kt; down column c at c x Kt. */
    for (uint32_t e = 0; e < EXPERTS; e++) {
        for (uint32_t c = 0; c < 2u * PAIRS; c++)
            for (uint32_t k = 0; k < GATE_KT; k++)
                fill_tile(gate_up + ((size_t)e * w13_tiles + c * GATE_KT + k) * TILE, 0u, e, c, k);
        for (uint32_t c = 0; c < DOWN_NT; c++)
            for (uint32_t k = 0; k < DOWN_KT; k++)
                fill_tile(down + ((size_t)e * w2_tiles + c * DOWN_KT + k) * TILE, 1u, e, c, k);
    }
    check(pn_tt_moe_place_nvfp4_experts_from(d, gate_up, down, EXPERTS, GATE_KT, 2u * PAIRS, DOWN_KT, DOWN_NT, &g,
                                             &dn) == 0,
          "the layer places");
    check(g.parts == parts && dn.parts == parts, "both stacks carry the parts");
    check(g.stride == dn.stride && (uint64_t)g.stride * (parts ? parts : 1u) == (uint64_t)(w13_tiles + w2_tiles) * TILE,
          "the stride is the layer's over the parts");
    for (uint32_t a = 0; a < parts; a++)
        for (uint32_t b = a + 1u; b < parts; b++)
            check(g.part[a].bank != g.part[b].bank, "each part in its own bank");
    /* gate/up: a descriptor starting at pair `start` reads pair j = start + r; its a2 is the up offset. */
    const uint32_t up_offset = (g.parts ? g.part_cols : PAIRS) * GATE_KT * TILE;

    for (uint32_t start = 0; start < PAIRS; start++) {
        uint16_t x, y;
        uint32_t base;
        const uint32_t left = pn_tt_moe_stack_locate(&g, start, TILE, &x, &y, &base);
        const uint32_t run = left < PAIRS - start ? left : PAIRS - start;

        for (uint32_t r = 0; r < run; r++) {
            uint16_t px, py;
            uint32_t pbase;

            (void)pn_tt_moe_stack_locate(&g, start + r, TILE, &px, &py, &pbase);
            if (px != x || py != y)
                bad_runs++;
            for (uint32_t e = 0; e < EXPERTS; e++)
                for (uint32_t k = 0; k < GATE_KT; k++)
                    for (uint32_t h = 0; h < 2u; h++) {
                        const uint64_t at = (uint64_t)base + e * g.stride + ((uint64_t)r * GATE_KT + k) * TILE +
                                            (h ? up_offset : 0u);

                        if (!tile_at(&g, x, y, at, 0u, e, h ? PAIRS + start + r : start + r, k))
                            bad_gate++;
                    }
        }
    }
    /* down (K-experts): a descriptor starting at column `start` reads column start + n of each expert. */
    for (uint32_t start = 0; start < DOWN_NT; start++) {
        uint16_t x, y;
        uint32_t base;
        const uint32_t left = pn_tt_moe_stack_locate(&dn, start, TILE, &x, &y, &base);
        const uint32_t run = left < DOWN_NT - start ? left : DOWN_NT - start;

        for (uint32_t n = 0; n < run; n++) {
            uint16_t px, py;
            uint32_t pbase;

            (void)pn_tt_moe_stack_locate(&dn, start + n, TILE, &px, &py, &pbase);
            if (px != x || py != y)
                bad_runs++;
            for (uint32_t e = 0; e < EXPERTS; e++)
                for (uint32_t k = 0; k < DOWN_KT; k++)
                    if (!tile_at(&dn, x, y, (uint64_t)base + e * dn.stride + ((uint64_t)n * DOWN_KT + k) * TILE, 1u,
                                 e, start + n, k))
                        bad_down++;
        }
    }
    if (bad_gate)
        printf("  gate/up: %u tiles wrong\n", bad_gate);
    if (bad_down)
        printf("  down: %u tiles wrong\n", bad_down);
    check(bad_gate == 0u, "every gate/up tile where the reader looks");
    check(bad_down == 0u, "every down tile where the reader looks");
    check(bad_runs == 0u, "a run stays in its part");
    printf("test_tt_moe_split (parts %u): %d checks, %d failed\n", parts, g_checks, g_failures);
    for (uint32_t w = 0; w < g_write_count; w++)
        free(g_writes[w].data);
    free(gate_up);
    free(down);
    free(d);
    return g_failures ? 1 : 0;
}

#else
int main(void)
{
    printf("test_tt_moe_split: SKIP (needs USE_TT=1)\n");
    return 0;
}
#endif
