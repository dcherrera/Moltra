/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_tt_grid_amc.c — the grid A-multicast policy (pn_tt_grid_amc_policy.h), with NO CARD and
 * NO USE_TT.
 *
 * A group that goes AMC when its members would sweep different A is a refusal on the card at
 * best (the kernel's tag) and wrong rows at worst; a group held SOLO when it could go AMC is
 * only slow. So every reason to refuse is driven once, each on ONE group of a 48-core grid of
 * 3-core groups, and the other groups must still go AMC. The block count is checked against
 * the reader's own loop. Build with -DPN_TT_GRID_AMC_RED to see it fail (the policy then
 * ignores the parity).
 */
#include "../src/accel/tt/pn_tt_grid_amc_policy.h"

#include <stdio.h>
#include <string.h>

static int g_failed;

static void check(int ok, const char *what)
{
    if (!ok) {
        g_failed++;
        fprintf(stderr, "FAIL %s\n", what);
    }
}

#define CORES 48u

static uint32_t g_group_of[CORES];
static uint8_t g_parity[CORES];
static pn_tt_grid_amc_core g_cores[CORES];
static bool g_amc[CORES];

/** 16 groups of 3; every core takes the FFN-down shape: 2 stash chunks, Mt 64, Kt 544/4. */
static void reset_grid(void)
{
    for (uint32_t c = 0; c < CORES; c++) {
        g_group_of[c] = c / 3u;
        g_parity[c] = 0u;
        g_cores[c].count = 2u;
        g_cores[c].column_pieces = true;
        for (uint32_t k = 0; k < 2u; k++)
            g_cores[c].sweep[k] = (pn_tt_grid_amc_sweep){ 64u, 1u, 136u };
    }
}

static uint32_t choose(void)
{
#ifdef PN_TT_GRID_AMC_RED
    memset(g_parity, 0, sizeof(g_parity));
#endif
    return pn_tt_grid_amc_choose_cores(g_group_of, CORES, g_parity, g_cores, g_amc);
}

/** Group 5 (cores 15..17) is refused and every other group goes AMC. */
static void check_only_group5_refused(const char *what)
{
    const uint32_t chosen = choose();
    int ok = chosen == 15u;

    for (uint32_t c = 0; c < CORES; c++)
        ok = ok && g_amc[c] == (c / 3u != 5u);
    check(ok, what);
}

int main(void)
{
    reset_grid();
    check(choose() == 16u, "agreeing grid: all 16 groups AMC");
    for (uint32_t c = 0; c < CORES; c++)
        check(g_amc[c], "agreeing grid: every core AMC");

    reset_grid();
    g_parity[16] = 1u;
    check_only_group5_refused("a member's ring off its base");

    reset_grid();
    g_cores[17].count = 3u;
    g_cores[17].sweep[2] = g_cores[17].sweep[0];
    check_only_group5_refused("a member with an extra descriptor");

    reset_grid();
    g_cores[15].sweep[1].column_blocks = 2u;
    check_only_group5_refused("a descriptor with another column-block count");

    reset_grid();
    g_cores[16].sweep[0].rows = 51u;
    check_only_group5_refused("a descriptor with other rows");

    reset_grid();
    g_cores[16].column_pieces = false;
    check_only_group5_refused("a row-split piece");

    reset_grid();
    for (uint32_t c = 15; c < 18; c++)
        g_cores[c].count = 0u;
    check_only_group5_refused("a group with no work here");

    reset_grid();
    for (uint32_t c = 15; c < 18; c++)
        for (uint32_t k = 0; k < 2u; k++)
            g_cores[c].sweep[k] = (pn_tt_grid_amc_sweep){ 51u, 1u, 3u }; /* 153 blocks: odd */
    check_only_group5_refused("an odd block count (the next descriptor would be off base)");

    reset_grid();
    g_group_of[15] = g_group_of[16] = g_group_of[17] = PN_TT_GRID_AMC_NO_GROUP;
    check_only_group5_refused("cores in no group stay SOLO");

    /* The reader's block count: ceil(Mt/MB) * ceil(Nt/NB) * Kt/depth. */
    check(pn_tt_grid_amc_blocks(64u, 6u, 160u, 4u, 1u, 8u) == 2560u, "blocks: gate chunk");
    check(pn_tt_grid_amc_blocks(64u, 10u, 160u, 4u, 1u, 8u) == 5120u, "blocks: two column blocks");
    check(pn_tt_grid_amc_blocks(51u, 2u, 544u, 4u, 2u, 4u) == 26u * 136u, "blocks: row block 2");
    check(pn_tt_grid_amc_blocks(0u, 2u, 544u, 4u, 1u, 8u) == 0u, "blocks: zero rows");

    if (g_failed)
        fprintf(stderr, "test_tt_grid_amc: %d FAILED\n", g_failed);
    else
        printf("test_tt_grid_amc: all passed\n");
    return g_failed ? 1 : 0;
}
