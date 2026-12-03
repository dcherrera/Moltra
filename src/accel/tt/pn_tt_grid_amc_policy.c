/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_tt_grid_amc_policy.c
 * @brief  Implementation of pn_tt_grid_amc_policy.h.
 *
 * @status New (plan 3F.7 / U.3).
 * @issues None
 * @todo   None
 */
#include "pn_tt_grid_amc_policy.h"

#include <string.h>

uint32_t pn_tt_grid_amc_blocks(uint32_t rows, uint32_t cols, uint32_t kt, uint32_t depth,
                               uint32_t row_block, uint32_t column_block)
{
    if (rows == 0u || cols == 0u || kt == 0u || depth == 0u || row_block == 0u ||
        column_block == 0u)
        return 0u;
    return ((rows + row_block - 1u) / row_block) * ((cols + column_block - 1u) / column_block) *
           (kt / depth);
}

/** Does core `member` take the same sweeps as `leader`, from a ring on its base? */
static bool pn_tt_grid_amc_member_agrees(const pn_tt_grid_amc_core *leader,
                                         const pn_tt_grid_amc_core *member, uint8_t parity)
{
    if (parity != 0u || !member->column_pieces || member->count != leader->count)
        return false;
    for (uint32_t k = 0; k < member->count; k++) {
        const pn_tt_grid_amc_sweep *a = &leader->sweep[k], *b = &member->sweep[k];

        if (a->rows != b->rows || a->column_blocks != b->column_blocks ||
            a->k_blocks != b->k_blocks || (a->rows * a->column_blocks * a->k_blocks) % 2u != 0u)
            return false;
    }
    return true;
}

uint32_t pn_tt_grid_amc_choose_cores(const uint32_t *group_of, uint32_t core_count,
                                     const uint8_t *parity, const pn_tt_grid_amc_core *cores,
                                     bool *out_amc)
{
    uint32_t leader_of[PN_TT_GRID_AMC_MAX_CORES];
    bool refused[PN_TT_GRID_AMC_MAX_CORES];
    uint32_t chosen = 0u;

    if (core_count > PN_TT_GRID_AMC_MAX_CORES)
        core_count = PN_TT_GRID_AMC_MAX_CORES;
    memset(out_amc, 0, core_count * sizeof(*out_amc));
    memset(refused, 0, sizeof(refused));
    for (uint32_t g = 0; g < PN_TT_GRID_AMC_MAX_CORES; g++)
        leader_of[g] = PN_TT_GRID_AMC_NO_GROUP;
    /* The first core met of each group is the reference; every member must agree with it. */
    for (uint32_t c = 0; c < core_count; c++) {
        const uint32_t g = group_of[c];

        if (g >= PN_TT_GRID_AMC_MAX_CORES)
            continue;
        if (leader_of[g] == PN_TT_GRID_AMC_NO_GROUP) {
            leader_of[g] = c;
            if (cores[c].count == 0u || cores[c].count > PN_TT_GRID_AMC_MAX_DESCRIPTORS)
                refused[g] = true;
        }
        if (!pn_tt_grid_amc_member_agrees(&cores[leader_of[g]], &cores[c], parity[c]))
            refused[g] = true;
    }
    for (uint32_t c = 0; c < core_count; c++) {
        const uint32_t g = group_of[c];

        out_amc[c] = g < PN_TT_GRID_AMC_MAX_CORES && !refused[g];
    }
    for (uint32_t g = 0; g < PN_TT_GRID_AMC_MAX_CORES; g++)
        if (leader_of[g] != PN_TT_GRID_AMC_NO_GROUP && !refused[g])
            chosen++;
    return chosen;
}
