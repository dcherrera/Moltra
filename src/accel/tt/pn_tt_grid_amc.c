/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_tt_grid_amc.c
 * @brief  Implementation of pn_tt_grid_amc.h.
 *
 * @status New. Default off until the card gate passes.
 * @issues None
 * @todo   None
 */
#ifdef USE_TT

#include "pn_tt_grid_amc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pn_tt_device_internal.h"
#include "tt/kernels/resident_matmul_block_protocol.h"

/** Why AMC stays off for this residency, or NULL when nothing refuses it. */
static const char *pn_tt_grid_amc_refusal(pn_tt_device *device)
{
    const char *probe = getenv("PN_TT_PROBE_GRID_ROWS");

    if (device->resident_program == PN_TT_RESIDENT_MIXW || !device->resident_image_fused)
        return "the residency is not the fused Bfp8 program (rtriad_grid_amc is its AMC build)";
    if (device->group.row_block != 1u)
        return "the matmul row block is not 1";
    if (probe && *probe && atoi(probe) != 0)
        return "PN_TT_PROBE_GRID_ROWS clamps grid rows";
    if (device->group.grid_count > PN_TT_GRID_AMC_MAX_CORES)
        return "more grid cores than the plan holds";
    if (pn_tt_device_open_grid_amc_program(device) != 0)
        return "the program is not usable";
    return NULL;
}

void pn_tt_grid_amc_configure(pn_tt_device *device, uint32_t spin_limit)
{
    pn_tt_grid_amc *amc = &device->group.grid_amc;
    const uint32_t asked = pn_tt_env_u32(PN_TT_GRID_AMC_ENV, PN_TT_GRID_AMC_DEFAULT);
    ft_tt_noc_coord cores[PN_TT_GRID_AMC_MAX_CORES];
    const char *refused;
    uint32_t grouped = 0u;

    amc->on = false;
    if (asked == 0u)
        return;
    refused = pn_tt_grid_amc_refusal(device);
    if (refused) {
        fprintf(stderr, "pn_tt: %s=%u — grid A-multicast OFF: %s\n", PN_TT_GRID_AMC_ENV, asked,
                refused);
        return;
    }
    for (uint32_t g = 0; g < device->group.grid_count; g++) {
        cores[g].x = device->group.grid[g].core_x;
        cores[g].y = device->group.grid[g].core_y;
    }
    if (ft_tt_grid_amc_plan_build(cores, device->group.grid_count, asked, spin_limit,
                                  &amc->plan) != FT_TT_OK) {
        fprintf(stderr, "pn_tt: %s=%u — grid A-multicast OFF: no plan for %u grid cores\n",
                PN_TT_GRID_AMC_ENV, asked, device->group.grid_count);
        return;
    }
    amc->group_size = asked;
    amc->cooperate_word = pn_tt_red("grid_amc_skip_payload")
                              ? FT_TT_RESIDENT_AMC_DESCRIPTOR_RED_SKIP_PAYLOAD
                              : FT_TT_RESIDENT_AMC_DESCRIPTOR_PIPELINED;
    memset(amc->parity, 0, sizeof(amc->parity));
    amc->amc_descriptors = amc->solo_descriptors = amc->flag_refusals = 0u;
    amc->on = true;
    for (uint32_t g = 0; g < amc->plan.core_count; g++)
        grouped += amc->plan.group_of[g] != FT_TT_GRID_AMC_SOLO;
    fprintf(stderr, "pn_tt: prefill grid A-MULTICAST — %u groups of at most %u over %u of %u "
                    "grid cores (%s)%s\n",
            amc->plan.group_count, asked, grouped, amc->plan.core_count, PN_TT_GRID_AMC_PROGRAM,
            amc->cooperate_word == FT_TT_RESIDENT_AMC_DESCRIPTOR_PIPELINED
                ? ""
                : " — RED PROOF grid_amc_skip_payload: leaders never send A, THE ANSWER IS "
                  "GARBAGE");
}

bool pn_tt_grid_amc_slot(const pn_tt_device *device, uint32_t g)
{
    const pn_tt_grid_amc *amc = &device->group.grid_amc;

    return amc->on && g < amc->plan.core_count;
}

int pn_tt_grid_amc_prepare_slot(pn_tt_device *device, uint32_t g, uint32_t *args)
{
    pn_tt_grid_amc *amc = &device->group.grid_amc;
    int rc = ft_tt_grid_amc_reset_core(&device->runtime.noc, &amc->plan, g);

    if (rc == FT_TT_OK)
        rc = ft_tt_grid_amc_args(&amc->plan, g, args);
    amc->parity[g] = 0u; /* a launch places the CBs: every ring starts on its base */
    return rc;
}

void pn_tt_grid_amc_choose(pn_tt_device *device, const pn_tt_grid_amc_core *cores,
                           uint32_t grid_count, bool *out_amc)
{
    const pn_tt_grid_amc *amc = &device->group.grid_amc;
    const uint32_t planned = amc->on ? amc->plan.core_count : 0u;

    memset(out_amc, 0, grid_count * sizeof(*out_amc));
    if (planned != 0u)
        (void)pn_tt_grid_amc_choose_cores(amc->plan.group_of, planned < grid_count ? planned
                                                                                   : grid_count,
                                          amc->parity, cores, out_amc);
}

void pn_tt_grid_amc_issued(pn_tt_device *device, uint32_t g, const uint32_t *parameters,
                           bool amc_descriptor)
{
    pn_tt_grid_amc *amc = &device->group.grid_amc;
    const uint32_t block_word = parameters[FT_TT_QUEUE_MATMUL_COLUMN_BLOCK];

    if (!amc->on || g >= amc->plan.core_count)
        return;
    amc->parity[g] ^= (uint8_t)(pn_tt_grid_amc_blocks(parameters[FT_TT_QUEUE_MATMUL_TILE_ROWS],
                                                       parameters[FT_TT_QUEUE_MATMUL_TILE_COLS],
                                                       parameters[FT_TT_QUEUE_MATMUL_TILE_INNER],
                                                       parameters[FT_TT_QUEUE_MATMUL_DEPTH],
                                                       ftmm_row_block(block_word),
                                                       ftmm_column_block(block_word)) &
                                1u);
    if (amc_descriptor)
        amc->amc_descriptors++;
    else
        amc->solo_descriptors++;
}

void pn_tt_grid_amc_report(pn_tt_device *device)
{
    pn_tt_grid_amc *amc = &device->group.grid_amc;

    if (!amc->on)
        return;
    fprintf(stderr, "pn_tt: prefill grid A-multicast — %llu descriptors multicast, %llu solo "
                    "(planned cores), %llu projection(s) solo by their flags\n",
            (unsigned long long)amc->amc_descriptors, (unsigned long long)amc->solo_descriptors,
            (unsigned long long)amc->flag_refusals);
    amc->amc_descriptors = amc->solo_descriptors = amc->flag_refusals = 0u;
}

#endif /* USE_TT */
