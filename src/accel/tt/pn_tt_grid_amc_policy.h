/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_tt_grid_amc_policy.h
 * @brief  Which grid groups take a projection as pipelined A-multicast descriptors
 *         (foundry `rtriad_grid_amc`, kernels/resident_matmul_amc_protocol.h), and how many
 *         CB_IN0 blocks a grid descriptor pushes. Pure: no device, no foundry.
 *
 * A group's members multicast one A sweep, so a projection goes AMC on a group only when every
 * member sweeps the SAME A the same way, and only where the kernel's own checks will pass:
 *  - every member takes the same number of descriptors in this projection, all of them column
 *    pieces (full Mt of the shared activation; row-split and unsplit pieces read different A);
 *  - descriptor k has the same rows, column blocks and K blocks on every member;
 *  - every member's CB_IN0 ring is on its base now (`parity` 0: blocks pushed since launch are
 *    even, rings are two chunks), and every descriptor pushes an even number of blocks, so it
 *    stays on the base for the next one — the kernel refuses an AMC descriptor otherwise.
 * Anything else runs SOLO on that group for this projection, exactly as today.
 *
 * @status New (plan 3F.7 / U.3).
 * @issues None
 * @todo   None
 */
#ifndef PN_TT_GRID_AMC_POLICY_H
#define PN_TT_GRID_AMC_POLICY_H

#include <stdbool.h>
#include <stdint.h>

/** A grid core in no group (foundry FT_TT_GRID_AMC_SOLO). */
#define PN_TT_GRID_AMC_NO_GROUP 0xFFFFFFFFu
/** Grid cores the policy reasons about (Pantheon's grid array). */
#define PN_TT_GRID_AMC_MAX_CORES 64u
/** Descriptors one core may take in one projection and still be AMC (stash chunks). */
#define PN_TT_GRID_AMC_MAX_DESCRIPTORS 16u

/** One descriptor's A sweep: what must agree across a group. */
typedef struct pn_tt_grid_amc_sweep {
    uint32_t rows;          /**< tile rows (Mt) */
    uint32_t column_blocks; /**< ceil(cols / NB) */
    uint32_t k_blocks;      /**< Kt / depth */
} pn_tt_grid_amc_sweep;

/** One grid core's descriptors in ONE projection. */
typedef struct pn_tt_grid_amc_core {
    uint32_t count;
    bool column_pieces; /**< all of them are column pieces (shared A); false if any is not */
    pn_tt_grid_amc_sweep sweep[PN_TT_GRID_AMC_MAX_DESCRIPTORS];
} pn_tt_grid_amc_core;

/**
 * CB_IN0 blocks a resident matmul descriptor pushes: ceil(rows / MB) * ceil(cols / NB) *
 * (Kt / depth). 0 for a zero dimension.
 */
uint32_t pn_tt_grid_amc_blocks(uint32_t rows, uint32_t cols, uint32_t kt, uint32_t depth,
                               uint32_t row_block, uint32_t column_block);

/**
 * Decide every core for one projection.
 *
 * @param group_of    per core: its group, or PN_TT_GRID_AMC_NO_GROUP
 * @param core_count  cores in the arrays (<= PN_TT_GRID_AMC_MAX_CORES)
 * @param parity      per core: CB_IN0 blocks pushed since launch, mod 2
 * @param cores       per core: this projection's descriptors
 * @param out_amc     per core: true = its descriptors here go AMC
 * @return how many groups go AMC
 *
 * Thread-safe: yes   Reentrant: yes   Signal-safe: yes
 */
uint32_t pn_tt_grid_amc_choose_cores(const uint32_t *group_of, uint32_t core_count,
                                     const uint8_t *parity, const pn_tt_grid_amc_core *cores,
                                     bool *out_amc);

#endif /* PN_TT_GRID_AMC_POLICY_H */
