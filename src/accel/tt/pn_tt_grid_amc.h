/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_tt_grid_amc.h
 * @brief  The prefill grid's pipelined A-MULTICAST (plan 3F.7 / U.3; foundry `rtriad_grid_amc`,
 *         tt/kernels/resident_matmul_amc_protocol.h), behind `PN_TT_GRID_AMC`.
 *
 * Every grid core sweeps the WHOLE activation for its column piece, so 48 cores read the same
 * A from DRAM 48 times a projection; FFN down is read-bound on it (prefill spec §6b). With
 * `PN_TT_GRID_AMC=G` the grid's cores form groups of at most G along their NoC rows
 * (foundry ft_tt_op_matmul_grid_amc.h); in each, one leader reads A and multicasts every block
 * and the others read only their own B. A projection goes AMC on a group only when the group
 * would sweep the same A (pn_tt_grid_amc_policy.h); anything else runs SOLO, as today.
 *
 * EXACT BY CONSTRUCTION: the AMC program's compute and writer images are rtriad_bfp8_swiglu's
 * (foundry's gate requires LOAD-IDENTICAL), and the compute sees the same bytes in the same CB
 * positions in the same order. `PN_TT_RED=grid_amc_skip_payload` makes leaders announce blocks
 * they never send: the answer must DIFFER.
 *
 * Default G = 4 (card gate U.3: exact, 28k prefill 96.1 -> 95.1 s plain, 102.9 -> 101.2 s k3;
 * G = 7 was slower). Off (the grid as today) when: `PN_TT_GRID_AMC=0`, the residency is not the
 * fused Bfp8 program, the row block is not 1, `PN_TT_PROBE_GRID_ROWS` is set, the program is
 * missing, or the plan is refused. Each says why on stderr.
 *
 * @status New. Default on (G = 4) after the card gate.
 * @issues None
 * @todo   None
 */
#ifndef PN_TT_GRID_AMC_H
#define PN_TT_GRID_AMC_H

#include <stdbool.h>
#include <stdint.h>

#include "tt/ft_tt_op_matmul_grid_amc.h"
#include "pn_tt_grid_amc_policy.h"

typedef struct pn_tt_device pn_tt_device;

#define PN_TT_GRID_AMC_ENV "PN_TT_GRID_AMC"
/** Group size when the variable is unset. */
#define PN_TT_GRID_AMC_DEFAULT 4u

/** The grid's AMC state: fixed at grid boot except the ring parities and the counters. */
typedef struct pn_tt_grid_amc {
    bool on;
    uint32_t group_size;
    uint32_t cooperate_word; /**< PIPELINED, or the RED skip-payload value */
    ft_tt_grid_amc_plan plan;
    uint8_t parity[PN_TT_GRID_AMC_MAX_CORES]; /**< CB_IN0 blocks pushed since launch, mod 2 */
    uint64_t amc_descriptors, solo_descriptors; /**< this prefill, plan cores only */
    uint64_t flag_refusals; /**< projections kept SOLO by word 13 (ftamc_flags_refused) */
} pn_tt_grid_amc;

/**
 * At grid boot, after the cores are booted: read `PN_TT_GRID_AMC`, open the program, plan the
 * groups over the grid's `grid_count` cores. Any refusal leaves AMC off, with the reason.
 *
 * @param spin_limit  a rendezvous wait's bound (the grid's idle bound)
 */
void pn_tt_grid_amc_configure(pn_tt_device *device, uint32_t spin_limit);

/** Does grid slot `g` boot the AMC program? (Every planned core, grouped or SOLO.) */
bool pn_tt_grid_amc_slot(const pn_tt_device *device, uint32_t g);

/**
 * Before grid slot `g` launches: zero its protocol words, fill its reader tail
 * (`args`, kArgAmcCount words with the queue's ten already in place), reset its parity.
 * @return FT_TT_OK or the failing write's code
 */
int pn_tt_grid_amc_prepare_slot(pn_tt_device *device, uint32_t g, uint32_t *args);

/** One projection: which grid cores' descriptors go AMC (`out_amc`, grid_count entries). */
void pn_tt_grid_amc_choose(pn_tt_device *device, const pn_tt_grid_amc_core *cores,
                           uint32_t grid_count, bool *out_amc);

/** A matmul descriptor went to grid core `g` with these parameter words. */
void pn_tt_grid_amc_issued(pn_tt_device *device, uint32_t g, const uint32_t *parameters,
                           bool amc);

/** At grid end: one line of counts, then zero them. Silent when off. */
void pn_tt_grid_amc_report(pn_tt_device *device);

#endif /* PN_TT_GRID_AMC_H */
