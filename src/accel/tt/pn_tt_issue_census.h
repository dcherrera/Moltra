/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2027 David (Corey) Herrera */
/**
 * @file pn_tt_issue_census.h
 * @brief ISSUE CENSUS (`PN_TT_ISSUE_CENSUS=1`, timing only): where the host's wall goes between
 *        device steps, measured at the transport.
 *
 * Every host access to the card goes through one of the runtime's three accessors (`noc`,
 * `bulk_l1`, `bulk_dram`). The census wraps them and books each call's count, bytes and host
 * seconds under (step, class): the class from the address (the queue layout pn_tt_dispatch.c
 * classifies by: head bump, ring slot, parameter block, hand-off gate, completion poll, ... and
 * the boundary accesses outside the queue region), the step from the model code's last
 * pn_tt_issue_census_fold(). A step's wall minus its transport time is the host's own compute.
 *
 * What it answers: the host-issue share of a token (writes + compute) against the time the
 * host only waits for the card (polls). A step whose polls are ~0 is paced by the host.
 *
 * @status measurement only; no effect unless armed. Adds two clock reads an access.
 * @issues an accessor a role copied by value before the census armed is not seen: compare the
 *         census's ring descriptors with the roles' own counts.
 * @todo None
 */
#ifndef PN_TT_ISSUE_CENSUS_H
#define PN_TT_ISSUE_CENSUS_H

#include <stdbool.h>
#include <stdint.h>

#include "tt/ft_tt_launch.h"

enum {
    PN_TT_IC_HEAD,    /* queue: head bump (control word 2) */
    PN_TT_IC_RING,    /* queue: ring slot(s) */
    PN_TT_IC_PARAM,   /* queue: rotating parameter slot or parameter cache block */
    PN_TT_IC_GATE,    /* queue: a hand-off gate (the precondition sidecar) */
    PN_TT_IC_QOTHER_W,
    PN_TT_IC_POLL,    /* queue: completion window read */
    PN_TT_IC_QOTHER_R,
    PN_TT_IC_L1_W,    /* boundary: L1 outside the queue region */
    PN_TT_IC_L1_R,
    PN_TT_IC_DRAM_W,
    PN_TT_IC_DRAM_R,
    PN_TT_IC_CLASSES
};

#define PN_TT_IC_STEPS 16u

typedef struct {
    uint64_t calls[PN_TT_IC_STEPS][PN_TT_IC_CLASSES];
    uint64_t bytes[PN_TT_IC_STEPS][PN_TT_IC_CLASSES];
    double seconds[PN_TT_IC_STEPS][PN_TT_IC_CLASSES];
} pn_tt_issue_census_table;

/** true when `PN_TT_ISSUE_CENSUS=1` (read once). */
bool pn_tt_issue_census_enabled(void);

/** The class of an access (exposed for the host test). */
unsigned pn_tt_issue_census_class(unsigned accessor, uint64_t addr, bool write);

/** Wraps three accessors in place (index 0 noc, 1 bulk_l1, 2 bulk_dram; NULL skips one).
 *  Once per process; a second call is refused. 0, or -1. */
int pn_tt_issue_census_wrap(ft_tt_noc_access *noc, ft_tt_noc_access *bulk_l1,
                            ft_tt_noc_access *bulk_dram);

/** Restores the wrapped accessors. */
void pn_tt_issue_census_unwrap(void);

/** Books every access since the last fold under `step` (< PN_TT_IC_STEPS). */
void pn_tt_issue_census_fold(unsigned step);

/** Zeroes the table (a warm-up's tokens out of the figures). */
void pn_tt_issue_census_reset(void);

/** The table so far (folded steps only). */
const pn_tt_issue_census_table *pn_tt_issue_census_table_get(void);

/** Prints, per step with a name: wall (`wall_s[step]`, seconds; NULL skips it), the transport's
 *  writes / polls / other reads and the rest (host compute), then per class totals; all per
 *  `tokens`. Lines start with `prefix`. */
void pn_tt_issue_census_report(const char *prefix, const char *const *names, unsigned n_steps,
                               const double *wall_s, double tokens);

#ifdef USE_TT
#include "pn_tt_device.h"

/** pn_tt_issue_census_wrap() over the device runtime's three accessors. 0, or -1. */
int pn_tt_issue_census_arm(pn_tt_device *device);
#endif /* USE_TT */

#endif /* PN_TT_ISSUE_CENSUS_H */
