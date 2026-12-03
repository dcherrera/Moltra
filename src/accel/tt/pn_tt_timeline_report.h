/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_timeline_report.h
 * @brief The card TIMELINE's arithmetic and its two outputs: a TSV row per descriptor and a
 *        summary table per family, per op and per window unit. No card, no USE_TT.
 *
 * Per descriptor (one core; BRISC = reader, NCRISC = writer; both on the core's own clock):
 *   T0 reader pickup   T1 reader's first input reserve   T2 reader done (inputs pushed)
 *   T5 writer pickup   T3 writer's first output tile     T4 writer done (completion posted)
 * and the intervals reported, in microseconds:
 *   wake      T5 - T0   the writer saw the head late (+) or early (-)
 *   startup   T1 - T0   pickup -> first input (the consumer's own start-up, incl. a full CB)
 *   input     T2 - T1   the input stream: DRAM/NoC reads + CB back-pressure
 *   first_out T3 - T1   first input -> first output tile (first read + first compute)
 *   tail      T4 - T2   after the last input: compute tail + output write + post
 *   post      T4 - T3   first output -> completion posted (output stream + post)
 *   total     max(T2, T4) - min(T0, T5)
 * An OP INSTANCE is one op across its members: the descriptors sharing a group sequence
 * (descriptor a5), else consecutive descriptors of one (family, opcode, function, layer,
 * unit). Its span is [earliest pickup, latest end]; `gap_next` is the next instance's start
 * minus this end (negative = they overlapped). Op names are family/function#k@kind: the
 * k-th instance of that family/function inside a layer of that kind.
 *
 * @status Complete.
 * @issues None
 * @todo None
 */
#ifndef PANTHEON_PN_TT_TIMELINE_REPORT_H
#define PANTHEON_PN_TT_TIMELINE_REPORT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "pn_tt_timeline_join.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    PN_TT_TL_WAKE = 0,
    PN_TT_TL_STARTUP,
    PN_TT_TL_INPUT,
    PN_TT_TL_FIRST_OUT,
    PN_TT_TL_TAIL,
    PN_TT_TL_POST,
    PN_TT_TL_TOTAL,
    PN_TT_TL_INTERVALS
};

/** One descriptor's intervals (us); `ok[i]` false when a stamp it needs is missing. */
typedef struct pn_tt_tl_intervals {
    double us[PN_TT_TL_INTERVALS];
    bool ok[PN_TT_TL_INTERVALS];
    bool timed;                           /**< start/end exist */
    double start_us, end_us;
} pn_tt_tl_intervals;

/** mean / p50 / p90 (nearest rank) of `n` values. */
typedef struct pn_tt_tl_stats {
    size_t n;
    double mean, p50, p90;
} pn_tt_tl_stats;

/** One op instance. */
typedef struct pn_tt_tl_instance {
    uint32_t first_op;                    /**< its first op in log order */
    uint32_t ops;                         /**< descriptors in it */
    uint32_t timed;                       /**< of those, with a start and an end */
    uint32_t occurrence;                  /**< k in family/function#k */
    double start_us, end_us;
    double gap_next_us;
    bool has_next;
} pn_tt_tl_instance;

/** The negative control: one DELAY descriptor of known length on a matmul member. */
typedef struct pn_tt_tl_control {
    bool found;                           /**< a control descriptor was joined */
    double requested_us, card_us, host_us;
    bool card_ok;                         /**< card (BRISC pickup -> end) = req within the
                                               end code's 1/2048 and + 3 us */
    bool host_ok;                         /**< host wall agrees with the card within 2% + 300 us */
} pn_tt_tl_control;

typedef struct pn_tt_tl_report_config {
    double ticks_per_second;
    double control_host_seconds;          /**< host wall of the control submit, 0 = none */
} pn_tt_tl_report_config;

/** Stats of `values` (sorted in place). n == 0 gives all zeros.
 *  Thread-safe: yes    Reentrant: yes    Signal-safe: yes */
pn_tt_tl_stats pn_tt_tl_stats_of(double *values, size_t n);

/** One row's intervals at `ticks_per_second`.
 *  Thread-safe: yes    Reentrant: yes    Signal-safe: yes */
pn_tt_tl_intervals pn_tt_tl_intervals_of(const pn_tt_tl_row *row, double ticks_per_second);

/**
 * Group the log into op instances (see the file header) and time them.
 * @param out_instances  allocated array, caller frees with free(); NULL when 0 returned
 * @param out_instance_of  allocated, op_count entries: the instance of each op; caller frees
 * @return               instance count, or 0 (nothing logged, or no memory: then both NULL)
 * Thread-safe: yes    Reentrant: yes    Signal-safe: no (allocates)
 */
size_t pn_tt_tl_instances(const pn_tt_tl_op *ops, size_t op_count, const pn_tt_tl_join *join,
                          double ticks_per_second, pn_tt_tl_instance **out_instances,
                          uint32_t **out_instance_of);

/** Find and judge the control descriptor (layer PN_TT_TL_LAYER_CONTROL, a0 = ticks).
 *  Thread-safe: yes    Reentrant: yes    Signal-safe: yes */
pn_tt_tl_control pn_tt_tl_control_check(const pn_tt_tl_op *ops, size_t op_count,
                                        const pn_tt_tl_join *join, double ticks_per_second,
                                        double host_seconds);

/**
 * Write the TSV (one row per logged descriptor) and the summary.
 * @param tsv      NULL = skip
 * @param summary  NULL = skip
 * @return         0, or -1 (bad arguments or no memory)
 * Thread-safe: yes    Reentrant: yes    Signal-safe: no
 */
int pn_tt_tl_report_write(const pn_tt_tl_op *ops, size_t op_count, const pn_tt_tl_join *join,
                          const pn_tt_tl_core *cores, const pn_tt_tl_report_config *config,
                          FILE *tsv, FILE *summary);

#ifdef __cplusplus
}
#endif

#endif /* PANTHEON_PN_TT_TIMELINE_REPORT_H */
