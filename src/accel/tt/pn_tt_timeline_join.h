/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_timeline_join.h
 * @brief The card TIMELINE's join: every core's read-back rings against the host's log of
 *        the descriptors it staged in the window, onto one window clock. No card, no USE_TT.
 *
 * The key is (core, queue index). The host logs (x, y, index, token) at stage time; the card
 * records descriptor `first + k` in slot k and hashes every token it counted. So a join is
 * checkable, not assumed: a count that differs from the log, a token hash that differs, a
 * cursor that jumped, a stream that does not decode, or a record no log entry claims is a
 * RED, counted in `red`, and a report that prints numbers must print `red` beside them. A
 * core with logged work and no timeline image on either processor is UNINSTRUMENTED (listed,
 * not RED) only when its family has no timeline build (`uninstrumented_families`, the
 * puller); any other such core is a MISSING image, RED. A core whose header read failed is
 * UNREAD, RED, and is never mistaken for either.
 *
 * Clocks. Each processor stamps the moment it first saw the arm word change (ON); the host
 * wrote the arm words one core at a time and noted when. `raw` alignment trusts the cores'
 * wall clocks to agree (every stamp keeps its own clock, referenced to one core's ON);
 * `broadcast` aligns each core's ON to the host time its arm write landed. The skew estimate
 * is the difference of the two per core, so both are always reported.
 *
 * @status Complete.
 * @issues None
 * @todo None
 */
#ifndef PANTHEON_PN_TT_TIMELINE_JOIN_H
#define PANTHEON_PN_TT_TIMELINE_JOIN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "pn_tt_timeline_wire.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PN_TT_TL_NAME_BYTES 24u

/** Layer labels below 0: before the first layer, the LM head, the MTP layer, the control. */
#define PN_TT_TL_LAYER_PRE (-1)
#define PN_TT_TL_LAYER_HEAD (-2)
#define PN_TT_TL_LAYER_MTP (-3)
#define PN_TT_TL_LAYER_CONTROL (-4)

/** One descriptor the host staged inside the window. */
typedef struct pn_tt_tl_op {
    uint16_t x, y;                        /**< the queue's core */
    uint32_t index;                       /**< queue index: the card's cursor for it */
    uint32_t opcode;
    uint32_t token;                       /**< as staged (ft_tt_queue_token_at) */
    uint32_t a0;                          /**< parameter block address; the control's ticks */
    uint32_t group_sequence;              /**< descriptor a5: one op across members, 0 = none */
    uint32_t tiles;                       /**< 0 = unknown */
    int32_t layer;                        /**< >= 0, or PN_TT_TL_LAYER_* */
    char layer_kind;                      /**< 'a' attention, 's' SSM, '-' unknown */
    uint32_t unit;                        /**< window unit (token or cycle), from 0 */
    uint32_t seq;                         /**< host stage order */
    char family[PN_TT_TL_NAME_BYTES];     /**< residency name: "eltwise", "matmul m3" */
    char function[PN_TT_TL_NAME_BYTES];   /**< "add", "matmul", the opcode name, ... */
    char phase[PN_TT_TL_NAME_BYTES];      /**< "plain", "verify", "mtp", "control" */
} pn_tt_tl_op;

/** One core's read-back. */
typedef struct pn_tt_tl_core {
    uint16_t x, y;
    bool read_ok;                         /**< false: its HEADER could not be read (UNREAD) */
    double arm_host_seconds;              /**< host clock just after its arm word was written */
    uint32_t header[PN_TT_TL_PROCESSORS][PN_TT_TL_HEADER_WORDS];
    /** Decoded stream (pn_tt_tl_stream_decode): {pickup clock, first | end << 16}. */
    uint32_t records[PN_TT_TL_PROCESSORS][PN_TT_TL_MAX_RECORDS][2];
    uint32_t recorded[PN_TT_TL_PROCESSORS];  /**< records decoded */
    bool stream_bad[PN_TT_TL_PROCESSORS];    /**< its stream did not read or decode: RED */
} pn_tt_tl_core;

/** One processor's stamps for one descriptor, in ticks on the window clock. */
typedef struct pn_tt_tl_stamps {
    bool have;                            /**< a record joined this descriptor */
    bool first_ok;                        /**< first event stamped (and not saturated) */
    bool end_ok;                          /**< end not saturated */
    int64_t pickup, first, end;
} pn_tt_tl_stamps;

/** One descriptor's stamps; rows[i] belongs to ops[i]. */
typedef struct pn_tt_tl_row {
    uint32_t core;                        /**< index into the core array */
    pn_tt_tl_stamps p[PN_TT_TL_PROCESSORS];
} pn_tt_tl_row;

/** What one core's read-back proved. */
typedef struct pn_tt_tl_core_check {
    bool present[PN_TT_TL_PROCESSORS];    /**< magic: a timeline image ran there */
    bool armed[PN_TT_TL_PROCESSORS];      /**< its generation is this window's */
    uint32_t count[PN_TT_TL_PROCESSORS];  /**< descriptors counted in the window */
    uint32_t recorded[PN_TT_TL_PROCESSORS];
    uint32_t first[PN_TT_TL_PROCESSORS];
    uint32_t breaks[PN_TT_TL_PROCESSORS];
    bool hash_ok[PN_TT_TL_PROCESSORS];
    uint32_t unjoined[PN_TT_TL_PROCESSORS];
    uint32_t expected;                    /**< log entries on this core */
    bool uninstrumented;                  /**< work logged, no image on either processor,
                                               and its family has no timeline build */
    bool missing_image;                   /**< work logged, no image, family IS in the set:
                                               RED */
    bool unread;                          /**< its header read failed: RED */
    bool anchored;                        /**< an ON stamp of this generation exists */
    int64_t raw_offset;                   /**< ticks: this core's anchor - the reference's */
    double skew_us;                       /**< raw offset - host arm spacing */
    uint32_t red;                         /**< failed checks on this core */
} pn_tt_tl_core_check;

typedef enum {
    PN_TT_TL_ALIGN_AUTO = 0,              /**< raw unless the skew passes the threshold */
    PN_TT_TL_ALIGN_RAW = 1,
    PN_TT_TL_ALIGN_BROADCAST = 2
} pn_tt_tl_align;

typedef struct pn_tt_tl_join_config {
    uint32_t arm;                         /**< the window's generation */
    double ticks_per_second;              /**< wall clock rate (1.35e9 assumed) */
    pn_tt_tl_align align;
    double auto_threshold_us;             /**< AUTO picks broadcast above this skew */
    /** Comma list of family bases with NO timeline build (their cores read without magic by
     *  design); NULL = PN_TT_TL_UNINSTRUMENTED_DEFAULT. Any other family without magic is RED. */
    const char *uninstrumented_families;
} pn_tt_tl_join_config;

/** resident_puller.c holds no timeline (it never waits for work through the shared helper). */
#define PN_TT_TL_UNINSTRUMENTED_DEFAULT "puller"

typedef struct pn_tt_tl_join {
    pn_tt_tl_row *rows;                   /**< op_count rows */
    size_t row_count;
    pn_tt_tl_core_check *checks;          /**< core_count checks */
    size_t core_count;
    bool broadcast_aligned;
    double skew_max_us;                   /**< max |skew| over anchored cores */
    uint32_t anchored_cores;
    uint32_t red;                         /**< every failed check, all cores */
    uint32_t ops_without_record;          /**< log entries no record joined (incl. overflow) */
    uint32_t overflow;                    /**< descriptors counted but past the stream */
    uint32_t uninstrumented_cores;
    uint32_t uninstrumented_ops;          /**< their logged descriptors */
    uint32_t delay_rescued;               /**< DELAY records taken from the header slot */
} pn_tt_tl_join;

/** "matmul m3" -> "matmul", "eltwise-member" -> "eltwise"; copies at most `size` - 1 bytes.
 *  Thread-safe: yes    Reentrant: yes    Signal-safe: yes */
void pn_tt_tl_family_base(const char *family, char *out, size_t size);

/**
 * Join the read-back to the log.
 * @param ops         the host's window log (any order)
 * @param op_count    entries in `ops`
 * @param cores       read-back, one per armed core
 * @param core_count  entries in `cores`
 * @param config      generation, clock rate, alignment
 * @param out         zeroed and filled; release with pn_tt_tl_join_free()
 * @return            0, or -1 (bad arguments or no memory; `out` then holds nothing)
 * Thread-safe: yes (no shared state)    Reentrant: yes    Signal-safe: no (allocates)
 */
int pn_tt_tl_join_run(const pn_tt_tl_op *ops, size_t op_count, const pn_tt_tl_core *cores,
                      size_t core_count, const pn_tt_tl_join_config *config,
                      pn_tt_tl_join *out);

/** Free what pn_tt_tl_join_run() allocated; `join` is zeroed. NULL is a no-op.
 *  Thread-safe: yes    Reentrant: yes    Signal-safe: no */
void pn_tt_tl_join_free(pn_tt_tl_join *join);

#ifdef __cplusplus
}
#endif

#endif /* PANTHEON_PN_TT_TIMELINE_JOIN_H */
