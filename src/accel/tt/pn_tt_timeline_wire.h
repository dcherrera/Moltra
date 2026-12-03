/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_timeline_wire.h
 * @brief Host mirror of the card TIMELINE's L1 layout and record encoding
 *        (foundry tt/kernels/resident_queue_protocol.h, the `kTl*` block under FT_TIMELINE).
 *
 * Offsets are bytes from a queue's control block (0x170000 on every resident core). Every
 * range is free with S2 on or off at every ring depth (the proof is in the kernel header and
 * is checked by tests/test_tt_timeline.c against the S2 region and the group-block users):
 *
 *   0x0100 + capacity*32 .. 0x0900   the ring's free tail (this queue's own capacity)
 *   0x0900 .. 0x0E20                  S2's wait sidecar + reader words: NOT used
 *   0x0E20 .. 0x1000, 0x1040 .. 0x2000   segments 1, 2 (around the MoE mailbox)
 *   0xF840  host line: word 0 = arm generation (0 = off). The ONLY word the host writes.
 *   0xF850  BRISC header, 16 words; 0xF890 NCRISC header, 16 words (PN_TT_TL_HDR_*)
 *   0xF8D0 .. 0xF900, 0xFA10 .. 0xFB00, 0xFF10 .. 0x10000   segments 3, 4, 5 (around the
 *           group block's 256-member maximum, the pull table, sweep and scratch)
 *
 * The tail, then segments 1..5, are ONE byte stream; BRISC owns its first half (rounded
 * down to 16 bytes), NCRISC the rest. A processor's stream is halfwords: per descriptor
 * [gap][first][end] (gap = pickup - the previous record's reconstructed end; first and end
 * since pickup), or an ANCHOR [marker][pickup lo][pickup hi][first][end] for the window's
 * first record, after a saturated end, and for a gap of PN_TT_TL_ANCHOR_TICKS or more. Each
 * code is the 16-bit log format `pn_tt_tl_decode()` reads. The last DELAY (the control) is
 * also kept whole in header words 12..15. tests/test_tt_timeline.c parses the kernel header
 * and fails on any disagreement with these numbers.
 *
 * @status Complete.
 * @issues None
 * @todo None
 */
#ifndef PANTHEON_PN_TT_TIMELINE_WIRE_H
#define PANTHEON_PN_TT_TIMELINE_WIRE_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PN_TT_TL_BLOCK_OFFSET 0xF840u
#define PN_TT_TL_HEADER_OFFSET 0xF850u
#define PN_TT_TL_HEADER_BYTES 64u
#define PN_TT_TL_HEADER_WORDS 16u
#define PN_TT_TL_TAIL_OFFSET 0x100u
#define PN_TT_TL_TAIL_END 0x900u
#define PN_TT_TL_SEGMENTS 5u
/** The fixed segments, in stream order: [begin, end) from the control block. */
static const uint32_t pn_tt_tl_segment[PN_TT_TL_SEGMENTS][2] = {
    { 0xE20u, 0x1000u }, { 0x1040u, 0x2000u }, { 0xF8D0u, 0xF900u },
    { 0xFA10u, 0xFB00u }, { 0xFF10u, 0x10000u }
};
#define PN_TT_TL_ANCHOR_TICKS 0x100000u
#define PN_TT_TL_MARKER 0xFFFFu
#define PN_TT_TL_MAGIC 0x46544C32u /* "FTL2" */
#define PN_TT_TL_CODE_NONE 0xFFFFu
#define PN_TT_TL_CODE_SATURATED 0xFFFEu
/** Host-side bound on decoded records per processor (the stream holds at most ~622). */
#define PN_TT_TL_MAX_RECORDS 1024u

/** Header word indices (each processor's own 16-word header). */
enum {
    PN_TT_TL_HDR_MAGIC = 0,     /**< PN_TT_TL_MAGIC once a timeline image booted */
    PN_TT_TL_HDR_GEN = 1,       /**< the arm generation the records belong to */
    PN_TT_TL_HDR_COUNT = 2,     /**< descriptors picked up in that window (may pass capacity) */
    PN_TT_TL_HDR_FIRST = 3,     /**< queue index (cursor) of record 0 */
    PN_TT_TL_HDR_HASH = 4,      /**< rotl5-xor of every counted descriptor's token */
    PN_TT_TL_HDR_BREAKS = 5,    /**< pickups whose cursor was not first + count */
    PN_TT_TL_HDR_ON_GEN = 6,    /**< generation the ON clock belongs to */
    PN_TT_TL_HDR_ON_CLOCK = 7,  /**< clock when the arm word was first seen non-zero */
    PN_TT_TL_HDR_OFF_GEN = 8,   /**< generation that was cleared at the OFF clock */
    PN_TT_TL_HDR_OFF_CLOCK = 9, /**< clock when the arm word was first seen zero again */
    PN_TT_TL_HDR_USED = 10,         /**< stream bytes written in this window */
    PN_TT_TL_HDR_PROCESSOR = 11,
    PN_TT_TL_HDR_DELAY_INDEX = 12,  /**< the last DELAY's queue index */
    PN_TT_TL_HDR_DELAY_PICKUP = 13, /**< its pickup clock */
    PN_TT_TL_HDR_DELAY_CODES = 14,  /**< its first | end << 16 codes */
    PN_TT_TL_HDR_DELAY_GEN = 15     /**< its generation */
};

enum { PN_TT_TL_BRISC = 0, PN_TT_TL_NCRISC = 1, PN_TT_TL_PROCESSORS = 2 };

/** Ticks of a 16-bit code; false for "not stamped" and for a saturated interval. */
static inline bool pn_tt_tl_decode(uint32_t code, uint32_t *out_ticks)
{
    uint32_t exponent;

    code &= 0xFFFFu;
    if (code >= PN_TT_TL_CODE_SATURATED)
        return false;
    exponent = code >> 12;
    *out_ticks = exponent == 0u ? code : ((code & 0xFFFu) | 0x1000u) << (exponent - 1u);
    return true;
}

/** The card's encoder, bit for bit (synthetic rings in tests, and the control's prediction). */
static inline uint32_t pn_tt_tl_encode(uint32_t ticks)
{
    uint32_t exponent = 1u;

    if (ticks < 4096u)
        return ticks;
    while (ticks >= 8192u) {
        ticks >>= 1;
        exponent++;
    }
    if (exponent > 15u || (exponent == 15u && (ticks & 0xFFFu) >= 0xFFEu))
        return PN_TT_TL_CODE_SATURATED;
    return (exponent << 12) | (ticks & 0xFFFu);
}

/** One step of the card's token hash. */
static inline uint32_t pn_tt_tl_hash_step(uint32_t hash, uint32_t token)
{
    return ((hash << 5) | (hash >> 27)) ^ token;
}

/** Bytes of the ring's free tail past a queue of `capacity` slots. */
static inline uint32_t pn_tt_tl_tail_bytes(uint32_t capacity)
{
    const uint32_t start = PN_TT_TL_TAIL_OFFSET + capacity * 32u;

    return start < PN_TT_TL_TAIL_END ? PN_TT_TL_TAIL_END - start : 0u;
}

/** Stream bytes over every segment and the tail of a queue of `capacity` slots. */
static inline uint32_t pn_tt_tl_stream_bytes(uint32_t capacity)
{
    uint32_t total = pn_tt_tl_tail_bytes(capacity), k;

    for (k = 0; k < PN_TT_TL_SEGMENTS; k++)
        total += pn_tt_tl_segment[k][1] - pn_tt_tl_segment[k][0];
    return total;
}

/** [begin, end) of `processor`'s half of the stream, in stream bytes. */
static inline void pn_tt_tl_span(uint32_t capacity, unsigned processor, uint32_t *begin,
                                 uint32_t *end)
{
    const uint32_t total = pn_tt_tl_stream_bytes(capacity);
    const uint32_t split = (total / 2u) & ~15u;

    *begin = processor == PN_TT_TL_NCRISC ? split : 0u;
    *end = processor == PN_TT_TL_NCRISC ? total : split;
}

/** L1 offset (from the control block) of stream byte `at`, and the bytes contiguous from it
 *  (0 past the stream's end). */
static inline uint32_t pn_tt_tl_stream_offset(uint32_t capacity, uint32_t at, uint32_t *run)
{
    const uint32_t tail = pn_tt_tl_tail_bytes(capacity);
    uint32_t k;

    if (at < tail) {
        *run = tail - at;
        return PN_TT_TL_TAIL_END - tail + at;
    }
    at -= tail;
    for (k = 0; k < PN_TT_TL_SEGMENTS; k++) {
        const uint32_t length = pn_tt_tl_segment[k][1] - pn_tt_tl_segment[k][0];

        if (at < length) {
            *run = length - at;
            return pn_tt_tl_segment[k][0] + at;
        }
        at -= length;
    }
    *run = 0u;
    return 0u;
}

/** The card's stream writer, bit for bit (tests and the e2e card model). */
typedef struct pn_tt_tl_stream_writer {
    uint16_t *halfwords;     /**< the processor's stream */
    uint32_t limit;          /**< its capacity in halfwords */
    uint32_t used;           /**< halfwords written */
    bool full;
    bool base_ok;
    uint32_t base;
} pn_tt_tl_stream_writer;

/** Append one record exactly as ftq_tl_append() does. false once the stream is full. */
static inline bool pn_tt_tl_stream_append(pn_tt_tl_stream_writer *w, uint32_t pickup,
                                          uint32_t first, uint32_t end)
{
    const uint32_t gap = pickup - w->base;
    const bool anchor = !w->base_ok || gap >= PN_TT_TL_ANCHOR_TICKS;
    uint32_t at = w->used, start;

    if (w->full || at + (anchor ? 5u : 3u) > w->limit) {
        w->full = true;
        return false;
    }
    if (anchor) {
        w->halfwords[at++] = PN_TT_TL_MARKER;
        w->halfwords[at++] = (uint16_t)(pickup & 0xFFFFu);
        w->halfwords[at++] = (uint16_t)(pickup >> 16);
        start = pickup;
    } else {
        uint32_t ticks = 0u;
        const uint32_t code = pn_tt_tl_encode(gap);

        w->halfwords[at++] = (uint16_t)code;
        (void)pn_tt_tl_decode(code, &ticks);
        start = w->base + ticks;
    }
    w->halfwords[at++] = (uint16_t)first;
    w->halfwords[at++] = (uint16_t)end;
    w->used = at;
    w->base_ok = end < PN_TT_TL_CODE_SATURATED;
    if (w->base_ok) {
        uint32_t ticks = 0u;

        (void)pn_tt_tl_decode(end, &ticks);
        start += ticks;
    }
    w->base = start;
    return true;
}

/**
 * Decode a processor's stream into records {pickup clock, first | end << 16}.
 * @return records decoded (stops at `max`, at the end of `count` halfwords, or at a
 *         truncated record); *out_bad set when the stream is malformed
 */
static inline uint32_t pn_tt_tl_stream_decode(const uint16_t *halfwords, uint32_t count,
                                              uint32_t (*records)[2], uint32_t max,
                                              bool *out_bad)
{
    uint32_t at = 0u, n = 0u, base = 0u;
    bool base_ok = false;

    *out_bad = false;
    while (at < count && n < max) {
        uint32_t pickup, ticks = 0u;

        if (halfwords[at] == PN_TT_TL_MARKER) {
            if (at + 5u > count)
                break;
            pickup = (uint32_t)halfwords[at + 1u] | ((uint32_t)halfwords[at + 2u] << 16);
            at += 3u;
        } else {
            if (!base_ok || at + 3u > count || !pn_tt_tl_decode(halfwords[at], &ticks)) {
                *out_bad = true;
                break;
            }
            pickup = base + ticks;
            at += 1u;
        }
        records[n][0] = pickup;
        records[n][1] = (uint32_t)halfwords[at] | ((uint32_t)halfwords[at + 1u] << 16);
        at += 2u;
        n++;
        base_ok = pn_tt_tl_decode(records[n - 1u][1] >> 16, &ticks);
        base = pickup + (base_ok ? ticks : 0u);
    }
    if (at < count && n < max)
        *out_bad = true;
    return n;
}

#ifdef __cplusplus
}
#endif

#endif /* PANTHEON_PN_TT_TIMELINE_WIRE_H */
