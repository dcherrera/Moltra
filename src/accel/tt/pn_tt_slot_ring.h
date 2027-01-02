/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2027 David (Corey) Herrera */
/**
 * @file pn_tt_slot_ring.h
 * @brief THE SLOT RING: a streamed token's routing decisions kept on the card, read once after the token.
 * @status New 2027-01-02.
 * @issues None
 * @todo None
 *
 * The router writes each visit's routing slot at ONE place (pn_tt_moe.h), and the next visit's router overwrites it,
 * so a host that wants every visit's experts (the route trace, the index check) read the slot each visit. Inside a
 * streamed token (pn_tt_dispatch.h) that read is a real read: the stream drains before it (48 a token: 26 ms).
 * Here the puller keeps the slot instead: an AWAIT on the router's queue (its completion proves the slot
 * written), then an inline ROWCOPY of the slot's row 0 (the k <= 8 expert indices, one 32 B face row) into row
 * `visit % 32` of ring tile `visit / 32`. Both run in stream order, before the next visit's router is issued, so no
 * visit's row is overwritten before it is kept. After the stream ends, one DRAM read returns every visit's indices.
 *
 * Nothing the card computes changes: the experts read the slot itself, as before. What moves is when the host learns
 * the indices (after the token, not inside it).
 *
 * A tile row r holds two 32 B face rows: r < 16 at r * 32 and 512 + r * 32, r >= 16 at 1024 + (r - 16) * 32 and
 * 1536 + (r - 16) * 32 (resident_puller.c pull_row_copy); the indices are the first of the two.
 */
#ifndef PN_TT_SLOT_RING_H
#define PN_TT_SLOT_RING_H

#ifdef USE_TT

#include <stdint.h>

#include "pn_tt_device.h"

/** Visits one ring tile keeps (tile rows). */
#define PN_TT_SLOT_RING_ROWS 32u
/** Most visits a ring keeps. */
#define PN_TT_SLOT_RING_MAX_VISITS 128u
/** The bytes of one ring tile (bf16 32 x 32). */
#define PN_TT_SLOT_RING_TILE_BYTES 2048u

typedef struct {
    pn_tt_activation ring; /**< ceil(visits / 32) tiles, zeroed at alloc */
    uint32_t visits;
} pn_tt_slot_ring;

/** The byte offset of visit `visit`'s indices in the ring (pure; the puller's row layout). */
uint32_t pn_tt_slot_ring_offset(uint32_t visit);

/** Allocate (zeroed) a ring for `visits` visits. 0, or -1 (none) when visits is 0 or past the most. */
int pn_tt_slot_ring_alloc(pn_tt_device *device, uint32_t visits, pn_tt_slot_ring *out);

/**
 * Keep the routing slot as visit `visit`'s row, in the open stream: an AWAIT on the router's issued count, then the
 * ROWCOPY. RED `slot_ring_row_shift`: the row goes to visit + 1's place (the trace must DIFFER); RED
 * `slot_ring_no_await`: no AWAIT (the copy races the router).
 * @return 1 kept, 0 no stream open (the caller reads the slot itself), -1 the stream cannot (the stream then fails)
 */
int pn_tt_slot_ring_save(pn_tt_device *device, const pn_tt_slot_ring *ring, uint32_t visit);

/**
 * Read visits 0 .. visits-1 back after the stream ended: `out_index[v * k + r]` = visit v's rank-r expert. k is the
 * MoE block's (pn_tt_moe_slot_source). 0 or -1.
 */
int pn_tt_slot_ring_read(pn_tt_device *device, const pn_tt_slot_ring *ring, uint32_t visits, uint32_t k,
                         uint32_t *out_index);

#endif /* USE_TT */
#endif /* PN_TT_SLOT_RING_H */
