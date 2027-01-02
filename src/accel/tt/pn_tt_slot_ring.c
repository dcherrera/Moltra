/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2027 David (Corey) Herrera */
/**
 * @file pn_tt_slot_ring.c
 * @brief The slot ring (pn_tt_slot_ring.h): each streamed visit's routing slot kept on the card by the puller.
 * @status New 2027-01-02.
 * @issues None
 * @todo None
 */
#ifdef USE_TT

#include "pn_tt_slot_ring.h"

#include <string.h>

#include "pn_tt_device_internal.h"
#include "pn_tt_dispatch.h"
#include "pn_tt_moe.h"

uint32_t pn_tt_slot_ring_offset(uint32_t visit)
{
    const uint32_t row = visit % PN_TT_SLOT_RING_ROWS;

    return (visit / PN_TT_SLOT_RING_ROWS) * PN_TT_SLOT_RING_TILE_BYTES + (row < 16u ? 0u : 1024u) + (row % 16u) * 32u;
}

int pn_tt_slot_ring_alloc(pn_tt_device *device, uint32_t visits, pn_tt_slot_ring *out)
{
    if (!device || !out || visits == 0u || visits > PN_TT_SLOT_RING_MAX_VISITS)
        return -1;
    memset(out, 0, sizeof(*out));
    if (pn_tt_activation_alloc(device, (visits + PN_TT_SLOT_RING_ROWS - 1u) / PN_TT_SLOT_RING_ROWS, &out->ring) != 0)
        return -1;
    out->visits = visits;
    return 0;
}

int pn_tt_slot_ring_save(pn_tt_device *device, const pn_tt_slot_ring *ring, uint32_t visit)
{
    pn_tt_activation slot, dst;
    const ft_tt_queue *router;
    uint32_t k;
    int rc;

    if (!device || !ring || ring->visits == 0u || visit >= ring->visits)
        return -1;
    if (pn_tt_red("slot_ring_row_shift"))
        visit = (visit + 1u) % ring->visits;
    if (pn_tt_moe_slot_source(device, &slot, &router, &k) != 0)
        return -1;
    rc = pn_tt_red("slot_ring_no_await") ? 1 : pn_tt_dispatch_stream_await(router->x, router->y, router->issued);
    if (rc != 1)
        return rc;
    dst = ring->ring;
    dst.tile_count = 1u;
    dst.address += (visit / PN_TT_SLOT_RING_ROWS) * PN_TT_SLOT_RING_TILE_BYTES;
    dst.replica_count = 1u;
    dst.replica_bank[0] = dst.bank;
    dst.replica_address[0] = dst.address;
    return pn_tt_row_copy(device, &slot, 0u, &dst, visit % PN_TT_SLOT_RING_ROWS) == 0 ? 1 : -1;
}

int pn_tt_slot_ring_read(pn_tt_device *device, const pn_tt_slot_ring *ring, uint32_t visits, uint32_t k,
                         uint32_t *out_index)
{
    uint32_t words[PN_TT_SLOT_RING_MAX_VISITS / PN_TT_SLOT_RING_ROWS * PN_TT_SLOT_RING_TILE_BYTES / 4u];
    const uint32_t tiles = (visits + PN_TT_SLOT_RING_ROWS - 1u) / PN_TT_SLOT_RING_ROWS;

    if (!device || !ring || !out_index || visits == 0u || visits > ring->visits || k == 0u || k > 8u ||
        pn_tt_read_dram(device, ring->ring.bank, ring->ring.address, words, tiles * PN_TT_SLOT_RING_TILE_BYTES) != 0)
        return -1;
    for (uint32_t v = 0; v < visits; v++)
        memcpy(&out_index[v * k], &words[pn_tt_slot_ring_offset(v) / 4u], k * sizeof(uint32_t));
    return 0;
}

#endif /* USE_TT */
