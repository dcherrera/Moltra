/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_gdn_state_home.c
 * @brief Implementation of the decode GDN state home (pn_tt_gdn_state_home.h).
 *
 * @status None
 * @issues None
 * @todo None
 */
#ifdef USE_TT

#include "pn_tt_gdn_state_home.h"

#include <stdio.h>
#include <stdlib.h>

#include "pn_tt_device_internal.h"
#include "pn_tt_dispatch.h"

struct pn_tt_gdn_state_home_table {
    bool held;                     /**< pn_tt_gdn_state_home_hold_region(): the region, for good */
    uint32_t layers;
    uint32_t per_layer;           /**< slices a layer */
    uint32_t head_bytes;          /**< one v-head's [S, S] fp32 state */
    pn_tt_gdn_state_slice *slices; /**< `layers * per_layer`, layer-major, ascending heads */
    bool in_slices;
};

/* The load's preference (pn_tt_device_prefer_gdn_state_home); `PN_TT_GDN_STATE_HOME` wins. */
static uint32_t g_state_home_preferred;

void pn_tt_device_prefer_gdn_state_home(pn_tt_device *device, bool on)
{
    (void)device;
    g_state_home_preferred = on ? 1u : 0u;
}

bool pn_tt_gdn_state_home_mode(void)
{
    return pn_tt_env_u32("PN_TT_GDN_STATE_HOME", g_state_home_preferred) != 0u;
}

/* Set once an arm found nothing to home the state in, so it is said and tried once. */
static bool g_state_home_refused;

int pn_tt_gdn_state_home_arm(pn_tt_device *device)
{
    struct pn_tt_gdn_state_home_table *t;
    const uint32_t layers = device ? device->gdn_shape.layer_count : 0u;
    const uint32_t members = device ? device->gdnc_state_split_members : 0u;
    const uint32_t s = device ? device->gdn_shape.state_size : 0u;
    uint32_t layer, m;

    if (!device || device->gdn_home)
        return device ? 0 : -1;
    if (g_state_home_refused)
        return 1;
    if (!device->gdnc_state_split || members == 0u ||
        pn_tt_gdn_state_slice_count(device->gdn_shape.v_heads,
                                    device->gdn_shape.v_heads / members) != members) {
        fprintf(stderr, "pn_tt: gdn STATE HOME not armed — no gdnc state banks to home the "
                        "decode state in (the region stays the home)\n");
        g_state_home_refused = true;
        return 1;
    }
    t = calloc(1, sizeof(*t));
    if (!t)
        return -1;
    t->slices = calloc((size_t)layers * members, sizeof(*t->slices));
    if (!t->slices) {
        free(t);
        return -1;
    }
    t->layers = layers;
    t->per_layer = members;
    t->head_bytes = s * s * 4u;
    for (layer = 0; layer < layers; layer++)
        for (m = 0; m < members; m++) {
            pn_tt_gdn_state_slice *slice = &t->slices[(size_t)layer * members + m];
            const pn_tt_gdn_buffer *buffer = &device->gdnc_state_split[(size_t)layer * members + m];

            slice->head_count = device->gdn_shape.v_heads / members;
            slice->head_first = m * slice->head_count;
            slice->bank = buffer->bank;
            slice->address = buffer->address;
        }
    device->gdn_home = t;
    fprintf(stderr, "pn_tt: gdn STATE HOME armed — %u slices a layer (%u heads each) over the "
                    "gdnc state banks; plain decode keeps the state there\n",
            members, device->gdn_shape.v_heads / members);
    return 0;
}

void pn_tt_gdn_state_home_release(pn_tt_device *device)
{
    if (!device || !device->gdn_home)
        return;
    free(device->gdn_home->slices);
    free(device->gdn_home);
    device->gdn_home = NULL;
}

bool pn_tt_gdn_state_home_armed(const pn_tt_device *device)
{
    return device && device->gdn_home && !device->gdn_home->held;
}

int pn_tt_gdn_state_home_hold_region(pn_tt_device *device)
{
    if (!device || !device->gdn_home)
        return 0;
    device->gdn_home->held = true;
    return pn_tt_gdn_state_to_region(device);
}

bool pn_tt_gdn_state_home_is_slices(const pn_tt_device *device)
{
    return device && device->gdn_home && device->gdn_home->in_slices;
}

/** Copy every layer's slices to or from the region, `in` choosing slices <- region. */
static int state_home_copy(pn_tt_device *device, bool in)
{
    const struct pn_tt_gdn_state_home_table *t = device->gdn_home;
    uint32_t layer, m;

    for (layer = 0; layer < t->layers; layer++) {
        const pn_tt_gdn_buffer *region = &device->gdn_region[layer].state;

        for (m = 0; m < t->per_layer; m++) {
            const pn_tt_gdn_state_slice *slice = &t->slices[(size_t)layer * t->per_layer + m];
            const uint32_t at = region->address + slice->head_first * t->head_bytes;
            const size_t bytes = (size_t)slice->head_count * t->head_bytes;

            if (in ? pn_tt_copy_dram_oncard(device, region->bank, at, slice->bank,
                                            slice->address, bytes)
                   : pn_tt_copy_dram_oncard(device, slice->bank, slice->address, region->bank,
                                            at, bytes))
                return -1;
        }
    }
    return 0;
}

int pn_tt_gdn_state_to_slices(pn_tt_device *device)
{
    uint32_t layer;

    if (!device || !device->gdn_home)
        return -1;
    if (device->gdn_home->in_slices)
        return 0;
    for (layer = 0; layer < device->gdn_home->layers; layer++)
        if (device->gdnc_state_split_live && device->gdnc_state_split_live[layer])
            return -1; /* a gdnc band loop holds this layer's slices */
    if (state_home_copy(device, true) != 0) {
        fprintf(stderr, "pn_tt: gdn STATE HOME — the copy into the slices failed; the region "
                        "stays the home\n");
        return -1;
    }
    device->gdn_home->in_slices = true;
    return 0;
}

int pn_tt_gdn_state_to_region(pn_tt_device *device)
{
    if (!device || !device->gdn_home || !device->gdn_home->in_slices)
        return 0;
    if (state_home_copy(device, false) != 0) {
        fprintf(stderr, "pn_tt: gdn STATE HOME — the copy back to the region FAILED; the "
                        "decode state is only in the slices\n");
        return -1;
    }
    device->gdn_home->in_slices = false;
    return 0;
}

void pn_tt_gdn_state_home_mark_region(pn_tt_device *device)
{
    if (device && device->gdn_home)
        device->gdn_home->in_slices = false;
}

const pn_tt_gdn_state_slice *pn_tt_gdn_state_home_slices(const pn_tt_device *device,
                                                         uint32_t layer, uint32_t *count)
{
    const struct pn_tt_gdn_state_home_table *t = device ? device->gdn_home : NULL;

    if (!t || layer >= t->layers || !count)
        return NULL;
    *count = t->per_layer;
    return &t->slices[(size_t)layer * t->per_layer];
}

bool pn_tt_gdn_state_home_operand(const pn_tt_device *device, const ft_tt_op_operand *region,
                                  uint32_t head_first, uint32_t head_count,
                                  ft_tt_op_operand *out)
{
    const struct pn_tt_gdn_state_home_table *t = device ? device->gdn_home : NULL;
    uint32_t layer, bank, base;

    if (!t || !t->in_slices || !region || !out)
        return false;
    for (layer = 0; layer < t->layers; layer++) {
        const pn_tt_gdn_buffer *b = &device->gdn_region[layer].state;

        if (b->address == region->address && device->dram[b->bank].x == region->x &&
            device->dram[b->bank].y == region->y)
            break;
    }
    if (layer == t->layers ||
        !pn_tt_gdn_state_slice_base(&t->slices[(size_t)layer * t->per_layer], t->per_layer,
                                    head_first, head_count, t->head_bytes, &bank, &base))
        return false;
    *out = *region;
    out->x = (uint16_t)device->dram[bank].x;
    out->y = (uint16_t)device->dram[bank].y;
    out->address = base;
    /* RED `gdn_state_home_neighbour`: the member reads and writes its NEIGHBOUR's heads in the
     * same slice (still inside this slice, so a legal address in our own buffer; the wrong
     * heads' state): must DIFFER. */
    if (pn_tt_red("gdn_state_home_neighbour")) {
        const pn_tt_gdn_state_slice *slice = pn_tt_gdn_state_slice_for(
            &t->slices[(size_t)layer * t->per_layer], t->per_layer, head_first);
        const uint32_t into = head_first - slice->head_first;

        if (into + 2u * head_count <= slice->head_count)
            out->address += head_count * t->head_bytes;
        else if (into >= head_count)
            out->address -= head_count * t->head_bytes;
    }
    return true;
}

#endif /* USE_TT */
