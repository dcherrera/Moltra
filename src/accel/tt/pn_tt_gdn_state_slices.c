/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_gdn_state_slices.c
 * @brief Implementation of Gb's slice arithmetic (pn_tt_gdn_state_slices.h).
 *
 * @status None
 * @issues None
 * @todo None
 */
#include "pn_tt_gdn_state_slices.h"

#include <stddef.h>

uint32_t pn_tt_gdn_state_slice_count(uint32_t v_heads, uint32_t cut_heads)
{
    if (v_heads == 0u || cut_heads == 0u || v_heads % cut_heads != 0u)
        return 0u;
    return v_heads / cut_heads;
}

uint32_t pn_tt_gdn_state_slice_bank(uint32_t region_bank, uint32_t index, uint32_t banks)
{
    return banks ? (region_bank + 1u + index) % banks : 0u;
}

const pn_tt_gdn_state_slice *pn_tt_gdn_state_slice_for(const pn_tt_gdn_state_slice *slices,
                                                       uint32_t count, uint32_t head)
{
    uint32_t index;

    for (index = 0; slices && index < count; index++)
        if (head >= slices[index].head_first &&
            head - slices[index].head_first < slices[index].head_count)
            return &slices[index];
    return NULL;
}

bool pn_tt_gdn_state_slice_base(const pn_tt_gdn_state_slice *slices, uint32_t count,
                                uint32_t head_first, uint32_t head_count, uint32_t head_bytes,
                                uint32_t *out_bank, uint32_t *out_base)
{
    const pn_tt_gdn_state_slice *slice = pn_tt_gdn_state_slice_for(slices, count, head_first);
    uint64_t back;

    if (!slice || head_count == 0u || !out_bank || !out_base)
        return false;
#ifndef PN_TT_GDN_STATE_SLICES_RED
    if (head_first - slice->head_first + head_count > slice->head_count)
        return false;
#endif
    /* The kernel adds `head * head_bytes` from head 0: back the slice's address up by its own
     * first head, refusing a base that would have to go below the bank's 0. */
    back = (uint64_t)slice->head_first * head_bytes;
    if (back > slice->address)
        return false;
    *out_bank = slice->bank;
    *out_base = slice->address - (uint32_t)back;
    return true;
}
