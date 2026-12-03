/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_gdn_state_slices.h
 * @brief Gb's placement arithmetic: a GDN layer's recurrent state cut into slices of
 *        `cut_heads` contiguous v-heads, each in its own DRAM bank, keyed by head range.
 *
 * @status Added 2026-11-20 (Gb).
 * @issues None
 * @todo None
 *
 * The decode DELTA moves the layer's whole state in and out through the bank it lives in;
 * one bank serves ~59 GB/s, and 6 MB a layer is ~100 µs. Slices in
 * different banks serve the members' reads in parallel. The cut is a parameter so another
 * member count (the persistent DELTA roles) re-cuts the same table. Head bytes and the
 * per-head [S, S] fp32 layout are unchanged, so every slice is a byte range of the region.
 *
 * Pure: no device (tests/test_tt_gdn_state_slices.c).
 */
#ifndef PN_TT_GDN_STATE_SLICES_H
#define PN_TT_GDN_STATE_SLICES_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** One slice: heads [head_first, head_first + head_count) in `bank` from `address`. */
typedef struct {
    uint32_t head_first;
    uint32_t head_count;
    uint32_t bank;
    uint32_t address;
} pn_tt_gdn_state_slice;

/**
 * How many slices a layer cuts into: `v_heads / cut_heads`, or 0 when the cut does not
 * divide the heads (or either is 0).
 */
uint32_t pn_tt_gdn_state_slice_count(uint32_t v_heads, uint32_t cut_heads);

/**
 * The bank slice `index` of a layer whose region lives in `region_bank` goes to: the next
 * banks round from the region's (`(region_bank + 1 + index) % banks`), so slice 0 never
 * shares the region's bank and `banks` consecutive slices use every bank once.
 */
uint32_t pn_tt_gdn_state_slice_bank(uint32_t region_bank, uint32_t index, uint32_t banks);

/**
 * The slice holding `head`, or NULL when no slice does.
 *
 * @param slices  one layer's slices, ascending by head_first, `count` of them
 */
const pn_tt_gdn_state_slice *pn_tt_gdn_state_slice_for(const pn_tt_gdn_state_slice *slices,
                                                       uint32_t count, uint32_t head);

/**
 * The state base a DELTA descriptor over heads [head_first, head_first + head_count) takes so
 * that `base + head * head_bytes` is that head's place in its slice — when all of those heads
 * are in ONE slice (the kernel reads one bank a descriptor).
 *
 * @param out_bank  the slice's bank
 * @param out_base  `slice.address - slice.head_first * head_bytes` (the base as if head 0)
 * @return true when the range is inside one slice and the base does not wrap below 0
 */
bool pn_tt_gdn_state_slice_base(const pn_tt_gdn_state_slice *slices, uint32_t count,
                                uint32_t head_first, uint32_t head_count, uint32_t head_bytes,
                                uint32_t *out_bank, uint32_t *out_base);

#ifdef __cplusplus
}
#endif

#endif /* PN_TT_GDN_STATE_SLICES_H */
