/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_tt_gdn_state_slices.c — Gb's slice arithmetic (pn_tt_gdn_state_slices.h), NO CARD.
 *
 * A wrong base puts a member's DELTA on another head's state with no error anywhere, so every
 * member range must resolve to its own slice and bytes, and a range that straddles two slices
 * must be refused (the kernel reads one bank a descriptor). Build with
 * -DPN_TT_GDN_STATE_SLICES_RED to see the straddle check fail.
 */
#include "../src/accel/tt/pn_tt_gdn_state_slices.h"

#include <stdint.h>
#include <stdio.h>

static int g_failed, g_run;

static void check(int ok, const char *what)
{
    g_run++;
    if (!ok) {
        g_failed++;
        fprintf(stderr, "FAIL %s\n", what);
    }
}

int main(void)
{
    enum { HEADS = 48, CUT = 3, BANKS = 8, HEAD_BYTES = 128 * 128 * 4 };
    pn_tt_gdn_state_slice slices[HEADS];
    const uint32_t count = pn_tt_gdn_state_slice_count(HEADS, CUT);
    uint32_t i, bank, base, banks_used = 0u, wrong = 0u;

    check(count == 16u, "48 heads cut by 3 is 16 slices");
    check(pn_tt_gdn_state_slice_count(HEADS, 5u) == 0u, "a cut that does not divide is refused");
    check(pn_tt_gdn_state_slice_count(HEADS, 0u) == 0u, "a zero cut is refused");
    check(pn_tt_gdn_state_slice_count(HEADS, 2u) == 24u, "the 24 x 2 re-cut");
    for (i = 0; i < count; i++) {
        slices[i].head_first = i * CUT;
        slices[i].head_count = CUT;
        slices[i].bank = pn_tt_gdn_state_slice_bank(5u, i, BANKS);
        slices[i].address = 0x40000000u + i * 0x00100000u;
        banks_used |= 1u << slices[i].bank;
    }
    check(slices[0].bank == 6u, "slice 0 goes to the bank after the region's");
    check(banks_used == 0xFFu, "16 slices use all 8 banks");
    for (i = 0; i < 8u; i++)
        check(pn_tt_gdn_state_slice_bank(5u, i, BANKS) !=
                  pn_tt_gdn_state_slice_bank(5u, i + 1u, BANKS),
              "neighbouring slices are in different banks");
    /* Every member of the 16 x 3 split: base + head * head_bytes is that head in its slice. */
    for (i = 0; i < count; i++) {
        uint32_t h;

        if (!pn_tt_gdn_state_slice_base(slices, count, i * CUT, CUT, HEAD_BYTES, &bank, &base)) {
            wrong++;
            continue;
        }
        for (h = i * CUT; h < (i + 1u) * CUT; h++)
            if (bank != slices[i].bank ||
                base + h * (uint32_t)HEAD_BYTES !=
                    slices[i].address + (h - i * CUT) * (uint32_t)HEAD_BYTES)
                wrong++;
    }
    check(wrong == 0u, "every 3-head member resolves to its own slice and bytes");
    check(pn_tt_gdn_state_slice_base(slices, count, 2u, 2u, HEAD_BYTES, &bank, &base) == 0,
          "a range straddling two slices is refused");
    check(pn_tt_gdn_state_slice_base(slices, count, 3u, 1u, HEAD_BYTES, &bank, &base) &&
              base + 3u * (uint32_t)HEAD_BYTES == slices[1].address,
          "a one-head range inside a slice");
    check(pn_tt_gdn_state_slice_base(slices, count, 48u, 1u, HEAD_BYTES, &bank, &base) == 0,
          "a head past the layer is refused");
    slices[15].address = 10u * HEAD_BYTES;
    check(pn_tt_gdn_state_slice_base(slices, count, 45u, 3u, HEAD_BYTES, &bank, &base) == 0,
          "a base that would go below 0 is refused");
    check(pn_tt_gdn_state_slice_for(slices, count, 7u) == &slices[2], "head 7 is in slice 2");
    check(pn_tt_gdn_state_slice_for(NULL, 0u, 0u) == NULL, "no table, no slice");
    printf("test_tt_gdn_state_slices: %d checks, %d failed\n", g_run, g_failed);
    return g_failed ? 1 : 0;
}
