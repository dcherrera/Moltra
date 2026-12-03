/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_gdn_round.c
 * @brief Implementation of the GDN state round bias knob (pn_tt_gdn_round.h).
 *
 * @status None
 * @issues None
 * @todo None
 */
#include "pn_tt_gdn_round.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tt/ft_tt_op_gdn.h"
#include "tt/ft_tt_op_gdnc.h"

uint32_t pn_tt_gdn_round_parse(const char *value)
{
    if (value == NULL || *value == '\0')
        return PN_TT_GDN_ROUND_DEFAULT;
    if (strcmp(value, "0") == 0)
        return PN_TT_GDN_ROUND_OFF;
    if (strcmp(value, "1") == 0)
        return PN_TT_GDN_ROUND_D1;
    if (strcmp(value, "2") == 0)
        return PN_TT_GDN_ROUND_DSWAP1;
    return PN_TT_GDN_ROUND_OFF;
}

uint32_t pn_tt_gdn_round_level(void)
{
    static int cached = -1;

    if (cached < 0) {
        const char *value = getenv("PN_TT_GDN_ROUND");

        cached = (int)pn_tt_gdn_round_parse(value);
        if (cached == (int)PN_TT_GDN_ROUND_OFF && value != NULL && *value != '\0' &&
            strcmp(value, "0") != 0)
            fprintf(stderr, "pn_tt: PN_TT_GDN_ROUND=%s is not 0, 1 or 2; the GDN state round "
                            "is off\n", value);
        if (cached == (int)PN_TT_GDN_ROUND_D1)
            fprintf(stderr, "pn_tt: gdn state round bias ON (PN_TT_GDN_ROUND=1, d1): the gdn / "
                            "gdnc state packs add 0x1000, Tf32 reads round\n");
        if (cached == (int)PN_TT_GDN_ROUND_DSWAP1)
            fprintf(stderr, "pn_tt: gdn state round bias ON (PN_TT_GDN_ROUND=2, dswap1, the "
                            "default): d1, plus "
                            "the decode decay from SrcA as a 9-bit tile, the state in SrcB\n");
    }
    return (uint32_t)cached;
}

uint32_t pn_tt_gdn_round_gdn_flags(uint32_t phase, uint32_t level)
{
    uint32_t flags = 0u;

#ifndef PN_TT_GDN_ROUND_RED
    if (phase != FT_TT_OP_GDN_PHASE_DELTA)
        return 0u;
#else
    (void)phase; /* RED: CONV gets the bits too, which foundry refuses */
#endif
    if (level >= PN_TT_GDN_ROUND_D1)
        flags |= FT_TT_OP_GDN_FLAG_STATE_ROUND;
    if (level >= PN_TT_GDN_ROUND_DSWAP1)
        flags |= FT_TT_OP_GDN_FLAG_DECAY_SWAP;
    return flags;
}

uint32_t pn_tt_gdn_round_gdnc_flags(uint32_t phase, uint32_t level)
{
    return (level >= PN_TT_GDN_ROUND_D1 && phase == FT_TT_OP_GDNC_PHASE_DELTA)
               ? FT_TT_OP_GDNC_DELTA_FLAG_STATE_ROUND
               : 0u;
}
