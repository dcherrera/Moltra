/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file qwen35moe_checkpoint_band.c
 * @brief Checkpoint position arithmetic (see qwen35moe_checkpoint_band.h).
 *
 * @status Complete.
 * @issues None
 * @todo None
 */

#include "qwen35moe_checkpoint_band.h"

int pn_qwen35_ckpt_band_at(int base, int batch_end, int ceiling)
{
    int limit = batch_end;
    int at;

    if (ceiling > 0 && ceiling < limit)
        limit = ceiling;
    if (limit <= base)
        return 0;
    at = base + ((limit - base) / PN_QWEN35_CKPT_BAND_ROWS) * PN_QWEN35_CKPT_BAND_ROWS;
    return at > base ? at : 0;
}

pn_qwen35_ckpt_band_action_t pn_qwen35_ckpt_band_action(int pending_at, int end, int synced)
{
    if (pending_at == 0 || end != pending_at)
        return PN_QWEN35_CKPT_BAND_SKIP;
#ifdef PN_QWEN35_CKPT_SYNC_RED
    (void)synced;   /* RED: an unsynced region is captured anyway */
    return PN_QWEN35_CKPT_BAND_CAPTURE;
#else
    return synced ? PN_QWEN35_CKPT_BAND_CAPTURE : PN_QWEN35_CKPT_BAND_REFUSE_UNSYNCED;
#endif
}
