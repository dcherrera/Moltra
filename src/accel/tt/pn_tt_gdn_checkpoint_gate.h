/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_gdn_checkpoint_gate.h
 * @brief When the multi-turn checkpoint capture may copy (pn_tt_gdn_checkpoint.c), as a pure rule
 *        a host test can hold: the copy is a puller DRAM-to-DRAM copy of the carried regions, so
 *        it needs the regions allocated, not a running GDN residency.
 *
 * A long prompt's prefill LEND (pn_tt_prefill_lend.h: Qwen3.8 from 16,384 rows) stops the decode
 * GDN residencies for the whole prompt, their state in the regions. A gate on the residency
 * running refused every capture there, so no long prompt ever had a checkpoint and every later
 * turn of its conversation re-prefilled (2026-12-02, U.4: warm turn 2 on a 28k prefix, 227 s).
 *
 * @status Used by pn_tt_gdn_checkpoint_capture_layer; tests/test_tt_gdn_ckpt_gate.c.
 * @issues None
 * @todo   None
 */
#ifndef PN_TT_GDN_CHECKPOINT_GATE_H
#define PN_TT_GDN_CHECKPOINT_GATE_H

#include <stdbool.h>

/**
 * May a checkpoint capture copy now?
 *
 * @param regions_allocated  the device's carried GDN regions exist
 * @param residency_running  the decode GDN residency runs (false while a prefill lends it)
 * @param red_armed_only     RED `ckpt_capture_armed_only`: the old rule (running required)
 * @return true when the capture may copy
 */
static inline bool pn_tt_gdn_ckpt_capture_allowed(bool regions_allocated, bool residency_running,
                                                  bool red_armed_only)
{
    if (!regions_allocated)
        return false;
    return !red_armed_only || residency_running;
}

#endif /* PN_TT_GDN_CHECKPOINT_GATE_H */
