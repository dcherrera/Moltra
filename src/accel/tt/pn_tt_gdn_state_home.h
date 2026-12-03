/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_gdn_state_home.h
 * @brief Gb, THE DECODE GDN STATE HOME: where a layer's recurrent state lives between DELTA
 *        descriptors — the canonical region (one bank) or bank-spread slices.
 *
 * @status Added 2026-11-20 (Gb).
 * @issues None
 * @todo None
 *
 * Every DELTA reads and writes its layer's whole state. In the region that is 6 MB a layer
 * through ONE DRAM bank (~100 µs, the gdn reader's "DELTA barrier");
 * in slices spread over the banks the members' traffic runs in parallel. The slices are the
 * gdnc prefill's STATE BANKS buffers (one per gdnc member, `v_heads / gdnc_members` heads
 * each, bank `region + 1 + m`), so Gb costs no DRAM; the table is keyed by head range, so a
 * DELTA split whose members each fall inside one slice (Qwen3.8: 16 x 3 heads in 8 x 6) or
 * a persistent role table re-cutting it reads by address.
 *
 * ONE SWITCH, NO FORWARD STATE: pn_tt_gdn_state_to_slices() / pn_tt_gdn_state_to_region()
 * copy every layer (on-card DRAM copies, bit for bit) and are idempotent. The decode DELTA
 * split moves the state to the slices on first use; every canonical consumer (gdnc prefill,
 * the k1 verify and its snapshot slots, checkpoints, zeroing, downloads, probes) moves it back
 * first. The bytes and the per-head [S, S] fp32 layout never change, so the copies are exact.
 *
 * `PN_TT_GDN_STATE_HOME`: 1 slices for plain decode, 0 region always; unset = the load's
 * preference (on for Qwen3.8-27B, qwen35moe_tt_decode_defaults.h).
 */
#ifndef PN_TT_GDN_STATE_HOME_H
#define PN_TT_GDN_STATE_HOME_H

#ifdef USE_TT

#include <stdbool.h>
#include <stdint.h>

#include "pn_tt_device.h"
#include "pn_tt_gdn_state_slices.h"
#include "tt/ft_tt_op_dispatch.h"

/** The load's default for `PN_TT_GDN_STATE_HOME` when the env is unset. Thread-safe: no. */
void pn_tt_device_prefer_gdn_state_home(pn_tt_device *device, bool on);

/** True when the decode DELTA may use the slices (the knob; the table must also be armed). */
bool pn_tt_gdn_state_home_mode(void);

/**
 * Build the slice table from the gdnc STATE BANKS buffers (allocated at the gdnc arm). Call
 * after both families have armed.
 *
 * @return 0 armed, 1 not armed (no gdnc slices, or heads that do not divide; said once on
 *         stderr), -1 out of memory
 */
int pn_tt_gdn_state_home_arm(pn_tt_device *device);

/** Free the table (the buffers are gdnc's). */
void pn_tt_gdn_state_home_release(pn_tt_device *device);

/** True when the table is armed and not held to the region. */
bool pn_tt_gdn_state_home_armed(const pn_tt_device *device);

/** True when the live state is in the slices (the region is stale). */
bool pn_tt_gdn_state_home_is_slices(const pn_tt_device *device);

/**
 * Move every layer's state to the slices (no-op when already there). Refuses (-1) while a
 * gdnc band loop holds a layer's slices.
 */
int pn_tt_gdn_state_to_slices(pn_tt_device *device);

/** Move every layer's state back to the region (no-op when already there). 0 / -1. */
int pn_tt_gdn_state_to_region(pn_tt_device *device);

/**
 * Move the state to the region and keep it there for the rest of this load (a speculative
 * session streams its verifies, and a copy cannot run inside a stream). 0 / -1.
 */
int pn_tt_gdn_state_home_hold_region(pn_tt_device *device);

/** The region was rewritten in place (zeroed, restored): it is the home again, no copy. */
void pn_tt_gdn_state_home_mark_region(pn_tt_device *device);

/**
 * One layer's slice table (for a role table re-reading it): `*count` slices ascending by
 * head, or NULL when not armed.
 */
const pn_tt_gdn_state_slice *pn_tt_gdn_state_home_slices(const pn_tt_device *device,
                                                         uint32_t layer, uint32_t *count);

/**
 * The state operand a DELTA over heads [head_first, head_first + head_count) of the layer
 * whose region is `region` takes while the home is the slices: the slice's bank and the base
 * `slice − head_first(slice) × head_bytes`. False (use the region) when not armed, not in the
 * slices, `region` is no layer's, or the heads cross a slice.
 */
bool pn_tt_gdn_state_home_operand(const pn_tt_device *device, const ft_tt_op_operand *region,
                                  uint32_t head_first, uint32_t head_count,
                                  ft_tt_op_operand *out);

#endif /* USE_TT */
#endif /* PN_TT_GDN_STATE_HOME_H */
