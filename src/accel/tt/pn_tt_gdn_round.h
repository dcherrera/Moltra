/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_gdn_round.h
 * @brief The GDN state precision knob (`PN_TT_GDN_ROUND`): 1 = d1, foundry's `gdn` and `gdnc`
 *        add 0x1000 to the fp32 state words before each state pack; 2 = dswap1, d1 plus the
 *        decode decay multiplied from SrcA (a 9-bit-rounded tile) with the state in SrcB, so the
 *        state's decay read keeps all 10 Tf32 bits (in a multiply SrcA keeps only 9).
 *
 * @status Added 2026-11-27 (d1, dswap1). Default dswap1 (D3).
 * @issues None
 * @todo None
 *
 * The STORED state is the computed value plus up to half a Tf32 ulp. Every reader of the
 * state bytes is either a gdn / gdnc FPU unpack (it truncates the bias away) or a byte copy
 * between card buffers that feeds one later (prefix checkpoint, state home slices, gdnc state
 * banks, verify slots are handle swaps): none consumes the values on the host. The one host
 * read is the `PN_TT_GDN_SELFCHECK` NAME probe, which prints and compares mismatches only.
 *
 * Pure apart from the cached environment read (tests/test_tt_gdn_round.c).
 */
#ifndef PN_TT_GDN_ROUND_H
#define PN_TT_GDN_ROUND_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** `PN_TT_GDN_ROUND` levels. */
#define PN_TT_GDN_ROUND_OFF 0u
/** d1: the state round bias alone. */
#define PN_TT_GDN_ROUND_D1 1u
/** dswap1: d1, plus the gdn decode decay multiplied from SrcA (a 9-bit-rounded full tile) with
 *  the state in SrcB (foundry kGdnFlagDecaySwap). gdnc gets d1 only. */
#define PN_TT_GDN_ROUND_DSWAP1 2u
/** Unset or empty `PN_TT_GDN_ROUND`: dswap1 (the exact profile's numerics; "0" turns it off). */
#define PN_TT_GDN_ROUND_DEFAULT PN_TT_GDN_ROUND_DSWAP1

/**
 * A `PN_TT_GDN_ROUND` value as a level: unset or empty is the default (dswap1), "0" off, "1" d1,
 * "2" dswap1; any other value is off (and the caller says so).
 *
 * @param value  the environment value, or NULL
 * @return       the level
 *
 * Thread-safe: yes    Reentrant: yes    Signal-safe: yes
 */
uint32_t pn_tt_gdn_round_parse(const char *value);

/**
 * `PN_TT_GDN_ROUND`, read once per process (default dswap1). Says so on stderr once when on, and
 * names a value it does not know.
 *
 * Thread-safe: no (first call)    Reentrant: no    Signal-safe: no
 */
uint32_t pn_tt_gdn_round_level(void);

/**
 * The `gdn` request flag bits for a descriptor of `phase` at `level`: PHASE DELTA gets
 * FT_TT_OP_GDN_FLAG_STATE_ROUND from d1 up and FT_TT_OP_GDN_FLAG_DECAY_SWAP at dswap1; CONV
 * gets nothing (foundry refuses both there).
 *
 * Thread-safe: yes    Reentrant: yes    Signal-safe: yes
 */
uint32_t pn_tt_gdn_round_gdn_flags(uint32_t phase, uint32_t level);

/**
 * The `gdnc` `delta_flags` bits for a descriptor of `phase` at `level`:
 * FT_TT_OP_GDNC_DELTA_FLAG_STATE_ROUND for PHASE DELTA from d1 up, else 0.
 *
 * Thread-safe: yes    Reentrant: yes    Signal-safe: yes
 */
uint32_t pn_tt_gdn_round_gdnc_flags(uint32_t phase, uint32_t level);

#ifdef __cplusplus
}
#endif

#endif /* PN_TT_GDN_ROUND_H */
