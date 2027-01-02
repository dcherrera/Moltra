/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_tt_ikres.h
 * @brief  Inkling 2's residual stream on the card (foundry ft_tt_op_ikres.h, program `ikres`): one residency, a pool
 *         of stream vectors (three exact bf16 pieces each: the host's fp32), the short convs with their residual adds
 *         (bit for bit the CPU's), and the depth mixes with their RMS norms (the card's arithmetic, not host-exact).
 * One call is one descriptor, awaited. The caller owns the pool's vector numbers and the history rings' order.
 * @status New 2026-12-24.
 * @issues None
 * @todo   None
 */
#ifndef PN_TT_IKRES_H
#define PN_TT_IKRES_H

#include <stdint.h>

#include "pn_tt_device.h"
#include "pn_tt_residency.h"

typedef struct pn_tt_ikres pn_tt_ikres;

/** A constant operand or a history ring in card DRAM. */
typedef struct {
    uint32_t bank, address;
} pn_tt_ikres_buffer;

/**
 * PN_IK_TT_MIX32=1 runs every depth mix at three pieces throughout (foundry kIrFlagMix32). PN_IK_TT_CONST_RESIDENT=1
 * keeps the constants in L1 from a residency's first descriptor, PN_IK_TT_GATHER_NOC=1 does the conv gather's row
 * copies as L1 NoC reads (each exact, read at arm). PN_IK_TT_MIX_CORES=N
 * (2..4) arms N - 1 siblings on PN_IK_TT_MIX_CORE_LIST (default 82,83,84) sharing the pool: a MIX of 2..N queries
 * without a norm (and not gated) goes out one query a member, in parallel, the same bytes as one descriptor.
 * Arm the program on one core (PN_IK_TT_STREAM_CORE, default 63), a pool of `vectors` stream vectors of
 * 32 * strip_tiles values, the constants (eps_mix 1e-6, `eps_norm`, `conv_scale`).
 * @return the handle, or NULL with the reason on stderr
 */
pn_tt_ikres *pn_tt_ikres_arm(pn_tt_device *device, uint32_t strip_tiles, uint32_t vectors, float eps_norm,
                             float conv_scale);
void pn_tt_ikres_release(pn_tt_ikres *r);
/* The ikres core's residency (for its replica table, pn_tt_publish_replica_map_to). */
const pn_tt_residency *pn_tt_ikres_residency(const pn_tt_ikres *r);
/** The replica table to the ikres core and every sibling (PN_IK_TT_MIX_CORES). 0 or -1. */
int pn_tt_ikres_publish_replicas(pn_tt_ikres *r);

/** Pool vector `v` from / to host fp32 (E values). */
int pn_tt_ikres_put(pn_tt_ikres *r, uint32_t v, const float *x);
int pn_tt_ikres_get(pn_tt_ikres *r, uint32_t v, float *x);

/** Constant operands, built and uploaded once: conv taps w [E][4], `nq` queries [nq][E], gamma [E]. A history ring:
 *  three zeroed rows (pn_tt_ikres_zero_history clears one again). */
int pn_tt_ikres_taps(pn_tt_ikres *r, const float *w, pn_tt_ikres_buffer *out);
int pn_tt_ikres_queries(pn_tt_ikres *r, const float *q, uint32_t nq, pn_tt_ikres_buffer *out);
int pn_tt_ikres_gamma(pn_tt_ikres *r, const float *gamma, pn_tt_ikres_buffer *out);
int pn_tt_ikres_history(pn_tt_ikres *r, pn_tt_ikres_buffer *out);
int pn_tt_ikres_zero_history(pn_tt_ikres *r, const pn_tt_ikres_buffer *h);

/** pool[out] = conv(x; hist; taps) [+ pool[cur] when `residual`]; x then over the oldest row (`order` oldest first). */
int pn_tt_ikres_conv(pn_tt_ikres *r, uint32_t cur, uint32_t out, int residual, const pn_tt_activation *x,
                     const pn_tt_ikres_buffer *taps, const pn_tt_ikres_buffer *hist, const uint32_t order[3]);

/** pool[out] = pool[cur] + v, v uploaded from host fp32 (E values). */
int pn_tt_ikres_add(pn_tt_ikres *r, uint32_t cur, uint32_t out, const float *v);

/** The mix of `nr` pool vectors under `nq` queries into row 0 of `outputs` (output j at tile j * strip_tiles: one strip
 *  of nq * strip_tiles tiles); `gamma` NULL or the outputs' RMS norm. */
int pn_tt_ikres_mix(pn_tt_ikres *r, const uint32_t *rows, uint32_t nr, uint32_t nq, const pn_tt_ikres_buffer *queries,
                    const pn_tt_ikres_buffer *gamma, const pn_tt_activation *outputs);

/** pn_tt_ikres_mix without a norm, each output also as pool vector pool_out + j (its three pieces; the strips the same
 *  bytes as pn_tt_ikres_mix's). The rows must not be among those vectors. */
int pn_tt_ikres_mix_pool(pn_tt_ikres *r, const uint32_t *rows, uint32_t nr, uint32_t nq, const pn_tt_ikres_buffer *queries,
                         const pn_tt_activation *outputs, uint32_t pool_out);

/** A loop visit's FFN controller gates and FFN norm (build 19): ctl = (x - tanh(forget) x) + tanh(gain) msg from pool
 *  vectors x and msg (three pieces with `three`, else h + m), `gates` two strips (forget, then gain), out = the norm of
 *  ctl by `gamma` (pn_tt_ikres_gamma) into row 0 of `out`. */
int pn_tt_ikres_ctl(pn_tt_ikres *r, uint32_t x, uint32_t msg, const pn_tt_activation *gates,
                    const pn_tt_ikres_buffer *gamma, int three, const pn_tt_activation *out);

/** The depth mixes from the next descriptor on at three pieces (on) or hi / lo (off): PN_IK_TT_MIX32 changed after arm. */
void pn_tt_ikres_set_mix32(pn_tt_ikres *r, int on);

/** MIXes run one query a member (PN_IK_TT_MIX_CORES). */
uint64_t pn_tt_ikres_split_mixes(const pn_tt_ikres *r);
/** Descriptors run and their host wall (issue + await). */
void pn_tt_ikres_stats(const pn_tt_ikres *r, uint64_t *runs, double *seconds);
/** The census: the core's busy clock, control words 12-15 (resident_busy_clock.h). 0, or the read's error. */
int pn_tt_ikres_busy(const pn_tt_ikres *r, uint32_t w[4]);

/** THE HAND-OFF (no host await between the ikres and the norm that reads its output): the next ikres descriptor
 *  goes out without its await. A later ikres call, put or get awaits it first. */
void pn_tt_ikres_defer_next(pn_tt_ikres *r);
/** After a deferred descriptor: the device reduce's next descriptor waits on the card for it (its S2 gate,
 *  pn_tt_residency_gate_next); where the reduce cannot take a gate (a column split) it is awaited here. 0 or -1. */
int pn_tt_ikres_hand_off(pn_tt_ikres *r);
/** After the gated consumer: `consumer_ok` (it completed) proves the deferred descriptor complete; otherwise (or
 *  when no reduce descriptor took the gate) it is awaited here, so its own failure surfaces. 0 or -1. */
int pn_tt_ikres_hand_off_done(pn_tt_ikres *r, int consumer_ok);
/** Hand-offs the reduce proved. */
uint64_t pn_tt_ikres_hand_offs(const pn_tt_ikres *r);

/** THE TOKEN BRIDGE's ikres end: the next ikres descriptor (awaited as usual) waits on the card for `producer`. -1 (nothing
 *  recorded) when either side is not running, the residency is due to idle-retire, or a gate is already armed. */
int pn_tt_ikres_gate_next(pn_tt_ikres *r, const pn_tt_residency *producer);
/** After that descriptor: 1 when the gate went out with it, with no re-arm since, and `consumer_ok` (it completed):
 *  the producer's work is proven; else 0. Clears the gate either way. */
int pn_tt_ikres_gate_done(pn_tt_ikres *r, int consumer_ok);
/* NEVER TWO ikres DESCRIPTORS IN FLIGHT: the program's L1 staging is not flow-controlled across descriptors (a second
 * one issued behind an unawaited first hung a compute processor and wedged the core, 2027-01-01). */

#endif /* PN_TT_IKRES_H */
