/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_tt_ikattn.h
 * @brief  Inkling 2's attention on the card: the biased, sinked flash decode (foundry ft_tt_op_ikattn.h) on one
 *         residency per KV group, every visit's K / V cache in card DRAM, and each stored layer's bias table
 *         (relative bias by distance, the sliding window as the table's mask column) in its constants operand.
 * One call per visit runs every group's descriptor at once (one core each) and awaits them. PN_IK_TT_ATTN_SPLIT=N
 * (1 .. heads a group) splits each group's Q heads over N members: each reads its group's cache and computes its
 * group's K / V pre-ops itself (the same values, so every member writes the same cache row), with its own history
 * ring, and attends for its heads only. PN_IK_TT_ATTN_LIVE / _BATCH / _ONCE (0 or 1, default 0) set every descriptor's
 * fixed-cost flags (foundry ft_tt_op_ikattn.h: only the live blocks run; the pre-ops' reads under one barrier; the
 * zeros and seed constants once a residency), each exact. PN_IK_TT_ATTN_ROLES=1 (the pre arm at a split of 3) splits
 * a group's pre-ops by role (foundry FT_TT_OP_IKATTN_FLAG_ROLES): its K row on part 0, its V row on part 2, each once
 * a group, the members synced on the card by a ticket a run. The cache holds the
 * positions in order (no ring yet): a sliding-window visit reads from the window's first position tile, so its
 * cost stays at <= window + 31 positions however long the context.
 * Every input reaches the card as three bf16 pieces whose sum is the fp32 value (ft_tt_op_ikattn.h): the caches hold
 * each position's rows three times, the query and the aux operand are uploaded split (pn_tt_ikattn_split3).
 * @status New 2026-12-18. The K / V rows come from the host (pn_tt_ikattn_append). Hi / lo 2026-12-23; three
 *         pieces 2026-12-24.
 * @issues One sequence at a time (the caller binds it); positions in order, ctx positions a visit.
 * @todo   None
 */
#ifndef PN_TT_IKATTN_H
#define PN_TT_IKATTN_H

#include <stdint.h>

#include "pn_tt_device.h"
#include "tt/ft_tt_queue.h"

typedef struct pn_tt_ikattn pn_tt_ikattn;

/** One stored layer's bias: rel_bias [rel_rows][16] fp32 (distance-major), `window` 0 (global) or the sliding
 *  window (positions at distance >= window are masked). */
typedef struct {
    const float *rel_bias;
    uint32_t rel_rows;
    uint32_t window;
    /* the pre-ops' constants (pn_tt_ikattn_arm with `pre`): conv taps [kv_heads * head_dim][4], the q and
     * relative-query clip scales, the thresholds */
    const float *k_conv, *v_conv, *q_clip, *rel_clip_scale;
    float qk_clip, rel_clip, eps;
} pn_tt_ikattn_layer;

/** Member m's share of a split arm (pn_tt_ikattn_member_plan): its KV group, its Q heads, its history ring, its role
 *  in the group's pre-ops (pn_tt_ikattn_member_role). */
typedef struct {
    uint32_t group, q_first, q_rows, ring, role;
} pn_tt_ikattn_member;

/** Part `part`'s role in its group's pre-ops (foundry FT_TT_OP_IKATTN_ROLE_*): with `roles` at a split of 3, part 0
 *  runs the K row, part 1 its Q only, part 2 the V row (each row once a group); otherwise every member runs all. */
uint32_t pn_tt_ikattn_member_role(uint32_t split, uint32_t part, int roles);

/** Member m (0 .. kv_heads x split - 1; part m / kv_heads of group m % kv_heads) of `split` members a group of `q_rows`
 *  heads: part p takes heads p x q_rows / split .. (p + 1) x q_rows / split - 1 of its group; ring m.
 *  @return 0, or -1 (split 0 or > q_rows, m out of range) */
int pn_tt_ikattn_member_plan(uint32_t q_rows, uint32_t kv_heads, uint32_t split, uint32_t m, pn_tt_ikattn_member *out);

/**
 * Arm `kv_heads` x PN_IK_TT_ATTN_SPLIT residencies of the `ikattn` program (cores from PN_IK_TT_ATTN_CORES, a list or
 * range, default 50-57; split: 50-57,120-135), allocate `slots` caches of `ctx` positions, and build + upload `layers`
 * bias tables.
 * @return the handle, or NULL with the reason on stderr (nothing left armed)
 */
pn_tt_ikattn *pn_tt_ikattn_arm(pn_tt_device *device, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
                               uint32_t ctx, uint32_t slots, const pn_tt_ikattn_layer *layers, uint32_t layer_count,
                               int pre);

/** x as the three bf16 pieces the card takes (p0 = bf16(x), p1 = bf16(x - p0), p2 = bf16(x - p0 - p1)), each returned
 *  as an fp32. */
void pn_tt_ikattn_split3(float x, float p[3]);

/** Write position `pos`'s K and V rows ([kv_heads * head_dim] each, fp32 -> three bf16 pieces) into slot `slot`'s
 *  cache. */
int pn_tt_ikattn_append(pn_tt_ikattn *a, uint32_t slot, uint32_t pos, const float *k, const float *v);

/**
 * Attention of the query at `pos` over slot `slot`'s positions 0..pos with stored layer `layer`'s bias:
 * `query` the scaled query q x 1/sqrt(head_dim) as three pieces, 3 x head_dim values a head (piece 0, 1, 2; row 0),
 * `aux` (logical tile 0 the sinks, then the relative queries, each logical tile a piece triple; ft_tt_op_ikattn.h),
 * `output` [q_heads * head_dim]. `gate` [q_heads * head_dim] (row 0, written before this call) or NULL: output =
 * sigmoid(gate) x attention, fused in the attention's last step (fp32, one rounding). Every group at once, then
 * awaited.
 * @return 0, or -1 with the reason on stderr
 */
int pn_tt_ikattn_run(pn_tt_ikattn *a, uint32_t slot, uint32_t layer, uint32_t pos, const pn_tt_activation *query,
                     const pn_tt_activation *aux, const pn_tt_activation *gate, const pn_tt_activation *output);

/** The raw strip's layout for pn_tt_ikattn_run_pre: tile offsets of k, v, r, the sink and the two tap tiles after
 *  q at tile 0. */
typedef struct {
    uint32_t k, v, r, sink, tk, tv;
} pn_tt_ikattn_raw;

/**
 * The `pre` arm's call (the `ikattn_pre` program): the pre-ops of every group in its reader from `raw` (the visit's
 * projections as the matmuls wrote them), then the attention, as pn_tt_ikattn_run. The K / V rows and the history
 * ring are the card's; nothing is appended by the host. `global`: dynamic taps and tau. `gate` as pn_tt_ikattn_run.
 * @return 0, or -1 with the reason on stderr
 */
int pn_tt_ikattn_run_pre(pn_tt_ikattn *a, uint32_t slot, uint32_t layer, uint32_t pos, const pn_tt_activation *raw,
                         const pn_tt_ikattn_raw *layout, int global, float tau, const pn_tt_activation *gate,
                         const pn_tt_activation *output);

/**
 * THE HAND-OFF: pn_tt_ikattn_run_pre with no host await on either side. The projections are NOT flushed: each
 * member's descriptor waits on the card until `producer` (pn_tt_group_chain_proof: the dense chain's member 0) has
 * completed everything issued to it; member 0 then runs a NOP gated on each other member, so member 0's count
 * (pn_tt_ikattn_proof) proves the whole run. Nothing is awaited until pn_tt_ikattn_settle (any other ikattn call
 * settles first). `producer` NULL: -1.
 */
int pn_tt_ikattn_run_pre_gated(pn_tt_ikattn *a, uint32_t slot, uint32_t layer, uint32_t pos,
                               const pn_tt_activation *raw, const pn_tt_ikattn_raw *layout, int global, float tau,
                               const pn_tt_activation *gate, const pn_tt_activation *output,
                               const ft_tt_queue *producer);
/** The queue whose count proves a pending gated run (member 0's), or NULL when none is pending. */
const ft_tt_queue *pn_tt_ikattn_proof(const pn_tt_ikattn *a);
/** After the gated run's consumer: `consumer_ok` (it completed) proves the run complete; otherwise every member is
 *  awaited here, so a failure surfaces. 0 or -1; 0 with nothing pending. */
int pn_tt_ikattn_settle(pn_tt_ikattn *a, int consumer_ok);
/** Gated runs their consumer proved. */
uint64_t pn_tt_ikattn_hand_offs(const pn_tt_ikattn *a);

/** One line: descriptors run, host wall a token. */
void pn_tt_ikattn_report(const pn_tt_ikattn *a, double tokens);
/** The census: each member's busy clock (control words 12-15, resident_busy_clock.h) into w, at most max. The count read. */
uint32_t pn_tt_ikattn_busy(const pn_tt_ikattn *a, uint32_t (*w)[4], uint32_t max);

/** Retire the residencies (by asking). NULL is a no-op. The DRAM stays with the device. */
void pn_tt_ikattn_release(pn_tt_ikattn *a);

#endif /* PN_TT_IKATTN_H */
