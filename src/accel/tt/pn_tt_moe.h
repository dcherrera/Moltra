/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_moe.h
 * @brief The routed-expert (MoE) block on the card: the router residency (`rtriad_router`),
 *        the expert residencies (`rtriad_bfp6`), the routing slot and the scale strip, and the
 *        expert stacks resident in DRAM.
 *
 * ---------------------------------------------------------------------------
 * ONE DECODE ROW, HOST-SYNCHRONOUS ORDERING
 * ---------------------------------------------------------------------------
 * The router (one core) runs the router matmul at fp32 output and the routing step in its
 * writer: top-k with the lowest-index tie rule, det-exp renormalised weights, sigmoid of the
 * shared-expert gate. It writes the ROUTING SLOT (k expert indices, then k weights) and the
 * SCALE STRIP (bf16, row 0: `expert_tiles` tiles of w_r per rank, then `shexp_tiles` of the
 * shared gate). The expert residencies read the slot on the card (indirect B operand: the
 * descriptor carries the stack base, the index is data), so no descriptor word moves with
 * the routing and dispatch replay stays valid.
 *
 * Ordering between the families is the host's: route, await; gate/up, await; the caller's
 * SwiGLU and scale multiply; down, await. Nothing here crosses the link but descriptors.
 *
 * Work split over the M expert members (any M up to PN_TT_MOE_MAX_MEMBERS):
 *   gate/up — the k x expert_tiles (rank, output column) cells, contiguous runs per member,
 *             one gate and one up descriptor per rank a run touches;
 *   down    — the hidden_tiles output columns, each descriptor K-concatenating the k experts
 *             (FT_TT_MOE_FLAG_K_EXPERTS), so the weighted sum is accumulated in rank order in
 *             DST: A is the rank-ordered scaled SwiGLU output.
 * Every expert of a stack sits whole in one bank at `base + e * stride`; every stack of a
 * model shares one stride (the reader's stride is per residency).
 *
 * Red arms (`PN_TT_RED=<name>`, each must DIFFER): moe_idx_shift (slot index + 1, host
 * write), moe_tie_flip / moe_weights_unnorm / moe_rank_permute (router writer red bits),
 * moe_stride_off (member stride one tile long), bfp6_expand_bit (the `rtriad_bfp6_red`
 * program: expander off by one bit).
 *
 * ---------------------------------------------------------------------------
 * NVFP4 EXPERTS + SIGMOID ROUTING (Inkling-2-Mini)
 * ---------------------------------------------------------------------------
 * `shape.format = PN_TT_MOE_FORMAT_NVFP4` arms `rtriad_nvfp4` members (576 B NVFP4_IN tiles, decoded
 * on the core, foundry resident_matmul_moe_protocol.h) and `shape.route_scale` (fp32 bits, nonzero)
 * puts the router in SIGMOID mode: sigmoid + fp32 bias top-k, renormalised x the scale, T2 folded
 * into the weight, T13 published in the slot. The router's side block (bias, T2, T13) sits right
 * after its B tiles (pn_tt_moe_place_router_sigmoid). One token:
 *   route; gate/up PAIRS (pn_tt_moe_gate_up_act: the epilogue applies T13 and the softcapped SwiGLU,
 *   one act tile per expert column), await; the caller's act x scale strip; down, await.
 * ONE STRIDE FOR BOTH STACKS: the reader's expert stride is one runtime arg a residency, and gate/up
 * (Kt x 2E tiles) and down (E x hidden tiles) differ, so an expert's w13 and w2 sit back to back,
 * `base + e * stride` and `base + e * stride + w13 bytes` (pn_tt_moe_place_nvfp4_experts); stride is
 * their sum. The K-depth a descriptor carries is E (one down expert's Kt; it divides gate/up's Kt).
 * Decode only: the rows / concat / LIST entry points refuse an NVFP4 block (prefill is not built yet).
 * Red arms: moe_down_offset (down reads the expert's w13 tiles), nvfp4_lut_bit (the
 * `rtriad_nvfp4_lutred` program), and the ones above.
 *
 * MXFP8 STACKS IN AN NVFP4 BLOCK (Inkling L20-23): `shape.mx_stride` nonzero makes every member
 * place rtriad_nvfp4's MXFP8 rings (cb 4 / 5, 72 Bfp8_b pages each) and pass the MXFP8 stride; a stack with
 * `format = PN_TT_MOE_FORMAT_MXFP8` (pn_tt_moe_place_mxfp8_experts_from: 1056 B a tile, per-column grouping)
 * is then read in MXFP8 mode by pn_tt_moe_gate_up_act and pn_tt_moe_down (the descriptor's FT_TT_MXFP8_FLAG,
 * gate/up at K-depth 18 so two chunks fit the rings, down at E). Red moe_mx_stride_off: the MXFP8 stride two
 * tiles long.
 *
 * @status Decode (one row) built, including NVFP4 + sigmoid decode and MXFP8 stacks.
 * @issues The expander is the reader's scalar loop (~3.4 us a tile a core).
 * @todo None
 */

#ifndef PN_TT_MOE_H
#define PN_TT_MOE_H

#ifdef USE_TT

#include <stdbool.h>
#include <stdint.h>

#include "pn_tt_device.h"
#include "pn_tt_residency.h"

/** Most expert residencies one block may arm. */
#define PN_TT_MOE_MAX_MEMBERS 96u
/** Most experts a token routes to (the slot and the writer's ceiling). */
#define PN_TT_MOE_MAX_K 8u

/** Expert weight format of a block (`pn_tt_moe_shape.format`). */
#define PN_TT_MOE_FORMAT_BFP6 0u  /**< Qwen3.6: Bfp6_b, expanded on the reader (rtriad_bfp6) */
#define PN_TT_MOE_FORMAT_NVFP4 1u /**< Inkling: NVFP4_IN, decoded on the core (rtriad_nvfp4) */
/** A STACK's format only (`pn_tt_moe_stack.format`): MXFP8 experts inside an NVFP4 block (Inkling L20-23),
 *  read by rtriad_nvfp4's MXFP8 mode at `pn_tt_moe_shape.mx_stride`. */
#define PN_TT_MOE_FORMAT_MXFP8 2u

/** Most DRAM banks one layer's NVFP4 / MXFP8 experts split over (`PN_TT_MOE_EXPERT_BANKS`). */
#define PN_TT_MOE_STACK_PARTS_MAX 8u

/** One bank's share of a split stack: its column block of every expert. */
typedef struct pn_tt_moe_stack_part {
    uint32_t bank;
    uint32_t address; /**< this stack's first column of the block, expert 0 */
    uint16_t x, y;
} pn_tt_moe_stack_part;

/** A routed-expert stack resident whole in one DRAM bank: expert e's N-major K x N panel at
 *  `address + e * stride`. SPLIT (`parts` > 0, NVFP4 / MXFP8 only): column block k of every expert
 *  (gate/up pairs k*P..k*P+P-1 with their up columns, down columns k*D..k*D+D-1) lives in
 *  `part[k]`'s bank at `part[k].address + e * stride`, so a visit's weight reads spread over
 *  `parts` banks instead of one. Same bytes in the same order a column: the readers' address
 *  rule (base + expert x stride + column x Kt tiles) is unchanged, only the base and the stride. */
typedef struct pn_tt_moe_stack {
    uint32_t bank;
    uint32_t address;
    uint16_t x, y;       /**< the bank's DRAM endpoint */
    uint32_t tile_rows;  /**< one expert's Kt */
    uint32_t tile_cols;  /**< one expert's Nt */
    uint32_t experts;
    uint32_t stride;     /**< bytes from one expert to the next (one part's share when split) */
    uint32_t format;     /**< PN_TT_MOE_FORMAT_MXFP8 for an MXFP8 stack, else 0 (the block's format) */
    uint32_t parts;      /**< 0: whole in `bank`; else the column blocks in `part[]` */
    uint32_t part_cols;  /**< columns a part: gate/up PAIRS, down columns */
    pn_tt_moe_stack_part part[PN_TT_MOE_STACK_PARTS_MAX];
} pn_tt_moe_stack;

/**
 * The B operand of a run of columns starting at `column` (a gate/up PAIR index, or a down column)
 * and how many columns from it stay in one part: the stack's own bank and `address + column x Kt
 * tiles` when whole, else the column's part. `tile` is the stack's DRAM tile bytes.
 * @return the columns left in `column`'s part from it, or UINT32_MAX for a whole stack
 */
uint32_t pn_tt_moe_stack_locate(const pn_tt_moe_stack *stack, uint32_t column, uint32_t tile,
                                uint16_t *x, uint16_t *y, uint32_t *address);

/** `PN_TT_MOE_EXPERT_BANKS`: 0 (default, one bank a layer) or 2..8 parts a layer; a value that does not
 *  divide both stacks' columns is refused at placement. */
uint32_t pn_tt_moe_expert_banks_selected(void);

/** The router weight as the card holds it: bf16 tiles of [hidden x (experts + 32)], N-major,
 *  the shared-expert gate vector at column `experts`, zero padding after it. */
typedef struct pn_tt_moe_router {
    uint32_t bank;
    uint32_t address;
    uint16_t x, y;
    uint32_t tile_rows; /**< hidden / 32 */
    uint32_t tile_cols; /**< experts / 32 + 1 */
} pn_tt_moe_router;

/** The block's geometry, fixed at arm. */
typedef struct pn_tt_moe_shape {
    uint32_t hidden_tiles; /**< n_embd / 32 */
    uint32_t experts;      /**< routed experts (256) */
    uint32_t k;            /**< experts a token uses (8) */
    uint32_t expert_tiles; /**< expert ff / 32 (16) */
    uint32_t shexp_tiles;  /**< shared-expert ff / 32 (16) */
    uint32_t stride;       /**< the expert stride every stack shares */
    uint32_t format;       /**< PN_TT_MOE_FORMAT_* (0 = BFP6) */
    uint32_t route_scale;  /**< fp32 bits of the sigmoid route scale (Inkling 8.0); 0 = softmax */
    uint32_t mx_stride;    /**< NVFP4 blocks: the MXFP8 stacks' shared stride; 0 = none (no MXFP8 rings) */
} pn_tt_moe_shape;

/**
 * Hold MoE-block weights out of the dense load (`pn_tt_device_load_artifact` skips them,
 * this module places them). Call before the load.
 */
void pn_tt_moe_defer_weights(pn_tt_device *device, bool defer);

/** Was the dense load told to leave MoE-block weights to this module? */
bool pn_tt_moe_weights_deferred(const pn_tt_device *device);

/**
 * Upload the routed-expert stack `name` of the device's artifact whole into one bank (banks
 * taken in rotation).
 * @return 0, or -1 with the reason on stderr (not a stack, DRAM full, upload failed)
 */
int pn_tt_moe_place_stack(pn_tt_device *device, const char *name, pn_tt_moe_stack *out);

/**
 * Build the router's bf16 tiles from the artifact entry `name` (fp32 or Bfp8_b tiles) plus
 * the shared-expert gate vector, and upload them. Every value must be exactly
 * bf16-representable; a value that is not is a refusal, not a rounding.
 * @param shexp_gate  `hidden_tiles * 32` floats
 * @return 0, or -1 with the reason on stderr
 */
int pn_tt_moe_place_router(pn_tt_device *device, const char *name, const float *shexp_gate,
                           pn_tt_moe_router *out);

/**
 * Upload an MXFP8 layer's two expert stacks (Inkling L20-23) from host bytes in the artifact's per-column
 * grouping (foundry convert/ft_mxfp8.h: a column of Kt tiles is Kt x 1024 B of e4m3 datums, then Kt x 32 B of
 * ue8m0 scales; an expert is its Nt columns), combined as the NVFP4 placer does: expert e's w13 at
 * `base + e * stride`, its w2 right after, stride = w13 + w2 bytes (the block's `mx_stride`). Both stacks get
 * format PN_TT_MOE_FORMAT_MXFP8. Kt must be even (each column stays 64 B aligned).
 * @return 0, or -1 (bad shape, DRAM full, upload failed)
 */
int pn_tt_moe_place_mxfp8_experts_from(pn_tt_device *device, const unsigned char *gate_up_bytes,
                                       const unsigned char *down_bytes, uint32_t experts,
                                       uint32_t gate_up_kt, uint32_t gate_up_nt, uint32_t down_kt,
                                       uint32_t down_nt, pn_tt_moe_stack *gate_up,
                                       pn_tt_moe_stack *down);

/**
 * Upload an NVFP4 model layer's two expert stacks (artifact entries `gate_up_name`, NVFP4_IN
 * MATMUL_IN, Kt x 2E per expert, and `down_name`, E x hidden) as ONE combined stack in one bank:
 * expert e's w13 tiles at `base + e * stride`, its w2 tiles right after (see the file note).
 * `gate_up` and `down` share the stride; `down->address` is `base + w13 bytes`.
 * @return 0, or -1 with the reason on stderr
 */
int pn_tt_moe_place_nvfp4_experts(pn_tt_device *device, const char *gate_up_name,
                                  const char *down_name, pn_tt_moe_stack *gate_up,
                                  pn_tt_moe_stack *down);

/** The same for an MXFP8 layer's two artifact entries (Inkling L20-23: MXFP8, MATMUL_IN, the per-column grouping
 *  pn_tt_moe_place_mxfp8_experts_from reads). @return 0, or -1 with the reason on stderr */
int pn_tt_moe_place_mxfp8_experts(pn_tt_device *device, const char *gate_up_name,
                                  const char *down_name, pn_tt_moe_stack *gate_up,
                                  pn_tt_moe_stack *down);

/** The block format of the artifact's expert entry `name`: PN_TT_MOE_FORMAT_NVFP4 or _MXFP8, or -1 (no such
 *  entry, or another format). */
int pn_tt_moe_expert_format(const pn_tt_device *device, const char *name);

/** pn_tt_moe_place_nvfp4_experts from host bytes: `experts` x (gate_up_kt x gate_up_nt) tiles and `experts` x
 *  (down_kt x down_nt) tiles of 576 B, expert-major. */
int pn_tt_moe_place_nvfp4_experts_from(pn_tt_device *device, const unsigned char *gate_up_tiles,
                                       const unsigned char *down_tiles, uint32_t experts,
                                       uint32_t gate_up_kt, uint32_t gate_up_nt, uint32_t down_kt,
                                       uint32_t down_nt, pn_tt_moe_stack *gate_up,
                                       pn_tt_moe_stack *down);

/**
 * Upload a SIGMOID router: the artifact's BF16 N-major entry `name` ([hidden x experts], no
 * shared-expert column), then its side block, fp32 bias[experts], T2[experts], T13[experts]
 * (T = 1.0 where a layer has none).
 * @return 0, or -1 with the reason on stderr
 */
int pn_tt_moe_place_router_sigmoid(pn_tt_device *device, const char *name, const float *bias,
                                   const float *t2, const float *t13, pn_tt_moe_router *out);

/** The same from host bf16 tiles (`kt` x `nt`, N-major, face-ordered). */
int pn_tt_moe_place_router_sigmoid_from(pn_tt_device *device, const uint16_t *tiles, uint32_t kt,
                                        uint32_t nt, uint32_t experts, const float *bias,
                                        const float *t2, const float *t13,
                                        pn_tt_moe_router *out);

/**
 * Boot the router residency (core `PN_TT_MOE_ROUTER_CORE`, default 87) and the expert
 * residencies (`PN_TT_MOE_CORES` of them, default 48, from `PN_TT_MOE_CORE_FIRST`, default
 * 0), and allocate the routing slot, the logits and the scale strip.
 * @return 0, or -1 with the reason on stderr (nothing left armed)
 */
int pn_tt_moe_arm(pn_tt_device *device, const pn_tt_moe_shape *shape);

/** Retire every MoE residency by asking, and free the module's host state. */
void pn_tt_moe_release(pn_tt_device *device);

/** Host wall seconds the expert stacks' fold + upload took (plan S3). */
double pn_tt_moe_fold_seconds(const pn_tt_device *device);

/** Is the block armed? */
bool pn_tt_moe_armed(const pn_tt_device *device);

/** Expert residencies the armed block holds (0 if none). */
uint32_t pn_tt_moe_member_count(const pn_tt_device *device);

/** The scale strip the router writes (k * expert_tiles + shexp_tiles bf16 tiles). */
const pn_tt_activation *pn_tt_moe_scale_strip(const pn_tt_device *device);

/**
 * Route one row: the router descriptor over `normed`, awaited. Afterwards the slot and the
 * scale strip hold this row's routing.
 * @return 0, or -1 with the reason on stderr
 */
int pn_tt_moe_route(pn_tt_device *device, const pn_tt_moe_router *router,
                    const pn_tt_activation *normed);

/**
 * ISSUE the routed gate and up projections over `normed` into tiles [0, k*expert_tiles) of
 * `gate_out` / `up_out` (rank r at tile r * expert_tiles). Not awaited: pn_tt_moe_await().
 */
int pn_tt_moe_gate_up(pn_tt_device *device, const pn_tt_moe_stack *gate,
                      const pn_tt_moe_stack *up, const pn_tt_activation *normed,
                      const pn_tt_activation *gate_out, const pn_tt_activation *up_out);

/**
 * NVFP4 block: ISSUE the routed gate/up PAIRS over `normed`: tile r * E + j of `act_out` receives
 * act_j of rank r's expert (T13 applied, softcapped SwiGLU, bf16). Not awaited.
 */
int pn_tt_moe_gate_up_act(pn_tt_device *device, const pn_tt_moe_stack *gate_up,
                          const pn_tt_activation *normed, const pn_tt_activation *act_out);

/**
 * ISSUE the routed down projection + weighted sum: `scaled` holds the rank-ordered
 * w_r * SwiGLU_r (tiles [0, k*expert_tiles)); `out` receives sum_r over hidden_tiles. Not
 * awaited: pn_tt_moe_await().
 */
int pn_tt_moe_down(pn_tt_device *device, const pn_tt_moe_stack *down,
                   const pn_tt_activation *scaled, const pn_tt_activation *out);

/**
 * BATCHED PREFILL (plan S1): route `bands` (<= FT_TT_MOE_ROWS_BANDS_MAX) tile rows of `normed`
 * (a view at the group's first band) in ROWS mode, awaited: the routing slot then holds the
 * group's LIST (union of chosen experts, ascending) and the scale buffer the group's per-row
 * scale tiles; the shared-expert scale tiles land at pass bands first_band.. .
 */
/** pn_tt_moe_place_stack / _router from the EXTRA artifact (the MTP head's MoE layer). */
int pn_tt_moe_place_extra_stack(pn_tt_device *device, const char *name, pn_tt_moe_stack *out);
int pn_tt_moe_place_extra_router(pn_tt_device *device, const char *name, const float *shexp_gate,
                                 pn_tt_moe_router *out);

int pn_tt_moe_route_rows(pn_tt_device *device, const pn_tt_moe_router *router,
                         const pn_tt_activation *normed, uint32_t bands, uint32_t first_band);

/**
 * Route verify rows 0..rows-1 of ONE band (CONCAT mode, plan S6): the slot gets each row's own
 * top-k in rank order, concatenated (n = rows * k), and the scale tiles of entry r*k + i carry
 * row r's weight in row r only, so each row's routed sum is the decode route's. The shared
 * scale tiles land at pass band 0.
 */
int pn_tt_moe_route_concat(pn_tt_device *device, const pn_tt_moe_router *router,
                           const pn_tt_activation *normed, uint32_t rows);

/**
 * ISSUE the LIST-mode gate and up projections of a routed group: every (list entry, expert
 * column) cell of the `entries` x E grid (256 for a prefill group, rows * k for a CONCAT
 * verify), entries past the list as exact zeros, over `bands` rows as one row block.
 * `gate_out` / `up_out` are at least entries*E tiles wide. Not awaited.
 */
int pn_tt_moe_gate_up_rows(pn_tt_device *device, const pn_tt_moe_stack *gate,
                           const pn_tt_moe_stack *up, const pn_tt_activation *normed,
                           uint32_t bands, uint32_t entries, const pn_tt_activation *gate_out,
                           const pn_tt_activation *up_out);

/**
 * ISSUE the LIST-mode routed down + sum: `scaled` (entries*E tiles wide, the group's scaled
 * SwiGLU outputs) K-concatenated over the `entries` list entries into `out` (a view at the
 * group's first band, n_embd/32 tiles wide). Not awaited.
 */
int pn_tt_moe_down_rows(pn_tt_device *device, const pn_tt_moe_stack *down,
                        const pn_tt_activation *scaled, uint32_t bands, uint32_t entries,
                        const pn_tt_activation *out);

/** The rows-mode scale buffer (resident_matmul_moe_protocol.h layout). */
const pn_tt_activation *pn_tt_moe_scale_buffer(const pn_tt_device *device);

/** Wait for every issued expert descriptor (and settle a bridged scale). @return 0, or -1 (the
 *  token is failed). */
int pn_tt_moe_await(pn_tt_device *device);

/**
 * THE TOKEN BRIDGE's MoE end: the residency whose completion proves the down phase just issued
 * (member 0, when the phase carries the PULL), for a consumer to wait on ON THE CARD in place of
 * pn_tt_moe_await(). NULL when it cannot prove it (no pull, nothing issued, or a diagnostic that
 * reads at the await is on: the census, the pull probe / verify / delay): await as before.
 */
const pn_tt_residency *pn_tt_moe_down_proof(const pn_tt_device *device);

/**
 * After the consumer gated on pn_tt_moe_down_proof(): `proven` (its gated descriptor completed)
 * settles the phase without a wait, as the pulled await does (every member's count covered, the
 * bridged scale settled); otherwise it awaits it (pn_tt_moe_await), so a failure surfaces.
 * @return 0, or -1 (the token is failed)
 */
int pn_tt_moe_settle_proven(pn_tt_device *device, bool proven);

/**
 * THE MoE BRIDGE, between an unawaited gate/up phase and the scale multiply (`function`,
 * `tile_count` tiles) the caller issues next: that eltwise descriptor waits on the card for
 * member 0 (whose PULL covers every member), it is deferred, and every member's next down
 * descriptor waits on the card for it. pn_tt_moe_await() after down then proves and settles
 * all of it: one host wait a visit in place of three. Same bytes at the same addresses.
 * @return 0 (gated), 1 (not bridgeable now: the phase carried no pull, the multiply splits
 *         over several members, or the eltwise residency is about to idle-retire; the caller
 *         awaits gate/up first, as without the bridge), or -1
 */
int pn_tt_moe_bridge_scale(pn_tt_device *device, uint32_t tile_count, uint32_t function);

/** Visits bridged so far, and refused (the 1 above) by reason: [0] the phase carried no pull,
 *  [1] the multiply splits over several members, [2] the eltwise residency was not ready. */
void pn_tt_moe_bridge_counts(const pn_tt_device *device, uint64_t *bridged, uint64_t refused[3]);

/**
 * Read the routing slot back (gates and diagnostics only; the forward never does).
 * @param out_index   k entries
 * @param out_weight  k entries
 */
int pn_tt_moe_read_slot(pn_tt_device *device, uint32_t *out_index, float *out_weight);

/**
 * The slot ring's source (pn_tt_slot_ring.h): the routing slot as a one-tile strip view (its row 0 is the k expert
 * indices, FT_TT_MOE_SLOT_WEIGHT0 = 8 of them at most) and the router's queue, whose completion proves the slot
 * written. -1 with no MoE block.
 */
int pn_tt_moe_slot_source(pn_tt_device *device, pn_tt_activation *out_slot, const ft_tt_queue **out_router,
                          uint32_t *out_k);

/** Read the router's fp32 logits row back (experts + 32 values; gates only). */
int pn_tt_moe_read_logits(pn_tt_device *device, float *out, uint32_t count);

/** Which MoE residency holds `core`, by name, or NULL. `except` may be NULL. */
const char *pn_tt_moe_core_holder(const pn_tt_device *device, uint32_t core,
                                  const void *except);

/** One line: routes, expert descriptors, host wall in each phase. */
void pn_tt_moe_report(const pn_tt_device *device, double tokens);

/** CENSUS: every expert member's busy words (control words 12-15) into w (how many were read), and the router's
 *  into `router` (*have_router 1 when read). */
uint32_t pn_tt_moe_busy(pn_tt_device *device, uint32_t (*w)[4], uint32_t max, uint32_t router[4], int *have_router);

#endif /* USE_TT */
#endif /* PN_TT_MOE_H */
