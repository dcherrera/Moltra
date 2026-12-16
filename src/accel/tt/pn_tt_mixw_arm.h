/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_mixw_arm.h
 * @brief Which resident matmul program an artifact arms: `rtriad_bfp8` or `rtriad_mixw`, the
 *        dual-format residency that takes Bfp8_b AND Bfp4_b weights (the mixed-weight
 *        tier).
 *
 * ---------------------------------------------------------------------------
 * THE DECISION IS THE ARTIFACT'S DENSE TILE-SIZE MASK
 * ---------------------------------------------------------------------------
 * Every N-major matmul weight the dense families read (routed-expert stacks and the fp32
 * router are the MoE block's and do not count) adds its tile size to a mask:
 *
 *   {1,088}                 -> `rtriad_bfp8`, today's code path and log line, untouched
 *   {1,088, 576} or {576}   -> `rtriad_mixw`
 *   {2,048}                 -> `rtriad_bf16` (BF16 weight pages)
 *   anything else, or empty -> no resident program serves it (today's refusal)
 *
 * `rtriad_mixw` keeps cb1 at 1,088 B pages for the whole residency, so the residency's
 * `resident_tile_bytes` stays 1,088 (the CB page) and a 576 B weight is the one extra size it
 * serves. Each descriptor carries word 13 bit 30 (`FT_TT_QUEUE_MATMUL_FLAG_WEIGHT_BFP4`) from
 * its weight's tile size; `rtriad_bfp8` ignores bit 30, so the host is the guard: the
 * pre-send check (`pn_tt_mixw_check_parameters`) refuses a 576 B weight on any other
 * residency and a flag that disagrees with the weight.
 *
 * ---------------------------------------------------------------------------
 * THE MTP ARTIFACT IS PART OF THE MASK
 * ---------------------------------------------------------------------------
 * A Bfp4 MTP artifact on a Bfp8 trunk must arm `rtriad_mixw`; arming `rtriad_bfp8` would leave
 * its descriptors to be refused one by one. So the extra artifact's mask is folded in when it
 * is open at the decision (the Qwen path opens it before the trunk places for this reason).
 * One opened AFTER the decision that needs a program the residency does not run is REFUSED
 * (closed, -1): re-arming a live residency to another program mid-load is a second
 * stop+relaunch path nothing else uses, and a refused MTP head only costs drafts — verify,
 * and so every output token, does not depend on it.
 *
 * Staged copies (`pn_tt_device_stage_weight_columns`, `_stage_extra_columns`) are column
 * subsets AT THEIR SOURCE ENTRY'S FORMAT, so their tile size is already in the mask of the
 * artifact they come from. A copy repacked to another format at staging (plan 4.1) must add
 * its size here before the decision; the pre-send check refuses it if it does not.
 *
 * ---------------------------------------------------------------------------
 * FUSION IS THE FUSED BFP8 IMAGE'S ONLY
 * ---------------------------------------------------------------------------
 * The Bfp8 kind is `rtriad_bfp8`, or `rtriad_bfp8_swiglu` when the process arms the fused
 * program (S3b SwiGLU, S3a residual add: pn_tt_swiglu_fuse.h, pn_tt_resadd_fuse.h). Foundry
 * builds `rtriad_mixw` without FT_RTRIAD_SWIGLU / FT_RTRIAD_RESADD (its kernels refuse the
 * combination at compile, and the SwiGLU stage CB is mixw's Bfp4 format entry, cb 2), so a
 * mixed artifact runs gate/up/silu_mul and the residual adds UNFUSED. Every fused gate asks
 * pn_tt_resident_serves_fusion(): the fused CBs, the fused descriptor fits, the members'
 * fused replica table, and the pre-send check, which refuses word-15 fused bits on any
 * residency whose image lacks the fused code.
 *
 * `PN_TT_MIXW_FORCE=1` (dev knob, default off) arms `rtriad_mixw` on a Bfp8-only artifact:
 * the card proof (plan 3.4) compares its greedy hash and logits with `rtriad_bfp8`'s.
 *
 * @status Host-tested (tests/test_tt_mixw_arm.c). Card proof pending (plan 3.4).
 * @issues None
 * @todo   None
 */
#ifndef PN_TT_MIXW_ARM_H
#define PN_TT_MIXW_ARM_H

#ifdef USE_TT

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tt/ft_tt_fttw.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct pn_tt_device pn_tt_device;

/** Dev knob: arm `rtriad_mixw` on a Bfp8-only artifact (the plan 3.4 card proof). */
#define PN_TT_MIXW_FORCE_ENV "PN_TT_MIXW_FORCE"
/** Opt-in for `rtriad_bf16` (=1): its first descriptor does not complete on the card yet, so a {2,048} dense mask
 *  arms no residency (one-shot `matmul`) unless this is set. */
#define PN_TT_BF16_RESIDENT_ENV "PN_TT_BF16_RESIDENT"

/** Dense tile-size mask bits. */
#define PN_TT_TILE_MASK_BFP8 (1u << 0)  /**< 1,088 B, Bfp8_b */
#define PN_TT_TILE_MASK_BFP4 (1u << 1)  /**< 576 B, Bfp4_b */
#define PN_TT_TILE_MASK_OTHER (1u << 2) /**< any other size: no resident program serves it */
#define PN_TT_TILE_MASK_BF16 (1u << 3)  /**< 2,048 B, BF16 (Inkling's dense tensors, `rtriad_bf16`) */

/** A BF16 weight tile (2,048 B: 1,024 bf16 values, face-ordered). */
#define PN_TT_TILE_BYTES_BF16 2048u

/** The resident matmul program an artifact arms. */
typedef enum pn_tt_resident_program {
    PN_TT_RESIDENT_NONE = 0, /**< no resident program serves the mask */
    PN_TT_RESIDENT_BFP8,     /**< `rtriad_bfp8` */
    PN_TT_RESIDENT_MIXW,     /**< `rtriad_mixw` */
    PN_TT_RESIDENT_BF16      /**< `rtriad_bf16`: BF16 weight pages, no fused code */
} pn_tt_resident_program;

/** The mask bit of one weight tile size. */
uint32_t pn_tt_tile_mask_bit(uint32_t tile_bytes);

/** The dense matmul tile mask of one artifact directory (MoE-block entries and the device's
 *  host-held entries skipped). */
uint32_t pn_tt_artifact_dense_tile_mask(const pn_tt_device *device, const ft_tt_fttw *artifact);

/**
 * The program a mask arms.
 *
 * @param mask        PN_TT_TILE_MASK_* bits
 * @param force_mixw  `PN_TT_MIXW_FORCE=1`: a {1,088} mask arms `rtriad_mixw`
 * @return PN_TT_RESIDENT_BFP8 for {1,088}; PN_TT_RESIDENT_BF16 for {2,048}; PN_TT_RESIDENT_MIXW
 *         when 576 is present with at most 1,088; PN_TT_RESIDENT_NONE otherwise (empty mask
 *         included)
 */
pn_tt_resident_program pn_tt_resident_program_for_mask(uint32_t mask, bool force_mixw);

/**
 * The kind's program name in the blob: the Bfp8 kind is this process's PN_TT_RESIDENT_PROGRAM
 * (`rtriad_bfp8` or `rtriad_bfp8_swiglu`), mixw `rtriad_mixw`; "none" otherwise.
 */
const char *pn_tt_resident_program_kind_name(pn_tt_resident_program program);

/**
 * Does the decided residency's image carry the fused descriptors' code (S3b SwiGLU, S3a
 * residual add)? True only for a Bfp8-kind decision whose opened image is
 * `rtriad_bfp8_swiglu` (`resident_image_fused`, recorded at bring-up). False for `rtriad_mixw`,
 * for plain `rtriad_bfp8`, and before the decision.
 */
bool pn_tt_resident_serves_fusion(const pn_tt_device *device);

/** Write the mask as "{1088, 576}" into `out` (always terminated). */
void pn_tt_tile_mask_describe(uint32_t mask, char *out, size_t out_bytes);

/**
 * Refuse a SOURCE-layout Bfp4_b entry (`token_embd` is the one a map could name).
 *
 * `token_embd` is not on the card: every TT path decodes one row on the host from the mmap
 * (`pn_tiled_decode_row`), and Pantheon has no Bfp4 row type. A Bfp4 one frees no card DRAM.
 *
 * @param artifact  the directory to check
 * @param which     "artifact" or "extra artifact", for the message
 * @return 0, or -1 with the reason on stderr
 */
int pn_tt_refuse_source_bfp4(const ft_tt_fttw *artifact, const char *which);

/**
 * The program this device's residency should run: the trunk mask, the extra artifact's when it
 * is open, and `PN_TT_MIXW_FORCE`. Pure: no program is opened and nothing is printed; the
 * device decides once, before its first arm (`pn_tt_device_place_artifact`).
 *
 * @param device    the device; `artifact_open` must be true
 * @param out_mask  receives the combined mask (may be NULL)
 */
pn_tt_resident_program pn_tt_mixw_choose(const pn_tt_device *device, uint32_t *out_mask);

/**
 * The extra artifact, just opened: admit it before the decision, or after it when the decided
 * program serves its mask. Otherwise refuse — the caller closes it.
 * @return 0, or -1 with the reason on stderr
 */
int pn_tt_mixw_admit_extra(const pn_tt_device *device);

/** Does the decided residency take a weight of this tile size? */
bool pn_tt_mixw_serves_tile(const pn_tt_device *device, uint32_t tile_bytes);

/**
 * Set word 13's weight-format bit for a weight of `tile_bytes` on a `rtriad_mixw` residency;
 * leaves the word untouched on any other residency.
 */
void pn_tt_mixw_apply_flag(const pn_tt_device *device, uint32_t tile_bytes, uint32_t *parameters);

/**
 * The pre-send check, on every dense matmul descriptor of every residency: bit 30 must match
 * the weight's tile size, a 576 B weight (or bit 30) is refused on a non-mixw residency, and
 * word 15's fused bits (SwiGLU, RESADD) are refused unless pn_tt_resident_serves_fusion().
 * @return FT_TT_OK, or FT_TT_EINVAL with the reason on stderr
 */
int pn_tt_mixw_check_parameters(const pn_tt_device *device, uint32_t tile_bytes,
                                const uint32_t *parameters);

/**
 * The grid core's B stash in tiles of THIS weight: the stash CB is `stash_tiles` pages of
 * `page_bytes`, priced in bytes, so a 576 B weight fits 2,176 tiles where Bfp8 fits 1,152.
 * Equal sizes return `stash_tiles` unchanged.
 */
uint32_t pn_tt_mixw_stash_tiles(uint32_t stash_tiles, uint32_t page_bytes,
                                uint32_t weight_tile_bytes);

#ifdef __cplusplus
}
#endif

#endif /* USE_TT */

#endif /* PN_TT_MIXW_ARM_H */
