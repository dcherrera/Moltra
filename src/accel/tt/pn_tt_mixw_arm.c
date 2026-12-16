/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_mixw_arm.c
 * @brief The resident matmul program decision (`rtriad_bfp8` / `rtriad_mixw`) and the
 *        per-descriptor weight-format flag. See pn_tt_mixw_arm.h.
 * @status Host-tested (tests/test_tt_mixw_arm.c). Card proof pending (plan 3.4).
 * @issues None
 * @todo   None
 */
#ifdef USE_TT

#include "pn_tt_mixw_arm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pn_tt_device_internal.h"
#include "tt/ft_tt_op_l1_layout.h"
#include "tt/ft_tt_queue.h"
#include "tt/kernels/resident_matmul_resadd_protocol.h"
#include "tt/kernels/resident_matmul_swiglu_protocol.h"

uint32_t pn_tt_tile_mask_bit(uint32_t tile_bytes)
{
    if (tile_bytes == FT_TT_OP_TILE_BYTES_BFP8_B)
        return PN_TT_TILE_MASK_BFP8;
    if (tile_bytes == FT_TT_OP_TILE_BYTES_BFP4_B)
        return PN_TT_TILE_MASK_BFP4;
    if (tile_bytes == PN_TT_TILE_BYTES_BF16)
        return PN_TT_TILE_MASK_BF16;
    return PN_TT_TILE_MASK_OTHER;
}

uint32_t pn_tt_artifact_dense_tile_mask(const pn_tt_device *device, const ft_tt_fttw *artifact)
{
    uint32_t mask = 0u;

    for (uint32_t index = 0; index < artifact->header.tensor_count; index++) {
        const ft_tt_artifact_entry *entry = &artifact->directory[index];

        /* Routed-expert stacks and the fp32 router are the MoE block's own program's
         * (`rtriad_bfp6`, its router program): their 832 B / 4,096 B tiles never reach the
         * dense residency. Same rule as pn_tt_scan_extents(). */
        if (entry->layout != FT_TT_LAYOUT_MATMUL_NMAJOR || pn_tt_entry_is_moe_block(entry) ||
            pn_tt_entry_held_on_host(device, entry))
            continue;
        mask |= pn_tt_tile_mask_bit(ft_tt_fttw_tile_bytes(entry->format));
    }
    return mask;
}

pn_tt_resident_program pn_tt_resident_program_for_mask(uint32_t mask, bool force_mixw)
{
    if (mask == PN_TT_TILE_MASK_BFP8)
        return force_mixw ? PN_TT_RESIDENT_MIXW : PN_TT_RESIDENT_BFP8;
    if (mask == PN_TT_TILE_MASK_BF16)
        return PN_TT_RESIDENT_BF16;
    if ((mask & PN_TT_TILE_MASK_BFP4) != 0u && (mask & (PN_TT_TILE_MASK_OTHER | PN_TT_TILE_MASK_BF16)) == 0u)
        return PN_TT_RESIDENT_MIXW;
    return PN_TT_RESIDENT_NONE;
}

const char *pn_tt_resident_program_kind_name(pn_tt_resident_program program)
{
    switch (program) {
    case PN_TT_RESIDENT_BFP8:
        return PN_TT_RESIDENT_PROGRAM;
    case PN_TT_RESIDENT_MIXW:
        return PN_TT_RESIDENT_MIXW_PROGRAM;
    case PN_TT_RESIDENT_BF16:
        return PN_TT_RESIDENT_BF16_PROGRAM;
    default:
        return "none";
    }
}

bool pn_tt_resident_serves_fusion(const pn_tt_device *device)
{
    return device->resident_program == PN_TT_RESIDENT_BFP8 && device->resident_image_fused;
}

void pn_tt_tile_mask_describe(uint32_t mask, char *out, size_t out_bytes)
{
    static const struct {
        uint32_t bit;
        const char *text;
    } sizes[] = {{PN_TT_TILE_MASK_BFP8, "1088"}, {PN_TT_TILE_MASK_BFP4, "576"},
                 {PN_TT_TILE_MASK_BF16, "2048"}, {PN_TT_TILE_MASK_OTHER, "other"}};
    size_t used = 0;

    used += (size_t)snprintf(out, out_bytes, "{");
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]) && used < out_bytes; i++)
        if (mask & sizes[i].bit)
            used += (size_t)snprintf(out + used, out_bytes - used, "%s%s", used > 1 ? ", " : "",
                                     sizes[i].text);
    if (used < out_bytes)
        snprintf(out + used, out_bytes - used, "}");
}

int pn_tt_refuse_source_bfp4(const ft_tt_fttw *artifact, const char *which)
{
    for (uint32_t index = 0; index < artifact->header.tensor_count; index++) {
        const ft_tt_artifact_entry *entry = &artifact->directory[index];

        if (entry->layout != FT_TT_LAYOUT_SOURCE || entry->format != FT_TT_FORMAT_BFP4_B)
            continue;
        fprintf(stderr, "pn_tt: REFUSED — %s entry %.*s is Bfp4_b in SOURCE (row) layout. "
                        "It is read on the host one row at a time (token_embd: "
                        "pn_tiled_decode_row), Pantheon has no Bfp4 row type, and a Bfp4 copy "
                        "frees no card DRAM. Convert it at Bfp8_b.\n",
                which, FT_TT_ARTIFACT_NAME_BYTES, entry->name);
        return -1;
    }
    return 0;
}

pn_tt_resident_program pn_tt_mixw_choose(const pn_tt_device *device, uint32_t *out_mask)
{
    const char *force = getenv(PN_TT_MIXW_FORCE_ENV), *bf16 = getenv(PN_TT_BF16_RESIDENT_ENV);
    uint32_t mask = pn_tt_artifact_dense_tile_mask(device, &device->artifact);
    pn_tt_resident_program program;

    if (device->extra_open)
        mask |= pn_tt_artifact_dense_tile_mask(device, &device->extra_artifact);
    if (out_mask)
        *out_mask = mask;
    program = pn_tt_resident_program_for_mask(mask, force && atoi(force) == 1);
    if (program == PN_TT_RESIDENT_BF16 && !(bf16 && atoi(bf16) == 1)) {
        fprintf(stderr, "pn_tt: BF16 dense weights: %s is opt-in (%s=1); one-shot dispatch\n",
                PN_TT_RESIDENT_BF16_PROGRAM, PN_TT_BF16_RESIDENT_ENV);
        return PN_TT_RESIDENT_NONE;
    }
    return program;
}

int pn_tt_mixw_admit_extra(const pn_tt_device *device)
{
    const uint32_t extra = pn_tt_artifact_dense_tile_mask(device, &device->extra_artifact);
    char described[48];

    /* Only a decided `rtriad_bfp8` residency is at risk: `rtriad_mixw` serves both sizes, and
     * one-shot (`PN_TT_DISPATCH=oneshot`, or no resident program) has a program per size. */
    if (!device->resident_decided || !device->resident_requested ||
        device->resident_program != PN_TT_RESIDENT_BFP8 || (extra & PN_TT_TILE_MASK_BFP4) == 0u)
        return 0;
    pn_tt_tile_mask_describe(extra, described, sizeof(described));
    fprintf(stderr, "pn_tt: REFUSED — the extra artifact's matmul tiles are %s and the "
                    "residency already runs %s, which reads every weight at 1088 B. Open it "
                    "before the trunk places (pn_tt_device_extra_open before "
                    "pn_tt_device_place_artifact) so %s is armed.\n",
            described, pn_tt_resident_program_kind_name(device->resident_program),
            PN_TT_RESIDENT_MIXW_PROGRAM);
    return -1;
}

bool pn_tt_mixw_serves_tile(const pn_tt_device *device, uint32_t tile_bytes)
{
    if (tile_bytes == device->resident_tile_bytes)
        return true;
    return device->resident_program == PN_TT_RESIDENT_MIXW &&
           tile_bytes == FT_TT_OP_TILE_BYTES_BFP4_B;
}

void pn_tt_mixw_apply_flag(const pn_tt_device *device, uint32_t tile_bytes, uint32_t *parameters)
{
    uint32_t flag = 0u;

    if (device->resident_program != PN_TT_RESIDENT_MIXW)
        return;
    /* An unknown size leaves the bit clear and the pre-send check refuses it. */
    if (ft_tt_queue_matmul_weight_flag(tile_bytes, &flag) == FT_TT_OK)
        parameters[FT_TT_QUEUE_MATMUL_B_N_MAJOR] |= flag;
}

int pn_tt_mixw_check_parameters(const pn_tt_device *device, uint32_t tile_bytes,
                                const uint32_t *parameters)
{
    const bool mixw = device->resident_program == PN_TT_RESIDENT_MIXW;
    const bool bf16 = device->resident_program == PN_TT_RESIDENT_BF16;
    const uint32_t word = parameters[FT_TT_QUEUE_MATMUL_B_N_MAJOR];
    const uint32_t fused = parameters[FT_TT_QUEUE_MATMUL_COLUMN_BLOCK] &
                           (FT_TT_MATMUL_SWIGLU_BITS | FT_TT_MATMUL_RESADD_BITS);

    /* An image without the fused code reads word 15's low 24 bits and ignores the rest, so a
     * fused descriptor there would compute gate (or the bare projection) and write it where
     * silu(gate) * up (or hidden + projection) belongs. */
    if (fused != 0u && !pn_tt_resident_serves_fusion(device)) {
        fprintf(stderr, "pn_tt: REFUSED before send — a fused descriptor (word 15 = 0x%08x) "
                        "on a %s residency, whose image has no fused SwiGLU / residual-add "
                        "code (only %s does)\n",
                parameters[FT_TT_QUEUE_MATMUL_COLUMN_BLOCK],
                pn_tt_resident_program_kind_name(device->resident_program),
                PN_TT_RESIDENT_PROGRAM_SWIGLU);
        return FT_TT_EINVAL;
    }
    /* `rtriad_bf16` reads every weight at 2,048 B and has no format bits: a weight of any other size,
     * or bit 30 / 31, is refused (the foundry check knows only the Bfp8_b / Bfp4_b sizes). */
    if (bf16) {
        if (tile_bytes == PN_TT_TILE_BYTES_BF16 && (word & 0xC0000000u) == 0u)
            return FT_TT_OK;
        fprintf(stderr, "pn_tt: REFUSED before send — a %u B weight with word 13 = 0x%08x on a %s "
                        "residency (it reads 2048 B BF16 tiles only, no format bits)\n",
                tile_bytes, word, PN_TT_RESIDENT_BF16_PROGRAM);
        return FT_TT_EINVAL;
    }
    if (tile_bytes == PN_TT_TILE_BYTES_BF16) {
        fprintf(stderr, "pn_tt: REFUSED before send — a 2048 B BF16 weight on a %s residency (only %s "
                        "reads BF16 tiles)\n",
                pn_tt_resident_program_kind_name(device->resident_program), PN_TT_RESIDENT_BF16_PROGRAM);
        return FT_TT_EINVAL;
    }
    if (ft_tt_queue_matmul_check_weight(tile_bytes, word, mixw) == FT_TT_OK)
        return FT_TT_OK;
    fprintf(stderr, "pn_tt: REFUSED before send — a %u B weight with word 13 = 0x%08x on a %s "
                    "residency (bit 30 must say Bfp4_b exactly when the weight is 576 B, and "
                    "only %s reads it)\n",
            tile_bytes, word, mixw ? PN_TT_RESIDENT_MIXW_PROGRAM : PN_TT_RESIDENT_PROGRAM,
            PN_TT_RESIDENT_MIXW_PROGRAM);
    return FT_TT_EINVAL;
}

uint32_t pn_tt_mixw_stash_tiles(uint32_t stash_tiles, uint32_t page_bytes,
                                uint32_t weight_tile_bytes)
{
    if (weight_tile_bytes == 0u || weight_tile_bytes == page_bytes)
        return stash_tiles;
    return (uint32_t)((uint64_t)stash_tiles * page_bytes / weight_tile_bytes);
}

#endif /* USE_TT */
