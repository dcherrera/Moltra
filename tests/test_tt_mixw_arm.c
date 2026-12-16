/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_tt_mixw_arm.c
 * @brief Which resident matmul program an artifact arms (`rtriad_bfp8` / `rtriad_mixw`) and the
 *        per-descriptor weight-format flag (the mixed-weight tier).
 *
 * Opens no card. A host `pn_tt_device` carries real FTTW directories (written to
 * build/test_tt_mixw_arm/ and opened by foundry's own reader) and the embedded program blob:
 *
 *   1. Mask -> program: {1088} rtriad_bfp8, {1088, 576} and {576} rtriad_mixw, any other size
 *      (or none) no resident program; PN_TT_MIXW_FORCE=1 arms rtriad_mixw on {1088} only.
 *   2. The dense mask skips SOURCE entries, MoE expert stacks and the fp32 router.
 *   3. The decision folds in the extra (MTP) artifact: a Bfp4 head on a Bfp8 trunk -> mixw.
 *      Opened after a rtriad_bfp8 decision it is refused and closed; after a mixw one, admitted.
 *   4. token_embd at Bfp4 (SOURCE layout) is refused at artifact open.
 *   5. Word 13: a Bfp8-only residency's word is untouched (byte-equal); mixw sets bit 30 for a
 *      576 B weight only; the pre-send check refuses a 576 B weight on rtriad_bfp8 and bit 30
 *      on a 1,088 B weight anywhere. The residency serves 576 B only under mixw.
 *   6. The grid stash in bytes: 1,152 Bfp8 pages hold 2,176 Bfp4 tiles.
 *   7. rtriad_mixw opens from the embedded blob (rtriad_bfp8's firmware, SyncFull recorded);
 *      from a program directory that lacks it, it is refused.
 *   8. Fusion: only a Bfp8-kind residency on the fused image (rtriad_bfp8_swiglu) serves the
 *      fused descriptors. A mixed trunk under today's default knobs decides rtriad_mixw and is
 *      not served; the pre-send check refuses word-15 SwiGLU / RESADD bits there (and on plain
 *      rtriad_bfp8) and passes them on the fused image.
 *
 * Build: `make USE_TT=1 tests/test_tt_mixw_arm` (Mac or Linux, no card). Red proof:
 * tests/run_tt_mixw_arm_red.sh.
 *
 * @status Green on the Mac (USE_TT=1); every rule seen red by tests/run_tt_mixw_arm_red.sh.
 * @issues None
 * @todo None
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef USE_TT

#include "../src/accel/tt/pn_tt_device_internal.h"
#include "../src/accel/tt/pn_tt_mixw_arm.h"
#include "tt/ft_tt_queue.h"
#include "tt/kernels/resident_matmul_resadd_protocol.h"
#include "tt/kernels/resident_matmul_swiglu_protocol.h"

#define FIXTURE_DIR "build/test_tt_mixw_arm"
#define BFP8 1088u
#define BFP4 576u
#define MAX_ENTRIES 8u

static int g_checks, g_failures;

static void check(bool ok, const char *what)
{
    g_checks++;
    if (!ok) {
        g_failures++;
        printf("FAIL %s\n", what);
    }
}

/* ================================================================
 * FTTW fixtures: a header and a directory, no payload (nothing reads one)
 * ================================================================ */

typedef struct fixture_entry {
    const char *name;
    uint32_t format;
    uint32_t layout;
    uint32_t role;
    uint32_t n_dims;
    uint64_t experts; /**< dims[2]; > 1 with an expert role is a routed-expert stack */
} fixture_entry;

static int write_fixture(const char *path, const fixture_entry *entries, uint32_t count)
{
    ft_tt_artifact_header header;
    ft_tt_artifact_entry directory[MAX_ENTRIES];
    FILE *file;
    size_t written;

    memset(&header, 0, sizeof(header));
    memset(directory, 0, sizeof(directory));
    header.magic = FT_TT_ARTIFACT_MAGIC;
    header.version = FT_TT_ARTIFACT_VERSION;
    header.tensor_count = count;
    header.directory_offset = FT_TT_ARTIFACT_HEADER_BYTES;
    header.data_offset = FT_TT_ARTIFACT_HEADER_BYTES + (uint64_t)count * FT_TT_ARTIFACT_ENTRY_BYTES;
    header.total_bytes = header.data_offset;
    for (uint32_t i = 0; i < count; i++) {
        snprintf(directory[i].name, sizeof(directory[i].name), "%s", entries[i].name);
        directory[i].format = entries[i].format;
        directory[i].layout = entries[i].layout;
        directory[i].role = entries[i].role;
        directory[i].n_dims = entries[i].n_dims;
        directory[i].tile_rows = 160u;
        directory[i].tile_cols = 32u;
        directory[i].dims[0] = 5120u;
        directory[i].dims[1] = 1024u;
        directory[i].dims[2] = entries[i].experts ? entries[i].experts : 1u;
        directory[i].dims[3] = 1u;
    }
    file = fopen(path, "wb");
    if (!file)
        return -1;
    written = fwrite(&header, FT_TT_ARTIFACT_HEADER_BYTES, 1, file);
    written += fwrite(directory, FT_TT_ARTIFACT_ENTRY_BYTES, count, file);
    fclose(file);
    return written == 1u + count ? 0 : -1;
}

#define NMAJOR FT_TT_LAYOUT_MATMUL_NMAJOR
#define SOURCE FT_TT_LAYOUT_SOURCE

/* A Bfp8 trunk with every entry kind the dense mask must skip. */
static const fixture_entry TRUNK_BFP8[] = {
    { "token_embd.weight", FT_TT_FORMAT_BFP8_B, SOURCE, FT_TT_ROLE_EMBEDDING, 2u, 0u },
    { "blk.0.attn_norm.weight", FT_TT_FORMAT_FP32, SOURCE, FT_TT_ROLE_NORM, 1u, 0u },
    { "blk.0.ffn_up.weight", FT_TT_FORMAT_BFP8_B, NMAJOR, FT_TT_ROLE_FFN_UP, 2u, 0u },
    { "blk.0.ffn_up_exps.weight", FT_TT_FORMAT_BFP6_B, NMAJOR, FT_TT_ROLE_EXPERT_UP, 3u, 8u },
    { "blk.0.ffn_gate_inp.weight", FT_TT_FORMAT_FP32, NMAJOR, FT_TT_ROLE_PROJECTION, 2u, 0u },
    { "output.weight", FT_TT_FORMAT_BFP8_B, NMAJOR, FT_TT_ROLE_LM_HEAD, 2u, 0u },
};
static const fixture_entry TRUNK_MIXED[] = {
    { "blk.0.ffn_up.weight", FT_TT_FORMAT_BFP4_B, NMAJOR, FT_TT_ROLE_FFN_UP, 2u, 0u },
    { "blk.0.ffn_down.weight", FT_TT_FORMAT_BFP8_B, NMAJOR, FT_TT_ROLE_FFN_DOWN, 2u, 0u },
    { "output.weight", FT_TT_FORMAT_BFP8_B, NMAJOR, FT_TT_ROLE_LM_HEAD, 2u, 0u },
};
/* A BF16 trunk (Inkling's dense weights): {2048}. */
static const fixture_entry TRUNK_BF16[] = {
    { "blk.0.attn_q.weight", FT_TT_FORMAT_BF16, NMAJOR, FT_TT_ROLE_PROJECTION, 2u, 0u },
    { "output.weight", FT_TT_FORMAT_BF16, NMAJOR, FT_TT_ROLE_LM_HEAD, 2u, 0u },
};
static const fixture_entry TRUNK_TOKEN_EMBD_BFP4[] = {
    { "token_embd.weight", FT_TT_FORMAT_BFP4_B, SOURCE, FT_TT_ROLE_EMBEDDING, 2u, 0u },
    { "output.weight", FT_TT_FORMAT_BFP8_B, NMAJOR, FT_TT_ROLE_LM_HEAD, 2u, 0u },
};
static const fixture_entry MTP_BFP4[] = {
    { "mtp.eh_proj_e.weight", FT_TT_FORMAT_BFP4_B, NMAJOR, FT_TT_ROLE_PROJECTION, 2u, 0u },
    { "mtp.ffn_down.weight", FT_TT_FORMAT_BFP4_B, NMAJOR, FT_TT_ROLE_FFN_DOWN, 2u, 0u },
    { "mtp.enorm.weight", FT_TT_FORMAT_FP32, SOURCE, FT_TT_ROLE_NORM, 1u, 0u },
};
static const fixture_entry MTP_BFP8[] = {
    { "mtp.eh_proj_e.weight", FT_TT_FORMAT_BFP8_B, NMAJOR, FT_TT_ROLE_PROJECTION, 2u, 0u },
    { "mtp.enorm.weight", FT_TT_FORMAT_FP32, SOURCE, FT_TT_ROLE_NORM, 1u, 0u },
};

#define COUNT(a) ((uint32_t)(sizeof(a) / sizeof((a)[0])))

static bool g_fixtures_ok;

static void write_fixtures(void)
{
    mkdir("build", 0755);
    mkdir(FIXTURE_DIR, 0755);
    mkdir(FIXTURE_DIR "/no_programs", 0755);
    g_fixtures_ok =
        write_fixture(FIXTURE_DIR "/trunk_bfp8.fttw", TRUNK_BFP8, COUNT(TRUNK_BFP8)) == 0 &&
        write_fixture(FIXTURE_DIR "/trunk_mixed.fttw", TRUNK_MIXED, COUNT(TRUNK_MIXED)) == 0 &&
        write_fixture(FIXTURE_DIR "/trunk_bf16.fttw", TRUNK_BF16, COUNT(TRUNK_BF16)) == 0 &&
        write_fixture(FIXTURE_DIR "/trunk_embd_bfp4.fttw", TRUNK_TOKEN_EMBD_BFP4,
                      COUNT(TRUNK_TOKEN_EMBD_BFP4)) == 0 &&
        write_fixture(FIXTURE_DIR "/mtp_bfp4.fttw", MTP_BFP4, COUNT(MTP_BFP4)) == 0 &&
        write_fixture(FIXTURE_DIR "/mtp_bfp8.fttw", MTP_BFP8, COUNT(MTP_BFP8)) == 0;
    check(g_fixtures_ok, "fixtures: written under " FIXTURE_DIR);
}

/** A host device holding `trunk` as its open artifact. */
static pn_tt_device *host_device(const char *trunk)
{
    pn_tt_device *device = calloc(1, sizeof(*device));

    if (!device)
        return NULL;
    device->resident_requested = true;
    device->resident_tile_bytes = BFP8;
    if (ft_tt_fttw_open(trunk, &device->artifact) != FT_TT_OK) {
        free(device);
        return NULL;
    }
    device->artifact_open = true;
    return device;
}

static void host_device_free(pn_tt_device *device)
{
    if (!device)
        return;
    if (device->artifact_open)
        ft_tt_fttw_close(&device->artifact);
    if (device->extra_open)
        ft_tt_fttw_close(&device->extra_artifact);
    ft_tt_runtime_images_release(&device->program_mixw);
    free(device);
}

/** pn_tt_device_place_artifact()'s decision, as it records it. */
static void decide(pn_tt_device *device)
{
    device->resident_program = pn_tt_mixw_choose(device, &device->artifact_tile_mask);
    device->resident_decided = true;
}

/* ================================================================
 * 1. mask -> program
 * ================================================================ */

static void test_mask_to_program(void)
{
    const uint32_t b8 = PN_TT_TILE_MASK_BFP8, b4 = PN_TT_TILE_MASK_BFP4,
                   other = PN_TT_TILE_MASK_OTHER, b16 = PN_TT_TILE_MASK_BF16;
    char described[48];

    check(pn_tt_tile_mask_bit(BFP8) == b8 && pn_tt_tile_mask_bit(BFP4) == b4 &&
              pn_tt_tile_mask_bit(832u) == other && pn_tt_tile_mask_bit(2048u) == b16,
          "mask bit: 1088 / 576 / 2048 / anything else");
    check(pn_tt_resident_program_for_mask(b16, false) == PN_TT_RESIDENT_BF16 &&
              pn_tt_resident_program_for_mask(b16, true) == PN_TT_RESIDENT_BF16,
          "program: {2048} -> rtriad_bf16 (FORCE does not touch it)");
    check(pn_tt_resident_program_for_mask(b16 | b8, false) == PN_TT_RESIDENT_NONE &&
              pn_tt_resident_program_for_mask(b16 | b4, false) == PN_TT_RESIDENT_NONE &&
              pn_tt_resident_program_for_mask(b16 | other, false) == PN_TT_RESIDENT_NONE,
          "program: 2048 with any other size -> none");
    pn_tt_tile_mask_describe(b8 | b4 | b16, described, sizeof(described));
    check(strcmp(described, "{1088, 576, 2048}") == 0, "describe: {1088, 576, 2048}");
    pn_tt_tile_mask_describe(b8 | other, described, sizeof(described));
    check(strcmp(described, "{1088, other}") == 0, "describe: {1088, other} (unchanged)");
    check(pn_tt_resident_program_for_mask(b8, false) == PN_TT_RESIDENT_BFP8,
          "program: {1088} -> rtriad_bfp8");
    check(pn_tt_resident_program_for_mask(b8 | b4, false) == PN_TT_RESIDENT_MIXW,
          "program: {1088, 576} -> rtriad_mixw");
    check(pn_tt_resident_program_for_mask(b4, false) == PN_TT_RESIDENT_MIXW,
          "program: {576} (uniform Bfp4) -> rtriad_mixw");
    check(pn_tt_resident_program_for_mask(b8 | other, false) == PN_TT_RESIDENT_NONE,
          "program: {1088, other} -> none (today's refusal)");
    check(pn_tt_resident_program_for_mask(b8 | b4 | other, false) == PN_TT_RESIDENT_NONE,
          "program: {1088, 576, other} -> none");
    check(pn_tt_resident_program_for_mask(0u, false) == PN_TT_RESIDENT_NONE,
          "program: empty mask -> none");
    check(pn_tt_resident_program_for_mask(b8, true) == PN_TT_RESIDENT_MIXW,
          "FORCE: {1088} -> rtriad_mixw");
    check(pn_tt_resident_program_for_mask(b8 | other, true) == PN_TT_RESIDENT_NONE &&
              pn_tt_resident_program_for_mask(0u, true) == PN_TT_RESIDENT_NONE,
          "FORCE: never arms a mask no program serves");
    check(strcmp(pn_tt_resident_program_kind_name(PN_TT_RESIDENT_BFP8),
                 pn_tt_resident_program_name()) == 0 &&
              strcmp(pn_tt_resident_program_kind_name(PN_TT_RESIDENT_MIXW), "rtriad_mixw") == 0 &&
              strcmp(pn_tt_resident_program_kind_name(PN_TT_RESIDENT_NONE), "none") == 0,
          "kind names: Bfp8 = this process's resident program, mixw = rtriad_mixw");
    check(strcmp(pn_tt_resident_program_kind_name(PN_TT_RESIDENT_BFP8),
                 PN_TT_RESIDENT_PROGRAM_SWIGLU) == 0,
          "default knobs: the Bfp8 kind is rtriad_bfp8_swiglu (S3a/S3b on)");
}

/* ================================================================
 * 2-4. directories, the extra artifact, token_embd
 * ================================================================ */

static void test_trunk_decisions(void)
{
    pn_tt_device *device;
    char described[48];

    device = host_device(FIXTURE_DIR "/trunk_bfp8.fttw");
    check(device != NULL, "trunk_bfp8 opens");
    if (device) {
        unsetenv(PN_TT_MIXW_FORCE_ENV);
        check(pn_tt_artifact_dense_tile_mask(device, &device->artifact) == PN_TT_TILE_MASK_BFP8,
              "dense mask: SOURCE, expert stack and fp32 router skipped -> {1088}");
        decide(device);
        check(device->resident_program == PN_TT_RESIDENT_BFP8,
              "Bfp8-only trunk -> rtriad_bfp8 (default profile path)");
        setenv(PN_TT_MIXW_FORCE_ENV, "1", 1);
        decide(device);
        check(device->resident_program == PN_TT_RESIDENT_MIXW,
              "PN_TT_MIXW_FORCE=1 on a Bfp8-only trunk -> rtriad_mixw");
        setenv(PN_TT_MIXW_FORCE_ENV, "0", 1);
        decide(device);
        check(device->resident_program == PN_TT_RESIDENT_BFP8, "PN_TT_MIXW_FORCE=0 -> rtriad_bfp8");
        unsetenv(PN_TT_MIXW_FORCE_ENV);
        host_device_free(device);
    }
    device = host_device(FIXTURE_DIR "/trunk_mixed.fttw");
    check(device != NULL, "trunk_mixed opens");
    if (device) {
        decide(device);
        pn_tt_tile_mask_describe(device->artifact_tile_mask, described, sizeof(described));
        check(device->resident_program == PN_TT_RESIDENT_MIXW &&
                  strcmp(described, "{1088, 576}") == 0,
              "mixed trunk -> rtriad_mixw, mask {1088, 576}");
        host_device_free(device);
    }
    device = host_device(FIXTURE_DIR "/trunk_bf16.fttw");
    check(device != NULL, "trunk_bf16 opens");
    if (device) {
        unsetenv(PN_TT_BF16_RESIDENT_ENV);
        decide(device);
        check(device->resident_program == PN_TT_RESIDENT_NONE &&
                  device->artifact_tile_mask == PN_TT_TILE_MASK_BF16,
              "BF16 trunk, PN_TT_BF16_RESIDENT unset -> no residency (one-shot), mask {2048}");
        setenv(PN_TT_BF16_RESIDENT_ENV, "0", 1);
        decide(device);
        check(device->resident_program == PN_TT_RESIDENT_NONE, "PN_TT_BF16_RESIDENT=0 -> no residency");
        setenv(PN_TT_BF16_RESIDENT_ENV, "1", 1);
        decide(device);
        check(device->resident_program == PN_TT_RESIDENT_BF16, "PN_TT_BF16_RESIDENT=1 -> rtriad_bf16");
        unsetenv(PN_TT_BF16_RESIDENT_ENV);
        host_device_free(device);
    }
}

static void test_extra_artifact(void)
{
    pn_tt_device *device = host_device(FIXTURE_DIR "/trunk_bfp8.fttw");

    check(device != NULL, "trunk_bfp8 opens for the MTP cases");
    if (!device)
        return;
    /* Before the decision (the Qwen load's order): admitted and folded in. */
    check(pn_tt_device_extra_open(device, FIXTURE_DIR "/mtp_bfp4.fttw") == 0 && device->extra_open,
          "Bfp4 MTP opened before the decision is admitted");
    decide(device);
    check(device->resident_program == PN_TT_RESIDENT_MIXW,
          "Bfp4 MTP on a Bfp8 trunk -> rtriad_mixw, never rtriad_bfp8");
    ft_tt_fttw_close(&device->extra_artifact);
    device->extra_open = false;

    /* After a rtriad_bfp8 decision: refused, closed. */
    decide(device);
    check(device->resident_program == PN_TT_RESIDENT_BFP8, "trunk alone -> rtriad_bfp8");
    check(pn_tt_device_extra_open(device, FIXTURE_DIR "/mtp_bfp4.fttw") == -1 &&
              !device->extra_open,
          "Bfp4 MTP opened after a rtriad_bfp8 arm is refused and closed");
    check(pn_tt_device_extra_open(device, FIXTURE_DIR "/mtp_bfp8.fttw") == 0 && device->extra_open,
          "Bfp8 MTP after a rtriad_bfp8 arm is admitted");
    ft_tt_fttw_close(&device->extra_artifact);
    device->extra_open = false;

    /* One-shot asked for: nothing resident to misread it. */
    device->resident_requested = false;
    check(pn_tt_device_extra_open(device, FIXTURE_DIR "/mtp_bfp4.fttw") == 0,
          "Bfp4 MTP under PN_TT_DISPATCH=oneshot is admitted");
    ft_tt_fttw_close(&device->extra_artifact);
    device->extra_open = false;
    device->resident_requested = true;

    /* After a rtriad_mixw decision: admitted. */
    device->resident_program = PN_TT_RESIDENT_MIXW;
    check(pn_tt_device_extra_open(device, FIXTURE_DIR "/mtp_bfp4.fttw") == 0,
          "Bfp4 MTP after a rtriad_mixw arm is admitted");
    host_device_free(device);
}

static void test_token_embd_bfp4(void)
{
    pn_tt_device *device = calloc(1, sizeof(*device));
    ft_tt_fttw artifact;

    check(device != NULL, "host device for token_embd");
    if (!device)
        return;
    /* The host device fails later in open for reasons of its own (no card scratch), so the
     * refusal is told apart by WHERE it stopped: before the extents scan. */
    check(pn_tt_device_open_artifact(device, FIXTURE_DIR "/trunk_embd_bfp4.fttw") == -1 &&
              device->max_tile_rows == 0u,
          "token_embd Bfp4 (SOURCE) refused at artifact open, before the extents scan");
    host_device_free(device);
    if (ft_tt_fttw_open(FIXTURE_DIR "/trunk_embd_bfp4.fttw", &artifact) == FT_TT_OK) {
        check(pn_tt_refuse_source_bfp4(&artifact, "artifact") == -1,
              "token_embd Bfp4 (SOURCE) is refused");
        ft_tt_fttw_close(&artifact);
    }
    if (ft_tt_fttw_open(FIXTURE_DIR "/trunk_bfp8.fttw", &artifact) == FT_TT_OK) {
        check(pn_tt_refuse_source_bfp4(&artifact, "artifact") == 0,
              "token_embd Bfp8 (SOURCE) is not refused");
        ft_tt_fttw_close(&artifact);
    }
}

/* ================================================================
 * 5-6. word 13, the pre-send check, the stash
 * ================================================================ */

static void test_flag_and_presend(void)
{
    /* A word 13 a decode descriptor carries (N-major, pipelined, row-0, A-reuse). */
    const uint32_t recorded = 1u | (1u << 8) | (1u << 10) | (1u << 18);
    uint32_t words[FT_TT_QUEUE_PARAM_WORDS];
    pn_tt_device *device = calloc(1, sizeof(*device));

    check(device != NULL, "host device for word 13");
    if (!device)
        return;
    device->resident_tile_bytes = BFP8;

    device->resident_program = PN_TT_RESIDENT_BFP8;
    memset(words, 0, sizeof(words));
    words[FT_TT_QUEUE_MATMUL_B_N_MAJOR] = recorded;
    pn_tt_mixw_apply_flag(device, BFP8, words);
    check(words[FT_TT_QUEUE_MATMUL_B_N_MAJOR] == recorded,
          "rtriad_bfp8: word 13 byte-equal to the recorded word");
    pn_tt_mixw_apply_flag(device, BFP4, words);
    check(words[FT_TT_QUEUE_MATMUL_B_N_MAJOR] == recorded,
          "rtriad_bfp8: no flag is ever set");
    check(pn_tt_mixw_check_parameters(device, BFP8, words) == FT_TT_OK,
          "rtriad_bfp8: a 1088 B weight passes the pre-send check");
    check(pn_tt_mixw_check_parameters(device, BFP4, words) != FT_TT_OK,
          "rtriad_bfp8: a 576 B weight is refused before send");
    words[FT_TT_QUEUE_MATMUL_B_N_MAJOR] |= FT_TT_QUEUE_MATMUL_FLAG_WEIGHT_BFP4;
    check(pn_tt_mixw_check_parameters(device, BFP4, words) != FT_TT_OK,
          "rtriad_bfp8: a 576 B weight is refused even with bit 30");
    check(pn_tt_mixw_check_parameters(device, BFP8, words) != FT_TT_OK,
          "rtriad_bfp8: bit 30 on a 1088 B weight is refused");
    check(pn_tt_mixw_serves_tile(device, BFP8) && !pn_tt_mixw_serves_tile(device, BFP4),
          "rtriad_bfp8 serves 1088 B only");

    device->resident_program = PN_TT_RESIDENT_MIXW;
    words[FT_TT_QUEUE_MATMUL_B_N_MAJOR] = recorded;
    pn_tt_mixw_apply_flag(device, BFP8, words);
    check(words[FT_TT_QUEUE_MATMUL_B_N_MAJOR] == recorded,
          "rtriad_mixw: a 1088 B weight's word is unchanged (bit 30 clear)");
    check(pn_tt_mixw_check_parameters(device, BFP8, words) == FT_TT_OK,
          "rtriad_mixw: a 1088 B weight passes");
    pn_tt_mixw_apply_flag(device, BFP4, words);
    check(words[FT_TT_QUEUE_MATMUL_B_N_MAJOR] == (recorded | FT_TT_QUEUE_MATMUL_FLAG_WEIGHT_BFP4),
          "rtriad_mixw: a 576 B weight sets bit 30 and nothing else");
    check(pn_tt_mixw_check_parameters(device, BFP4, words) == FT_TT_OK,
          "rtriad_mixw: a flagged 576 B weight passes");
    check(pn_tt_mixw_check_parameters(device, BFP8, words) != FT_TT_OK,
          "rtriad_mixw: bit 30 on a 1088 B weight is refused");
    words[FT_TT_QUEUE_MATMUL_B_N_MAJOR] = recorded;
    check(pn_tt_mixw_check_parameters(device, BFP4, words) != FT_TT_OK,
          "rtriad_mixw: an unflagged 576 B weight is refused");
    check(pn_tt_mixw_serves_tile(device, BFP8) && pn_tt_mixw_serves_tile(device, BFP4) &&
              !pn_tt_mixw_serves_tile(device, 832u),
          "rtriad_mixw serves 1088 B and 576 B, not 832 B");
    free(device);
}

static void test_stash_bytes(void)
{
    check(pn_tt_mixw_stash_tiles(1152u, BFP8, BFP8) == 1152u, "stash: 1,152 Bfp8 tiles unchanged");
    check(pn_tt_mixw_stash_tiles(1152u, BFP8, BFP4) == 2176u,
          "stash: 1,152 x 1,088 B holds 2,176 Bfp4 tiles (one Bfp4 ffn_down piece, 4 x 544)");
}

/* ================================================================
 * 7. the program itself
 * ================================================================ */

static void test_mixw_program(void)
{
    pn_tt_device *device = calloc(1, sizeof(*device));

    check(device != NULL, "host device for the program");
    if (!device)
        return;
    unsetenv(PN_TT_PROGRAM_DIR_ENV);
    device->group.dst_section_tiles = 8u;
    check(pn_tt_device_open_mixw_program(device) == 0 && device->have_mixw,
          "rtriad_mixw opens from the embedded blob (rtriad_bfp8 firmware, SyncFull recorded)");
    ft_tt_runtime_images_release(&device->program_mixw);
    device->have_mixw = false;

    setenv(PN_TT_PROGRAM_DIR_ENV, FIXTURE_DIR "/no_programs", 1);
    check(pn_tt_device_open_mixw_program(device) == -1 && !device->have_mixw,
          "a program root without rtriad_mixw is refused (no silent one-shot)");
    unsetenv(PN_TT_PROGRAM_DIR_ENV);
    host_device_free(device);
}

/* ================================================================
 * 8. fusion: the fused image only
 * ================================================================ */

static void test_fusion_gate(void)
{
    const uint32_t block = 0x00010008u; /* row block 1, column block 8: no fused bits */
    uint32_t words[FT_TT_QUEUE_PARAM_WORDS];
    pn_tt_device *device = host_device(FIXTURE_DIR "/trunk_mixed.fttw");

    check(device != NULL, "trunk_mixed opens for the fusion cases");
    if (!device)
        return;
    /* What pn_tt_bring_up_core() records under today's defaults. */
    check(pn_tt_fused_program_armed(), "default knobs arm the fused program");
    device->resident_image_fused = pn_tt_fused_program_armed();
    check(!pn_tt_resident_serves_fusion(device), "before the decision: no fusion");
    decide(device);
    check(device->resident_program == PN_TT_RESIDENT_MIXW && !pn_tt_resident_serves_fusion(device),
          "mixed trunk, default knobs -> rtriad_mixw, fusion NOT served");

    memset(words, 0, sizeof(words));
    words[FT_TT_QUEUE_MATMUL_COLUMN_BLOCK] = block;
    check(pn_tt_mixw_check_parameters(device, BFP8, words) == FT_TT_OK,
          "rtriad_mixw: an unfused descriptor passes");
    words[FT_TT_QUEUE_MATMUL_COLUMN_BLOCK] = block | FT_TT_MATMUL_SWIGLU_FLAG;
    check(pn_tt_mixw_check_parameters(device, BFP8, words) != FT_TT_OK,
          "rtriad_mixw: a fused SwiGLU descriptor is refused before send");
    words[FT_TT_QUEUE_MATMUL_COLUMN_BLOCK] = block | FT_TT_MATMUL_RESADD_FLAG;
    check(pn_tt_mixw_check_parameters(device, BFP8, words) != FT_TT_OK,
          "rtriad_mixw: a RESADD descriptor is refused before send");

    device->resident_program = PN_TT_RESIDENT_BFP8;
    check(pn_tt_resident_serves_fusion(device), "Bfp8 kind on the fused image serves fusion");
    words[FT_TT_QUEUE_MATMUL_COLUMN_BLOCK] = block | FT_TT_MATMUL_SWIGLU_FLAG;
    check(pn_tt_mixw_check_parameters(device, BFP8, words) == FT_TT_OK,
          "rtriad_bfp8_swiglu: a fused SwiGLU descriptor passes");
    words[FT_TT_QUEUE_MATMUL_COLUMN_BLOCK] = block | FT_TT_MATMUL_RESADD_FLAG;
    check(pn_tt_mixw_check_parameters(device, BFP8, words) == FT_TT_OK,
          "rtriad_bfp8_swiglu: a RESADD descriptor passes");

    /* Plain rtriad_bfp8 opened (PN_TT_FUSE_SWIGLU=0 at bring-up, a RESADD preference later). */
    device->resident_image_fused = false;
    check(!pn_tt_resident_serves_fusion(device), "plain rtriad_bfp8 image: fusion NOT served");
    check(pn_tt_mixw_check_parameters(device, BFP8, words) != FT_TT_OK,
          "plain rtriad_bfp8: a RESADD descriptor is refused before send");
    host_device_free(device);
}

int main(void)
{
    /* The fusion knobs at their defaults (both cache on first read). */
    unsetenv(PN_TT_FUSE_SWIGLU_ENV);
    unsetenv(PN_TT_FUSE_RESADD_ENV);
    write_fixtures();
    test_mask_to_program();
    if (g_fixtures_ok) {
        test_trunk_decisions();
        test_extra_artifact();
        test_token_embd_bfp4();
        test_fusion_gate();
    }
    test_flag_and_presend();
    test_stash_bytes();
    test_mixw_program();
    printf("%s: %d checks, %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
    return g_failures ? 1 : 0;
}

#else

int main(void)
{
    printf("SKIP test_tt_mixw_arm: build with USE_TT=1\n");
    return 0;
}

#endif /* USE_TT */
