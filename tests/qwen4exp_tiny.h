/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_tiny.h
 * @brief  Tiny synthetic `qwen4exp` GGUF writer (fixed seed) for the Qwen4 port's tests.
 *
 * Shape: hidden 64, 8 layers (GDN, GDN, GDN, QSA) x 2, 4 hyper-connection
 * streams of rank 8, 8 experts top-2 of ff 32, indexer 2 heads x 32 with a budget of
 * 8 tokens (2 blocks of 4), PLE at layer 1 (n-gram 3, one head per order, rows 4096),
 * vocab 512 (256 bytes, 244 BPE merges, 12 specials), one MTP block.
 *
 * Logical values are keyed by the split tensor names, so the two layouts hold the same
 * numbers: a merged tensor's rows are its halves' rows, byte for byte.
 */
#ifndef PN_TEST_QWEN4EXP_TINY_H
#define PN_TEST_QWEN4EXP_TINY_H

#include <stddef.h>
#include <stdint.h>

#define TINY_N_EMBD        64
#define TINY_N_LAYER       8
#define TINY_N_VOCAB       512
#define TINY_N_HEAD        4
#define TINY_N_HEAD_KV     2
#define TINY_HEAD_DIM      32
#define TINY_ROPE_DIM      8
#define TINY_N_EXPERT      8
#define TINY_N_EXPERT_USED 2
#define TINY_EXPERT_FF     32
#define TINY_SHARED_FF     32
#define TINY_SSM_CONV      4
#define TINY_SSM_STATE     16
#ifdef QWEN4EXP_TINY_WIDE   /* six GDN k-heads: tensor-parallel layouts over up to six ranks */
#define TINY_SSM_GROUP     6
#define TINY_SSM_DT_RANK   12
#define TINY_SSM_INNER     192
#else
#define TINY_SSM_GROUP     2
#define TINY_SSM_DT_RANK   4
#define TINY_SSM_INNER     64
#endif
#define TINY_HC            4
#define TINY_HC_LR         8
#define TINY_IDX_HEADS     2
#define TINY_IDX_DIM       32
#define TINY_IDX_TOP_K     8
#define TINY_COMPRESS      4
#define TINY_PLE_LAYER     1
#define TINY_PLE_NGRAM     3
#define TINY_PLE_HPN       1
#define TINY_PLE_HEADS     2
#define TINY_PLE_DIM       32
#define TINY_PLE_CONV      4
#define TINY_PLE_ROWS      4096
#define TINY_PLE_EOS       500
#define TINY_IMAGE_TOKEN   509
#define TINY_EOS           502
#define TINY_SEED          20261203u

/** Which files and layout to write. */
typedef struct {
    int flip_pairs;     /* 0: the ggml-org layout; 1: every merged/split pair the other way */
    int engram_shard;   /* 1: trunk -00001-of-00002.gguf + engram -00002-of-00002.gguf */
    int mtp_file;       /* 1: also write <base>-mtp.gguf (the MTP block, ggml-org style) */
    const char *omit;   /* a tensor name to leave out, or NULL */
} tiny_opts;

/** Paths written by qwen4exp_tiny_write. */
typedef struct {
    char trunk[512];
    char engram[512];   /* empty unless engram_shard */
    char mtp[512];      /* empty unless mtp_file */
} tiny_paths;

/** Write the tiny model under dir (created) with file stem base. 0 or -1. */
int qwen4exp_tiny_write(const char *dir, const char *base, const tiny_opts *opts,
                        tiny_paths *out);

/** The PLE hash constants the tiny model stores (multipliers, offsets, vocab sizes). */
void qwen4exp_tiny_ple_consts(uint64_t mult[TINY_PLE_NGRAM], uint64_t off[TINY_PLE_HEADS],
                              uint64_t vocab[TINY_PLE_HEADS]);

#endif /* PN_TEST_QWEN4EXP_TINY_H */
