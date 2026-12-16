/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_tiny.h
 * @brief  Tiny synthetic `inkling2_loop` GGUF writer (fixed seed) for the Inkling 2 Mini CPU
 *         reference and the llama.cpp oracle.
 * Shape: hidden 64, 8 layers in attention-residual blocks of 2 (boundaries 0, 2, 4, 6), loop core
 * [2, 6) run 3 times (16 cache slots, 16 visits; two boundaries inside the core, so the message
 * bank is non-empty as in the real model), global attention on layers 3 (in the core) and 7,
 * sliding window 8, 4 query heads / 2 KV heads of 16, relative state 4 with a global extent of
 * 6, 4 experts top-2 of ff 32, gate rank 4, conv kernel 4, vocab 512 padded to 544. Clip, softcap
 * and log-scale values are small so every one of them acts on short prompts. Matmuls Q8_0;
 * router, loop controllers, convs, clips, queries and norms F32 (the published Q8_0's split).
 * The values are the same in both variants (seeded by name); the Q8_0 one rounds them.
 */
#ifndef PN_TEST_INKLING2_TINY_H
#define PN_TEST_INKLING2_TINY_H

#define IK_N_EMBD        64
#define IK_N_LAYER       8
#define IK_BLOCK         2
#define IK_CORE_START    2
#define IK_CORE_END      6
#define IK_PASSES        3
#define IK_N_HEAD        4
#define IK_N_HEAD_KV     2
#define IK_HEAD_DIM      16
#define IK_N_REL         4
#define IK_REL_EXTENT    6
#define IK_SWA           8
#define IK_N_EXPERT      4
#define IK_N_EXPERT_USED 2
#define IK_EXPERT_FF     32
#define IK_GATE_RANK     4
#define IK_CONV          4
#define IK_VOCAB         512
#define IK_VOCAB_PADDED  544
#define IK_QK_CLIP       3.0f
#define IK_REL_CLIP      1.5f
#define IK_LOG_FLOOR     4
#define IK_LOG_ALPHA     0.1f
#define IK_SITU_BETA     0.5f
#define IK_SITU_LINEAR   1.0f
#define IK_ROUTE_SCALE   2.0f
#define IK_SOFTCAP       5.0f
#define IK_SEED          20261215u

/** 1 when layer il (physical) is a global-attention layer. */
#define IK_IS_GLOBAL(il) ((il) == 3 || (il) == 7)

/** Write the tiny model to `path`; all_f32 = 1 stores every matmul F32 too (the exact-oracle
 *  variant: llama.cpp's CPU matmuls then run in fp32 with no activation quantization). 0 or -1. */
int inkling2_tiny_write(const char *path, int all_f32);

#include <stdint.h>

/** Shape overrides: expert ff and gate rank (the release variant needs whole tiles and NVFP4's
 *  64-value blocks), and bf16-exact values (so a BF16 release holds the same values). */
typedef struct {
    int expert_ff, gate_rank, bf16_values;
} inkling2_tiny_shape;

/** The release variant: expert ff 64, gate rank 32, bf16-exact values. */
#define INKLING2_TINY_RELEASE_SHAPE {64, 32, 1}

/** Called for every tensor written: name, GGML dims (fastest first), the values before Q8_0. */
typedef void (*inkling2_tiny_tensor_fn)(const char *name, uint32_t n_dims, const uint64_t ne[3], const float *values,
                                        void *user);

/** inkling2_tiny_write with a shape (NULL = the default one) and a per-tensor callback (may be NULL). */
int inkling2_tiny_write_shape(const char *path, int all_f32, const inkling2_tiny_shape *shape,
                              inkling2_tiny_tensor_fn fn, void *user);

#endif /* PN_TEST_INKLING2_TINY_H */
