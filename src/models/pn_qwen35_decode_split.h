/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_qwen35_decode_split.h
 * @brief Qwen3.5/3.6 MoE decode flash attention: the default split cap and keys-per-split,
 *        and how the two env overrides resolve. Pure arithmetic, no device.
 *
 * The single decode query splits the cached context across blocks. At depth the old cap (32
 * splits of 256 keys) leaves a K80 die with few blocks; 64 splits of 128 keys is one wave
 * (13 SMX x 5 blocks) and decodes 1 slot at 32k 9.7% faster (plan 5.2). The default is now that
 * pair. The partials merge in a different order, so output is not byte-identical to the old
 * cap (seeded replies identical, KL mean 6e-6).
 *
 * The pair travels together: with the cap at 32 or less the keys-per-split default is the old
 * 256, so `QWEN35_FLASH_DECODE_SPLIT_MAX=32` restores the previous behaviour exactly. An
 * explicit `QWEN35_FLASH_DECODE_KPS` always wins.
 *
 * @status On by default (soaked ~3 h on 4 dies, 62 passes, 0 Xid).
 * @issues None
 * @todo None
 */
#ifndef PN_QWEN35_DECODE_SPLIT_H
#define PN_QWEN35_DECODE_SPLIT_H

#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PN_QWEN35_DECODE_SPLIT_MAX_DEFAULT 64
#define PN_QWEN35_DECODE_SPLIT_MAX_LEGACY 32
#define PN_QWEN35_DECODE_SPLIT_MAX_LIMIT 256
#define PN_QWEN35_DECODE_KPS_DEFAULT 128
#define PN_QWEN35_DECODE_KPS_LEGACY 256
#define PN_QWEN35_DECODE_KPS_FLOOR 16 /* FC_ATTN_TILE_KEYS: split_len is rounded to this */

/** The split cap: `max_env` (QWEN35_FLASH_DECODE_SPLIT_MAX, or NULL) via atoi, clamped to [1, limit]. */
static inline int pn_qwen35_decode_split_max(const char *max_env)
{
    int n = max_env ? atoi(max_env) : PN_QWEN35_DECODE_SPLIT_MAX_DEFAULT;
    if (n < 1)
        n = 1;
    if (n > PN_QWEN35_DECODE_SPLIT_MAX_LIMIT)
        n = PN_QWEN35_DECODE_SPLIT_MAX_LIMIT;
    return n;
}

/** Target keys per split: `kps_env` (QWEN35_FLASH_DECODE_KPS, or NULL) via atoi, else the pair's
 *  default for the resolved `split_max`; floored at the tile width. */
static inline int pn_qwen35_decode_keys_per_split(const char *kps_env, int split_max)
{
    int v;
    if (kps_env)
        v = atoi(kps_env);
    else
        v = split_max > PN_QWEN35_DECODE_SPLIT_MAX_LEGACY ? PN_QWEN35_DECODE_KPS_DEFAULT
                                                           : PN_QWEN35_DECODE_KPS_LEGACY;
    return v < PN_QWEN35_DECODE_KPS_FLOOR ? PN_QWEN35_DECODE_KPS_FLOOR : v;
}

#ifdef __cplusplus
}
#endif

#endif /* PN_QWEN35_DECODE_SPLIT_H */
