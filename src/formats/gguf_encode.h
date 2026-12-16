/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   gguf_encode.h
 * @brief  Encode fp32 values into GGUF storage types (Q8_0, BF16).
 *
 * Q8_0: blocks of 32; scale d = max|x| / 127 stored as fp16 (round to nearest even);
 * q = round-half-away(x / d) computed with the fp32 d, not the stored fp16 one; an
 * all-zero block stores d = 0 and q = 0. BF16: round to nearest even on the top 16 bits;
 * NaN stays a quiet NaN.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_GGUF_ENCODE_H
#define PN_GGUF_ENCODE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Bytes of one Q8_0 block (fp16 scale + 32 int8). */
#define PN_Q8_0_BLOCK_BYTES 34

/**
 * Encode `n` floats (a multiple of 32) as Q8_0 into `dst` (n / 32 * 34 bytes).
 *
 * @return  0, or -1 on NULL args or n not a multiple of 32
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
int pn_encode_q8_0(const float *src, void *dst, size_t n);

/**
 * Round one float to bfloat16 (nearest even; NaN -> quiet NaN with the sign kept).
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
uint16_t pn_float_to_bf16(float f);

/**
 * Encode `n` floats as BF16 into `dst` (n * 2 bytes).
 *
 * @return  0, or -1 on NULL args
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
int pn_encode_bf16(const float *src, uint16_t *dst, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* PN_GGUF_ENCODE_H */
