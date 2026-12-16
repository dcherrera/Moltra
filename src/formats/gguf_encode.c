/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   gguf_encode.c
 * @brief  fp32 -> Q8_0 / BF16 encoders for GGUF writers.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "gguf_encode.h"

#include <math.h>
#include <string.h>

#include "gguf_dequant.h"

int pn_encode_q8_0(const float *src, void *dst, size_t n) {
    if (!src || !dst || n % 32 != 0)
        return -1;
    uint8_t *out = dst;
    for (size_t b = 0; b < n / 32; b++) {
        const float *x = src + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = fabsf(x[j]);
            if (a > amax)
                amax = a;
        }
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        uint16_t d16 = pn_float_to_half(d);
        memcpy(out, &d16, sizeof(d16));
        for (int j = 0; j < 32; j++)
            out[2 + j] = (uint8_t)(int8_t)roundf(x[j] * id);
        out += PN_Q8_0_BLOCK_BYTES;
    }
    return 0;
}

uint16_t pn_float_to_bf16(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

int pn_encode_bf16(const float *src, uint16_t *dst, size_t n) {
    if (!src || !dst)
        return -1;
    for (size_t i = 0; i < n; i++)
        dst[i] = pn_float_to_bf16(src[i]);
    return 0;
}
