/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rgb.h
 * @brief  Pixel conversions between packed 8-bit RGB and the planar f32 [-1, 1] images a VAE takes and
 *         gives, with the reference pipeline's formulas (diffusers VaeImageProcessor), and the 8-bit
 *         luma and Lanczos resize it applies to init images and masks (Pillow's integer arithmetic).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_IMAGE_RGB_H
#define PN_IMAGE_RGB_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Packed RGB (h x w x 3) -> planar f32 (3 x h x w): v = 2 * (u / 255) - 1. */
void pn_rgb_to_planar(const uint8_t *rgb, int w, int h, float *planar);

/** Planar f32 (3 x h x w) -> packed RGB: u = round_half_even(clamp(v / 2 + 0.5, 0, 1) * 255); NaN -> 0. */
void pn_rgb_from_planar(const float *planar, int w, int h, uint8_t *rgb);

/** Packed RGB -> 8-bit luma as Pillow's convert("L"): (19595 R + 38470 G + 7471 B + 0x8000) >> 16. */
void pn_rgb_to_luma(const uint8_t *rgb, int w, int h, uint8_t *luma);

/**
 * Resize packed 8-bit pixels with `ch` interleaved channels (1..4) from sw x sh to dw x dh as Pillow's
 * resize(LANCZOS): a = 3 window widened by the scale on a downscale, taps normalised then rounded to
 * 22-bit fixed point, each pass rounded and clamped to u8, the horizontal pass first unless the height
 * shrinks by more than twice what the width does. The same size copies. Returns 0, or -1 on bad
 * arguments or allocation failure.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
int pn_u8_resize_lanczos(const uint8_t *src, int sw, int sh, int ch, uint8_t *dst, int dw, int dh);

#ifdef __cplusplus
}
#endif

#endif /* PN_IMAGE_RGB_H */
