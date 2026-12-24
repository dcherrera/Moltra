/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rgb.h
 * @brief  Pixel conversions between packed 8-bit RGB and the planar f32 [-1, 1] images a VAE takes and
 *         gives, with the reference pipeline's formulas (diffusers VaeImageProcessor).
 *
 * @status None
 * @issues None
 * @todo   Resize of the init image and mask downsample (the reference's filters, image-to-image phase).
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

#ifdef __cplusplus
}
#endif

#endif /* PN_IMAGE_RGB_H */
