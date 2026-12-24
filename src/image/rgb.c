/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rgb.c
 * @brief  Packed RGB <-> planar f32 [-1, 1] (see rgb.h).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "rgb.h"

#include <math.h>

void pn_rgb_to_planar(const uint8_t *rgb, int w, int h, float *planar) {
    const size_t px = (size_t)w * (size_t)h;
    for (size_t i = 0; i < px; i++)
        for (int c = 0; c < 3; c++)
            planar[(size_t)c * px + i] = 2.0f * ((float)rgb[3 * i + (size_t)c] / 255.0f) - 1.0f;
}

void pn_rgb_from_planar(const float *planar, int w, int h, uint8_t *rgb) {
    const size_t px = (size_t)w * (size_t)h;
    for (size_t i = 0; i < px; i++) {
        for (int c = 0; c < 3; c++) {
            float v = planar[(size_t)c * px + i] / 2.0f + 0.5f;
            v = v > 0.0f ? (v < 1.0f ? v : 1.0f) : 0.0f;   /* NaN fails v > 0: 0 */
            rgb[3 * i + (size_t)c] = (uint8_t)nearbyintf(v * 255.0f);
        }
    }
}
