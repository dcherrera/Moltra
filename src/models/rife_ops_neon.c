/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_ops_neon.c
 * @brief  NEON resize and warp rows (rife_ops_neon.h): four output pixels per step, taps gathered lane by
 *         lane, the arithmetic as separate multiplies and adds in the reference's order (no FMA), the last
 *         w % 4 pixels in scalar code written as the reference writes them. Resize is separable: an input
 *         row's horizontal pass is kept and reused by the next output rows that read it.
 *
 * @status None
 * @issues None
 * @todo   None
 */

#include "rife_ops_neon.h"

#ifdef PN_RIFE_NEON

#include "rife_ops_cpu_internal.h"

#include <arm_neon.h>
#include <math.h>
#include <stddef.h>

enum { RESIZE_MAX_W = 4096 }; /* two cached rows on the stack: 32 KB; wider outputs take the reference */

static inline float32x4_t gather4(const float *s, int32x4_t at)
{
    float32x4_t v = vdupq_n_f32(s[vgetq_lane_s32(at, 0)]);
    v = vsetq_lane_f32(s[vgetq_lane_s32(at, 1)], v, 1);
    v = vsetq_lane_f32(s[vgetq_lane_s32(at, 2)], v, 2);
    return vsetq_lane_f32(s[vgetq_lane_s32(at, 3)], v, 3);
}

/* top[ox] = w0 * row[x0] + w1 * row[x1]: one input row resampled across, as the reference forms `top` / `bot` */
static void across(float *t, const float *row, int w_in, int w_out, const int *xi, const float *xl)
{
    int ox = 0;
    if (w_in == w_out) /* x0 = ox, x1 = ox + 1 (the last column clamps): contiguous loads */
        for (; ox + 4 < w_in; ox += 4) {
            float32x4x2_t wl = vld2q_f32(xl + 2 * ox);
            vst1q_f32(t + ox, vaddq_f32(vmulq_f32(wl.val[0], vld1q_f32(row + ox)),
                                        vmulq_f32(wl.val[1], vld1q_f32(row + ox + 1))));
        }
    for (; ox + 4 <= w_out; ox += 4) {
        int32x4x2_t ix = vld2q_s32(xi + 2 * ox);   /* val[0] = x0, val[1] = x1 */
        float32x4x2_t wl = vld2q_f32(xl + 2 * ox); /* val[0] = w0, val[1] = w1 */
        vst1q_f32(t + ox, vaddq_f32(vmulq_f32(wl.val[0], gather4(row, ix.val[0])),
                                    vmulq_f32(wl.val[1], gather4(row, ix.val[1]))));
    }
    for (; ox < w_out; ox++) {
        int x0 = xi[2 * ox], x1 = xi[2 * ox + 1];
        float w0 = xl[2 * ox], w1 = xl[2 * ox + 1];
        t[ox] = w0 * row[x0] + w1 * row[x1];
    }
}

/* Separable: each output row is h0 * top + h1 * bot of two resampled input rows, and neighbouring output rows
 * share those, so the last two are kept (keys ch * h_in + y) and only a missing one is resampled. The
 * expressions are the reference's, so the result is bit-exact whichever rows were cached. */
void pn_rife_neon_resize_rows(float *y, const float *x, int h_in, int w_in, int h_out, int w_out, float mul,
                              const int *xi, const float *xl, int r0, int r1)
{
    float buf[2][RESIZE_MAX_W];
    long key[2] = {-1, -1};
    if (w_out > RESIZE_MAX_W) {
        pn_rife_cpu_resize_rows(y, x, h_in, w_in, h_out, w_out, mul, xi, xl, r0, r1);
        return;
    }
    float sy = (float)h_in / (float)h_out;
    float32x4_t vmul = vdupq_n_f32(mul);
    for (int r = r0; r < r1; r++) {
        int ch = r / h_out, oy = r % h_out, y0, y1;
        float h0, h1;
        pn_rife_cpu_src_index(oy, h_in, sy, &y0, &y1, &h0, &h1);
        const float *src = x + (size_t)ch * h_in * w_in;
        long k0 = (long)ch * h_in + y0, k1 = (long)ch * h_in + y1;
        int s0 = key[0] == k0 ? 0 : (key[1] == k0 ? 1 : -1);
        if (s0 < 0) {
            s0 = key[0] == k1 ? 1 : 0; /* keep the slot that holds the other row */
            across(buf[s0], src + (size_t)y0 * w_in, w_in, w_out, xi, xl);
            key[s0] = k0;
        }
        int s1 = key[s0] == k1 ? s0 : (key[1 - s0] == k1 ? 1 - s0 : -1);
        if (s1 < 0) {
            s1 = 1 - s0;
            across(buf[s1], src + (size_t)y1 * w_in, w_in, w_out, xi, xl);
            key[s1] = k1;
        }
        const float *top = buf[s0], *bot = buf[s1];
        float *dst = y + ((size_t)ch * h_out + oy) * w_out;
        float32x4_t vh0 = vdupq_n_f32(h0), vh1 = vdupq_n_f32(h1);
        int ox = 0;
        for (; ox + 4 <= w_out; ox += 4) {
            float32x4_t v = vaddq_f32(vmulq_f32(vh0, vld1q_f32(top + ox)), vmulq_f32(vh1, vld1q_f32(bot + ox)));
            vst1q_f32(dst + ox, vmulq_f32(v, vmul));
        }
        for (; ox < w_out; ox++) {
            float v = h0 * top[ox] + h1 * bot[ox];
            dst[ox] = v * mul;
        }
    }
}

/* one pixel exactly as pn_rife_cpu_warp_rows does it */
static void warp_px(float *y, const float *x, const float *fx, const float *fy, int c, int h, int w, int i, int j)
{
    size_t at = (size_t)i * w + j;
    float sx = (float)j + fx[at], sy = (float)i + fy[at];
    sx = sx < 0.0f ? 0.0f : (sx > (float)(w - 1) ? (float)(w - 1) : sx);
    sy = sy < 0.0f ? 0.0f : (sy > (float)(h - 1) ? (float)(h - 1) : sy);
    int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
    int x1 = x0 + 1 < w ? x0 + 1 : x0, y1 = y0 + 1 < h ? y0 + 1 : y0;
    float ax = sx - (float)x0, ay = sy - (float)y0;
    float nw = (1.0f - ax) * (1.0f - ay), ne = ax * (1.0f - ay);
    float sw = (1.0f - ax) * ay, se = ax * ay;
    for (int ch = 0; ch < c; ch++) {
        const float *s = x + (size_t)ch * h * w;
        float v = nw * s[(size_t)y0 * w + x0];
        v = v + ne * s[(size_t)y0 * w + x1];
        v = v + sw * s[(size_t)y1 * w + x0];
        v = v + se * s[(size_t)y1 * w + x1];
        y[(size_t)ch * h * w + at] = v;
    }
}

/* clamp to [0, hi] with the reference's compares, so a value already inside keeps its exact bits */
static inline float32x4_t clamp0(float32x4_t v, float32x4_t hi)
{
    float32x4_t z = vdupq_n_f32(0.0f);
    float32x4_t in = vbslq_f32(vcgtq_f32(v, hi), hi, v);
    return vbslq_f32(vcltq_f32(v, z), z, in);
}

void pn_rife_neon_warp_rows(float *y, const float *x, const float *flow, int c, int h, int w, int i0, int i1)
{
    const float *fx = flow, *fy = flow + (size_t)h * w;
    int w4 = w & ~3;
    size_t plane = (size_t)h * w;
    const float32x4_t one = vdupq_n_f32(1.0f), wm1 = vdupq_n_f32((float)(w - 1)), hm1 = vdupq_n_f32((float)(h - 1));
    const int32x4_t iw1 = vdupq_n_s32(w - 1), ih1 = vdupq_n_s32(h - 1), vw = vdupq_n_s32(w), k1 = vdupq_n_s32(1);
    const int32x4_t lane = {0, 1, 2, 3};
    for (int i = i0; i < i1; i++) {
        float32x4_t fi = vdupq_n_f32((float)i);
        for (int j = 0; j < w4; j += 4) {
            size_t at = (size_t)i * w + j;
            float32x4_t sx = vaddq_f32(vcvtq_f32_s32(vaddq_s32(vdupq_n_s32(j), lane)), vld1q_f32(fx + at));
            float32x4_t sy = vaddq_f32(fi, vld1q_f32(fy + at));
            sx = clamp0(sx, wm1);
            sy = clamp0(sy, hm1);
            int32x4_t x0 = vcvtq_s32_f32(vrndmq_f32(sx)), y0 = vcvtq_s32_f32(vrndmq_f32(sy));
            int32x4_t x1 = vminq_s32(vaddq_s32(x0, k1), iw1), y1 = vminq_s32(vaddq_s32(y0, k1), ih1);
            float32x4_t ax = vsubq_f32(sx, vcvtq_f32_s32(x0)), ay = vsubq_f32(sy, vcvtq_f32_s32(y0));
            float32x4_t bx = vsubq_f32(one, ax), by = vsubq_f32(one, ay);
            float32x4_t nw = vmulq_f32(bx, by), ne = vmulq_f32(ax, by), sw = vmulq_f32(bx, ay), se = vmulq_f32(ax, ay);
            int32x4_t r0 = vmulq_s32(y0, vw), r1 = vmulq_s32(y1, vw);
            int32x4_t a00 = vaddq_s32(r0, x0), a01 = vaddq_s32(r0, x1);
            int32x4_t a10 = vaddq_s32(r1, x0), a11 = vaddq_s32(r1, x1);
            for (int ch = 0; ch < c; ch++) {
                const float *s = x + (size_t)ch * plane;
                float32x4_t v = vmulq_f32(nw, gather4(s, a00));
                v = vaddq_f32(v, vmulq_f32(ne, gather4(s, a01)));
                v = vaddq_f32(v, vmulq_f32(sw, gather4(s, a10)));
                v = vaddq_f32(v, vmulq_f32(se, gather4(s, a11)));
                vst1q_f32(y + (size_t)ch * plane + at, v);
            }
        }
        for (int j = w4; j < w; j++)
            warp_px(y, x, fx, fy, c, h, w, i, j);
    }
}

#endif /* PN_RIFE_NEON */
