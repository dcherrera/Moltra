/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rgb.c
 * @brief  Packed RGB <-> planar f32 [-1, 1], luma, Lanczos resize (see rgb.h).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "rgb.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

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

void pn_rgb_to_luma(const uint8_t *rgb, int w, int h, uint8_t *luma) {
    const size_t px = (size_t)w * (size_t)h;
    for (size_t i = 0; i < px; i++) {
        const uint32_t l = rgb[3 * i] * 19595u + rgb[3 * i + 1] * 38470u + rgb[3 * i + 2] * 7471u + 0x8000u;
        luma[i] = (uint8_t)(l >> 16);
    }
}

/* ---- Lanczos resize (Pillow libImaging/Resample.c, 8 bits per channel) ---- */

#define RS_BITS 22   /* Pillow PRECISION_BITS = 32 - 8 - 2 */
#define RS_PI 3.14159265358979323846   /* M_PI, which -std=c11 hides on glibc */

static double rs_sinc(double x) {
    if (x == 0.0)
        return 1.0;
    x *= RS_PI;
    return sin(x) / x;
}

static double rs_lanczos3(double x) {
    return -3.0 <= x && x < 3.0 ? rs_sinc(x) * rs_sinc(x / 3.0) : 0.0;
}

typedef struct {
    int ksize;
    int *lo, *n;   /* first source index and tap count per output index */
    int32_t *k;    /* out * ksize fixed-point taps */
} rs_taps;

static void rs_taps_free(rs_taps *t) {
    free(t->lo), free(t->n), free(t->k);
}

static int rs_taps_make(int in, int out, rs_taps *t) {
    const double scale = (double)(float)in / out;
    const double fs = scale < 1.0 ? 1.0 : scale, support = 3.0 * fs, inv = 1.0 / fs;
    t->ksize = (int)ceil(support) * 2 + 1;
    t->lo = malloc((size_t)out * sizeof(int));
    t->n = malloc((size_t)out * sizeof(int));
    t->k = calloc((size_t)out * (size_t)t->ksize, sizeof(int32_t));
    double *w = malloc((size_t)t->ksize * sizeof(double));
    if (!t->lo || !t->n || !t->k || !w) {
        free(w);
        rs_taps_free(t);
        memset(t, 0, sizeof(*t));
        return -1;
    }
    for (int o = 0; o < out; o++) {
        const double center = (o + 0.5) * scale;
        int lo = (int)(center - support + 0.5), hi = (int)(center + support + 0.5);
        lo = lo < 0 ? 0 : lo;
        hi = hi > in ? in : hi;
        double sum = 0.0;
        for (int i = 0; i < hi - lo; i++)
            sum += w[i] = rs_lanczos3((i + lo - center + 0.5) * inv);
        for (int i = 0; i < hi - lo; i++) {
            const double v = (sum != 0.0 ? w[i] / sum : w[i]) * (1 << RS_BITS);
            t->k[(size_t)o * t->ksize + i] = (int32_t)(v < 0 ? v - 0.5 : v + 0.5);
        }
        t->lo[o] = lo, t->n[o] = hi - lo;
    }
    free(w);
    return 0;
}

/* One pass along an axis: `lines` independent lines, element (line, i, c) at line*ls + i*is + c. */
static void rs_pass(const uint8_t *src, size_t s_ls, size_t s_is, uint8_t *dst, size_t d_ls, size_t d_is,
                    int lines, int out, int ch, const rs_taps *t) {
    for (int l = 0; l < lines; l++) {
        for (int o = 0; o < out; o++) {
            const int32_t *k = t->k + (size_t)o * t->ksize;
            const uint8_t *p = src + (size_t)l * s_ls + (size_t)t->lo[o] * s_is;
            for (int c = 0; c < ch; c++) {
                int64_t ss = 1 << (RS_BITS - 1);
                for (int i = 0; i < t->n[o]; i++)
                    ss += (int64_t)p[(size_t)i * s_is + (size_t)c] * k[i];
                const int64_t v = ss < 0 ? 0 : ss >> RS_BITS;
                dst[(size_t)l * d_ls + (size_t)o * d_is + (size_t)c] = (uint8_t)(v > 255 ? 255 : v);
            }
        }
    }
}

int pn_u8_resize_lanczos(const uint8_t *src, int sw, int sh, int ch, uint8_t *dst, int dw, int dh) {
    if (!src || !dst || sw < 1 || sh < 1 || dw < 1 || dh < 1 || ch < 1 || ch > 4)
        return -1;
    const int need_h = dw != sw, need_v = dh != sh;
    const int h_first = !((sh - dh) > 0 && (sh - dh) > (sw - dw) * 2);
    const size_t c = (size_t)ch;
    if (!need_h && !need_v) {
        memcpy(dst, src, (size_t)sw * (size_t)sh * c);
        return 0;
    }
    rs_taps th = { 0 }, tv = { 0 };
    if ((need_h && rs_taps_make(sw, dw, &th) != 0) || (need_v && rs_taps_make(sh, dh, &tv) != 0)) {
        rs_taps_free(&th);
        return -1;
    }
    int rc = 0;
    if (!need_v) {
        rs_pass(src, (size_t)sw * c, c, dst, (size_t)dw * c, c, sh, dw, ch, &th);
    } else if (!need_h) {
        rs_pass(src, c, (size_t)sw * c, dst, c, (size_t)dw * c, sw, dh, ch, &tv);
    } else if (h_first) {
        uint8_t *tmp = malloc((size_t)dw * (size_t)sh * c);
        if ((rc = tmp ? 0 : -1) == 0) {
            rs_pass(src, (size_t)sw * c, c, tmp, (size_t)dw * c, c, sh, dw, ch, &th);
            rs_pass(tmp, c, (size_t)dw * c, dst, c, (size_t)dw * c, dw, dh, ch, &tv);
        }
        free(tmp);
    } else {
        uint8_t *tmp = malloc((size_t)sw * (size_t)dh * c);
        if ((rc = tmp ? 0 : -1) == 0) {
            rs_pass(src, c, (size_t)sw * c, tmp, c, (size_t)sw * c, sw, dh, ch, &tv);
            rs_pass(tmp, (size_t)sw * c, c, dst, (size_t)dw * c, c, dh, dw, ch, &th);
        }
        free(tmp);
    }
    rs_taps_free(&th), rs_taps_free(&tv);
    return rc;
}
