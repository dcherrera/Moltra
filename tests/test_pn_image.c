/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_pn_image.c
 * @brief  PNG and pixel conversions: encode -> decode round trip; files from another encoder (a
 *         compressed fixture; every row filter incl. Paeth ties; gray, gray+alpha, RGBA with alpha out);
 *         refusals (bad CRC, truncation, oversize, 16-bit) and 4000 byte flips without a crash; and the
 *         u8 <-> f32 [-1, 1] formulas incl. round-half-even and NaN; luma; Lanczos resize against
 *         Pillow's own expected bytes and an independent implementation (both pass orders).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lib/test.h"

#include "../src/image/png.h"
#include "../src/image/rgb.h"

#define PW 37
#define PH 23

static void pattern(uint8_t *rgb, int w, int h) {
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            const uint32_t hsh = (uint32_t)(x * 73856093u) ^ (uint32_t)(y * 19349663u);
            uint8_t *p = rgb + 3 * ((size_t)y * (size_t)w + (size_t)x);
            p[0] = (uint8_t)(x * 255 / w);
            p[1] = (uint8_t)(y * 255 / h);
            p[2] = (uint8_t)((hsh >> 7) & 0xff);
        }
    }
}

/* ---- an independent PNG writer: `ch` channels, row y uses filter y % 5, stored deflate ---- */

static uint32_t t_crc(const unsigned char *p, size_t n) {
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < n; i++) {
        c ^= p[i];
        for (int k = 0; k < 8; k++)
            c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1u)));
    }
    return ~c;
}

static unsigned char *t_be32(unsigned char *p, uint32_t v) {
    for (int i = 0; i < 4; i++)
        p[i] = (unsigned char)(v >> (24 - 8 * i));
    return p + 4;
}

static unsigned char *t_chunk(unsigned char *p, const char *type, const unsigned char *d, uint32_t n) {
    p = t_be32(p, n);
    memcpy(p, type, 4);
    memcpy(p + 4, d, n);
    return t_be32(p + 4 + n, t_crc(p, n + 4));
}

static int t_paeth(int a, int b, int c) {
    int p = a + b - c, pa = abs(p - a), pb = abs(p - b), pc = abs(p - c);
    if (pa <= pb && pa <= pc)
        return a;
    return pb <= pc ? b : c;
}

static size_t t_png(const uint8_t *img, int w, int h, int ch, int ctype, int depth, unsigned char *out) {
    const int stride = w * ch;
    static unsigned char raw[64 * (64 * 4 + 1)], z[64 * (64 * 4 + 1) + 64];
    size_t k = 0;
    for (int y = 0; y < h; y++) {
        const int f = y % 5;
        raw[k++] = (unsigned char)f;
        for (int x = 0; x < stride; x++) {
            const int cur = img[y * stride + x], a = x >= ch ? img[y * stride + x - ch] : 0;
            const int b = y ? img[(y - 1) * stride + x] : 0, c = y && x >= ch ? img[(y - 1) * stride + x - ch] : 0;
            const int pred = f == 0 ? 0 : f == 1 ? a : f == 2 ? b : f == 3 ? (a + b) / 2 : t_paeth(a, b, c);
            raw[k++] = (unsigned char)(cur - pred);
        }
    }
    uint32_t s1 = 1, s2 = 0;
    for (size_t i = 0; i < k; i++) {
        s1 = (s1 + raw[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    unsigned char *q = z;
    *q++ = 0x78, *q++ = 0x01, *q++ = 1;
    *q++ = (unsigned char)k, *q++ = (unsigned char)(k >> 8), *q++ = (unsigned char)~k, *q++ = (unsigned char)(~k >> 8);
    memcpy(q, raw, k);
    q = t_be32(q + k, s2 << 16 | s1);
    unsigned char ihdr[13] = { 0, 0, 0, 0, 0, 0, 0, 0, (unsigned char)depth, (unsigned char)ctype, 0, 0, 0 }, *p = out;
    t_be32(ihdr, (uint32_t)w);
    t_be32(ihdr + 4, (uint32_t)h);
    memcpy(p, "\x89PNG\r\n\x1a\n", 8);
    p = t_chunk(p + 8, "IHDR", ihdr, 13);
    p = t_chunk(p, "IDAT", z, (uint32_t)(q - z));
    p = t_chunk(p, "IEND", ihdr, 0);
    return (size_t)(p - out);
}

/* A valid all-black w x h gray PNG in stored deflate blocks (heap, caller frees). */
static unsigned char *t_png_gray_big(int w, int h, size_t *n_out) {
    const size_t raw = (size_t)(w + 1) * (size_t)h, blocks = raw / 65535 + 1;
    unsigned char *z = calloc(raw + 5 * blocks + 6, 1), *out = malloc(raw + 5 * blocks + 64);
    unsigned char *q = z, ihdr[13] = { 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0 };
    if (!z || !out)
        return NULL;
    *q++ = 0x78, *q++ = 0x01;
    for (size_t left = raw; left;) {
        const size_t k = left < 65535 ? left : 65535;
        *q++ = (unsigned char)(k == left);
        *q++ = (unsigned char)k, *q++ = (unsigned char)(k >> 8), *q++ = (unsigned char)~k, *q++ = (unsigned char)(~k >> 8);
        q += k;   /* zeros: filter 0 and black pixels */
        left -= k;
    }
    uint32_t s2 = 0;
    for (size_t i = 0; i < raw; i++)
        s2 = (s2 + 1) % 65521u;   /* s1 stays 1 over zero bytes */
    q = t_be32(q, s2 << 16 | 1u);
    t_be32(ihdr, (uint32_t)w);
    t_be32(ihdr + 4, (uint32_t)h);
    unsigned char *p = out;
    memcpy(p, "\x89PNG\r\n\x1a\n", 8);
    p = t_chunk(p + 8, "IHDR", ihdr, 13);
    p = t_chunk(p, "IDAT", z, (uint32_t)(q - z));
    p = t_chunk(p, "IEND", ihdr, 0);
    free(z);
    *n_out = (size_t)(p - out);
    return out;
}

static void test_too_large(void) {
    size_t n = 0;
    uint8_t *rgb = NULL;
    int w, h;
    unsigned char *ok = t_png_gray_big(300, 200, &n);
    ASSERT_NOT_NULL(ok);
    ASSERT_INT_EQ(0, pn_png_decode(ok, n, &rgb, &w, &h, NULL));   /* the writer is valid */
    ASSERT_TRUE(w == 300 && h == 200 && rgb[3 * 299] == 0);
    free(rgb), free(ok);
    unsigned char *big = t_png_gray_big(4097, 4096, &n);
    ASSERT_NOT_NULL(big);
    ASSERT_INT_EQ(-1, pn_png_decode(big, n, &rgb, &w, &h, NULL));
    free(big);
}

static void test_round_trip(void) {
    static uint8_t img[PW * PH * 3];
    pattern(img, PW, PH);
    unsigned char *png = NULL;
    size_t n = 0;
    uint8_t *back = NULL, *alpha = (uint8_t *)1;
    int w = 0, h = 0;
    ASSERT_INT_EQ(0, pn_png_encode(img, PW, PH, &png, &n));
    ASSERT_INT_EQ(0, pn_png_decode(png, n, &back, &w, &h, &alpha));
    ASSERT_TRUE(w == PW && h == PH && back && !memcmp(back, img, sizeof(img)) && alpha == NULL);
    free(back);
    png[40] ^= 1;
    ASSERT_INT_EQ(-1, pn_png_decode(png, n, &back, &w, &h, NULL));
    png[40] ^= 1;
    ASSERT_INT_EQ(-1, pn_png_decode(png, n / 2, &back, &w, &h, NULL));
    ASSERT_TRUE(back == NULL);
    free(png);
    ASSERT_INT_EQ(-1, pn_png_encode(img, 0, PH, &png, &n));
    ASSERT_INT_EQ(-1, pn_png_encode(img, 4097, 4097, &png, &n));
}

static void test_fixture_and_fuzz(void) {
    static uint8_t img[PW * PH * 3];
    pattern(img, PW, PH);
    FILE *f = fopen("tests/fixtures/image/pattern_37x23_deflate.png", "rb");
    unsigned char buf[16384];
    size_t n = f ? fread(buf, 1, sizeof(buf), f) : 0;
    if (f)
        fclose(f);
    uint8_t *rgb = NULL;
    int w = 0, h = 0;
    ASSERT_TRUE(n > 0 && n < (size_t)PW * PH * 3);
    ASSERT_INT_EQ(0, pn_png_decode(buf, n, &rgb, &w, &h, NULL));
    ASSERT_TRUE(w == PW && h == PH && !memcmp(rgb, img, sizeof(img)));
    free(rgb);
    uint32_t seed = 99;
    for (int t = 0; t < 4000; t++) {
        unsigned char m[16384];
        memcpy(m, buf, n);
        seed = seed * 1103515245u + 12345u;
        m[(seed >> 8) % n] ^= (unsigned char)(1u << ((seed >> 4) & 7));
        if (pn_png_decode(m, n, &rgb, &w, &h, NULL) == 0)
            free(rgb);
    }
}

static void test_filters_and_channels(void) {
    enum { W = 20, H = 15 };
    static uint8_t rgba[W * H * 4], gray[W * H * 2], rgb3[W * H * 3];
    static unsigned char png[W * H * 4 * 2 + 256];
    pattern(rgb3, W, H);
    rgb3[(3 * W + 0) * 3] = 100, rgb3[(3 * W + 1) * 3] = 110, rgb3[(4 * W + 0) * 3] = 80;   /* Paeth tie */
    for (int i = 0; i < W * H; i++) {
        memcpy(rgba + 4 * i, rgb3 + 3 * i, 3);
        rgba[4 * i + 3] = (uint8_t)(i * 7);
        gray[2 * i] = rgb3[3 * i + 2];
        gray[2 * i + 1] = (uint8_t)(255 - i);
    }
    uint8_t *rgb = NULL, *alpha = NULL;
    int w, h;
    size_t n = t_png(rgb3, W, H, 3, 2, 8, png);
    ASSERT_INT_EQ(0, pn_png_decode(png, n, &rgb, &w, &h, &alpha));
    ASSERT_TRUE(!memcmp(rgb, rgb3, sizeof(rgb3)) && alpha == NULL);
    free(rgb);
    n = t_png(rgba, W, H, 4, 6, 8, png);
    ASSERT_INT_EQ(0, pn_png_decode(png, n, &rgb, &w, &h, &alpha));
    ASSERT_TRUE(!memcmp(rgb, rgb3, sizeof(rgb3)) && alpha && alpha[11] == 77 && alpha[W * H - 1] == (uint8_t)((W * H - 1) * 7));
    free(rgb), free(alpha);
    n = t_png(gray, W, H, 2, 4, 8, png);
    ASSERT_INT_EQ(0, pn_png_decode(png, n, &rgb, &w, &h, &alpha));
    ASSERT_TRUE(rgb[3 * 9] == gray[18] && rgb[3 * 9 + 2] == gray[18] && alpha[9] == 255 - 9);
    free(rgb), free(alpha);
    n = t_png(rgb3, W, H, 3, 2, 16, png);   /* says 16-bit: refused */
    ASSERT_INT_EQ(-1, pn_png_decode(png, n, &rgb, &w, &h, NULL));
}

static void test_rgb_conversions(void) {
    const uint8_t px[6] = { 0, 255, 128, 1, 254, 127 };
    float pl[6];
    uint8_t back[6];
    pn_rgb_to_planar(px, 2, 1, pl);   /* planar: R0 R1 G0 G1 B0 B1 */
    ASSERT_TRUE(pl[0] == -1.0f && pl[1] == 2.0f * (1.0f / 255.0f) - 1.0f && pl[2] == 1.0f);
    ASSERT_TRUE(pl[4] == 2.0f * (128.0f / 255.0f) - 1.0f);
    pn_rgb_from_planar(pl, 2, 1, back);
    ASSERT_TRUE(!memcmp(back, px, 6));
    const float edge[3] = { 0.0f, NAN, 3.0f };   /* 0 -> 127.5 -> 128 (half to even), NaN -> 0, clamp */
    uint8_t e[3];
    pn_rgb_from_planar(edge, 1, 1, e);
    ASSERT_TRUE(e[0] == 128 && e[1] == 0 && e[2] == 255);
    const float half_down[3] = { 2.0f * (126.5f / 255.0f) - 1.0f, -1.0f, -1.0f };
    pn_rgb_from_planar(half_down, 1, 1, e);
    ASSERT_TRUE(e[0] == 126 || e[0] == 127);
}

/* ---- Lanczos resize: Pillow's own expected values (Tests/test_image_resample.py) ---- */

/* Pillow make_case: two `color` squares (top-left, bottom-right) on 255 - color, `ch` equal channels. */
static void pil_case(uint8_t *img, int n, int ch, int color) {
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++)
            for (int c = 0; c < ch; c++)
                img[((size_t)y * n + x) * ch + c] = (uint8_t)(((x < n / 2) == (y < n / 2)) ? color : 255 - color);
}

/* Pillow make_sample: the top-left quarter given, the rest mirrored (and inverted off the diagonal). */
static int pil_sample(int x, int y, int n, const uint8_t *q) {
    const int h = n / 2, xm = x < h ? x : n - 1 - x, ym = y < h ? y : n - 1 - y, v = q[ym * h + xm];
    return (x < h) == (y < h) ? v : 255 - v;
}

static int pil_check(int sn, int dn, const uint8_t *q, int ch) {
    uint8_t src[16 * 16 * 3], dst[16 * 16 * 3];
    pil_case(src, sn, ch, 0xe1);
    if (pn_u8_resize_lanczos(src, sn, sn, ch, dst, dn, dn) != 0)
        return 0;
    for (int y = 0; y < dn; y++)
        for (int x = 0; x < dn; x++)
            for (int c = 0; c < ch; c++)
                if (dst[((size_t)y * dn + x) * ch + c] != pil_sample(x, y, dn, q))
                    return 0;
    return 1;
}

static void test_lanczos_pillow(void) {
    static const uint8_t reduce[16] = { 0xe1, 0xe0, 0xe4, 0xd7, 0xe0, 0xdf, 0xe3, 0xd6,
                                        0xe4, 0xe3, 0xe7, 0xda, 0xd7, 0xd6, 0xd9, 0xce };   /* 16 -> 8 */
    static const uint8_t enlarge[36] = { 0xe1, 0xe0, 0xdb, 0xed, 0xf5, 0xb8, 0xe0, 0xdf, 0xda, 0xec, 0xf3, 0xb7,
                                         0xdb, 0xdb, 0xd6, 0xe7, 0xee, 0xb5, 0xed, 0xec, 0xe6, 0xfb, 0xff, 0xbf,
                                         0xf5, 0xf4, 0xee, 0xff, 0xff, 0xc4, 0xb8, 0xb7, 0xb4, 0xbf, 0xc4, 0xa0 };   /* 6 -> 12 */
    ASSERT_TRUE(pil_check(16, 8, reduce, 1) && pil_check(16, 8, reduce, 3));
    ASSERT_TRUE(pil_check(6, 12, enlarge, 1) && pil_check(6, 12, enlarge, 3));
    /* Pillow's consistency case: a flat 512 x 9 to 9 x 512 stays flat */
    static uint8_t flat[512 * 9 * 3], out[512 * 9 * 3];
    for (size_t i = 0; i < sizeof(flat); i++)
        flat[i] = (uint8_t)(i % 3 == 0 ? 200 : i % 3 == 1 ? 7 : 129);
    ASSERT_INT_EQ(0, pn_u8_resize_lanczos(flat, 512, 9, 3, out, 9, 512));
    int same = 1;
    for (size_t i = 0; i < sizeof(out); i++)
        same &= out[i] == flat[i];
    ASSERT_TRUE(same);
    ASSERT_INT_EQ(-1, pn_u8_resize_lanczos(flat, 512, 9, 5, out, 9, 512));
}

/* ---- an independent Lanczos: weights over every source index, a 2-D accessor, the order spelled out ---- */

#define REF_PI 3.14159265358979323846

static double ref_lanczos(double x) {
    if (!(x >= -3.0 && x < 3.0))
        return 0.0;
    if (x == 0.0)
        return 1.0;
    return (3.0 * sin(REF_PI * x) * sin(REF_PI * x / 3.0)) / (REF_PI * REF_PI * x * x);
}

/* Fixed-point taps of output o along an axis of `in` -> `out` (n_in entries). */
static void ref_taps(int in, int out, int o, int32_t *k) {
    const double scale = (double)in / out, fs = scale > 1.0 ? scale : 1.0, c = (o + 0.5) * scale;
    double w[512], sum = 0.0;
    for (int i = 0; i < in; i++)
        sum += w[i] = ref_lanczos((i + 0.5 - c) / fs);
    for (int i = 0; i < in; i++) {
        const double v = w[i] / sum * 4194304.0;
        k[i] = (int32_t)(v < 0 ? v - 0.5 : v + 0.5);
    }
}

static uint8_t ref_clip(int64_t ss) {
    ss >>= 22;
    return (uint8_t)(ss < 0 ? 0 : ss > 255 ? 255 : ss);
}

/* One channel: horizontal then vertical (hv = 1) or the reverse. */
static void ref_resize(const uint8_t *s, int sw, int sh, uint8_t *d, int dw, int dh, int hv) {
    static uint8_t tmp[512 * 512];
    int32_t k[512];
    const int tw = hv ? dw : sw, th = hv ? sh : dh;
    for (int y = 0; y < th; y++)
        for (int x = 0; x < tw; x++) {
            int64_t ss = 1 << 21;
            if (hv) {
                ref_taps(sw, dw, x, k);
                for (int i = 0; i < sw; i++)
                    ss += (int64_t)s[y * sw + i] * k[i];
            } else {
                ref_taps(sh, dh, y, k);
                for (int i = 0; i < sh; i++)
                    ss += (int64_t)s[i * sw + x] * k[i];
            }
            tmp[y * tw + x] = ref_clip(ss);
        }
    for (int y = 0; y < dh; y++)
        for (int x = 0; x < dw; x++) {
            int64_t ss = 1 << 21;
            if (hv) {
                ref_taps(th, dh, y, k);
                for (int i = 0; i < th; i++)
                    ss += (int64_t)tmp[i * tw + x] * k[i];
            } else {
                ref_taps(tw, dw, x, k);
                for (int i = 0; i < tw; i++)
                    ss += (int64_t)tmp[y * tw + i] * k[i];
            }
            d[y * dw + x] = ref_clip(ss);
        }
}

static int resize_matches(int sw, int sh, int dw, int dh, int hv) {
    static uint8_t rgb[64 * 64 * 3], one[64 * 64], got[64 * 64 * 3], want[64 * 64];
    pattern(rgb, sw, sh);
    if (pn_u8_resize_lanczos(rgb, sw, sh, 3, got, dw, dh) != 0)
        return 0;
    for (int c = 0; c < 3; c++) {
        for (int i = 0; i < sw * sh; i++)
            one[i] = rgb[3 * i + c];
        ref_resize(one, sw, sh, want, dw, dh, hv);
        for (int i = 0; i < dw * dh; i++)
            if (got[3 * i + c] != want[i])
                return 0;
    }
    return 1;
}

static void test_lanczos_reference(void) {
    ASSERT_TRUE(resize_matches(37, 23, 64, 48, 1));   /* up both ways */
    ASSERT_TRUE(resize_matches(37, 23, 16, 21, 1));   /* down */
    ASSERT_TRUE(resize_matches(37, 23, 37, 9, 1));    /* height only */
    ASSERT_TRUE(resize_matches(30, 60, 26, 13, 0));   /* height shrinks > 2x the width's: vertical first */
    /* the order is visible: the same case done horizontal-first differs somewhere */
    static uint8_t rgb[30 * 60 * 3], one[30 * 60], a[26 * 13], b[26 * 13];
    pattern(rgb, 30, 60);
    for (int i = 0; i < 30 * 60; i++)
        one[i] = rgb[3 * i + 2];
    ref_resize(one, 30, 60, a, 26, 13, 0);
    ref_resize(one, 30, 60, b, 26, 13, 1);
    ASSERT_TRUE(memcmp(a, b, sizeof(a)) != 0);
}

static void test_luma(void) {
    const uint8_t px[12] = { 255, 0, 0, 0, 255, 0, 0, 0, 255, 77, 77, 77 };
    uint8_t l[4];
    pn_rgb_to_luma(px, 4, 1, l);
    ASSERT_TRUE(l[0] == 76 && l[1] == 150 && l[2] == 29 && l[3] == 77);
}

int main(void) {
    printf("Image codec tests\n");
    RUN_TEST(round_trip);
    RUN_TEST(too_large);
    RUN_TEST(fixture_and_fuzz);
    RUN_TEST(filters_and_channels);
    RUN_TEST(rgb_conversions);
    RUN_TEST(luma);
    RUN_TEST(lanczos_pillow);
    RUN_TEST(lanczos_reference);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
