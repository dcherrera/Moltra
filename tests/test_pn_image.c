/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_pn_image.c
 * @brief  PNG and pixel conversions: encode -> decode round trip; files from another encoder (a
 *         compressed fixture; every row filter incl. Paeth ties; gray, gray+alpha, RGBA with alpha out);
 *         refusals (bad CRC, truncation, oversize, 16-bit) and 4000 byte flips without a crash; and the
 *         u8 <-> f32 [-1, 1] formulas incl. round-half-even and NaN.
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

int main(void) {
    printf("Image codec tests\n");
    RUN_TEST(round_trip);
    RUN_TEST(too_large);
    RUN_TEST(fixture_and_fuzz);
    RUN_TEST(filters_and_channels);
    RUN_TEST(rgb_conversions);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
