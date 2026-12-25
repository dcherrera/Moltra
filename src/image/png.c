/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   png.c
 * @brief  PNG decode (chunks, CRC, zlib inflate with stored / fixed / dynamic Huffman blocks, the five
 *         row filters; 8-bit gray, gray+alpha, RGB, RGBA) and PNG encode (8-bit RGB, filter 0 rows,
 *         stored deflate blocks, Adler-32, CRC-32). No compression library.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "png.h"

#include <stdlib.h>
#include <string.h>

/* ---- inflate (RFC 1951) ---- */

typedef struct {
    const unsigned char *src;
    size_t n, pos;
    uint32_t bitbuf;
    int bitcnt;
    unsigned char *dst;
    size_t want, out;
} pn_png_inflate_state;

typedef struct {
    short count[16];
    short symbol[320];
} pn_png_huffman;

static int need_bits(pn_png_inflate_state *s, int k)
{
    uint32_t v = s->bitbuf;
    while (s->bitcnt < k) {
        if (s->pos >= s->n)
            return -1;
        v |= (uint32_t)s->src[s->pos++] << s->bitcnt;
        s->bitcnt += 8;
    }
    s->bitbuf = v >> k;
    s->bitcnt -= k;
    return (int)(v & ((1u << k) - 1u));
}

static int decode_sym(pn_png_inflate_state *s, const pn_png_huffman *h)
{
    int code = 0, first = 0, index = 0;
    for (int len = 1; len < 16; len++) {
        int b = need_bits(s, 1);
        if (b < 0)
            return -1;
        code |= b;
        int count = h->count[len];
        if (code - count < first)
            return h->symbol[index + (code - first)];
        index += count;
        first += count;
        first <<= 1;
        code <<= 1;
    }
    return -1;
}

/* Build canonical Huffman tables; 0 on success (incomplete codes allowed), -1 when over-subscribed. */
static int build_huffman(pn_png_huffman *h, const short *length, int n)
{
    short offs[16];
    memset(h->count, 0, sizeof(h->count));
    for (int i = 0; i < n; i++)
        h->count[length[i]]++;
    if (h->count[0] == n)
        return 0;
    int left = 1;
    for (int len = 1; len < 16; len++) {
        left = (left << 1) - h->count[len];
        if (left < 0)
            return -1;
    }
    offs[1] = 0;
    for (int len = 1; len < 15; len++)
        offs[len + 1] = (short)(offs[len] + h->count[len]);
    for (int i = 0; i < n; i++)
        if (length[i])
            h->symbol[offs[length[i]]++] = (short)i;
    return 0;
}

static const short LEN_BASE[29] = { 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83,
                                    99, 115, 131, 163, 195, 227, 258 };
static const short LEN_EXTRA[29] = { 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0 };
static const short DIST_BASE[30] = { 1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769,
                                     1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577 };
static const short DIST_EXTRA[30] = { 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11,
                                      12, 12, 13, 13 };

static int inflate_codes(pn_png_inflate_state *s, const pn_png_huffman *lit, const pn_png_huffman *dist)
{
    for (;;) {
        int sym = decode_sym(s, lit);
        if (sym < 0)
            return -1;
        if (sym < 256) {
            if (s->out >= s->want)
                return -1;
            s->dst[s->out++] = (unsigned char)sym;
        } else if (sym == 256) {
            return 0;
        } else {
            sym -= 257;
            if (sym >= 29)
                return -1;
            int e = need_bits(s, LEN_EXTRA[sym]);
            int dsym = decode_sym(s, dist);
            if (e < 0 || dsym < 0 || dsym >= 30)
                return -1;
            size_t len = (size_t)(LEN_BASE[sym] + e);
            int de = need_bits(s, DIST_EXTRA[dsym]);
            if (de < 0)
                return -1;
            size_t d = (size_t)(DIST_BASE[dsym] + de);
            if (d > s->out || len > s->want - s->out)
                return -1;
            for (size_t i = 0; i < len; i++, s->out++)
                s->dst[s->out] = s->dst[s->out - d];
        }
    }
}

static int inflate_stored(pn_png_inflate_state *s)
{
    s->bitbuf = 0;
    s->bitcnt = 0;
    if (s->pos + 4 > s->n)
        return -1;
    unsigned len = s->src[s->pos] | (unsigned)s->src[s->pos + 1] << 8;
    unsigned nlen = s->src[s->pos + 2] | (unsigned)s->src[s->pos + 3] << 8;
    s->pos += 4;
    if (len != (~nlen & 0xffffu) || s->pos + len > s->n || len > s->want - s->out)
        return -1;
    memcpy(s->dst + s->out, s->src + s->pos, len);
    s->pos += len;
    s->out += len;
    return 0;
}

static int inflate_fixed(pn_png_inflate_state *s)
{
    short len[288];
    pn_png_huffman lit, dist;
    for (int i = 0; i < 288; i++)
        len[i] = (short)(i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8);
    build_huffman(&lit, len, 288);
    for (int i = 0; i < 30; i++)
        len[i] = 5;
    build_huffman(&dist, len, 30);
    return inflate_codes(s, &lit, &dist);
}

static int inflate_dynamic(pn_png_inflate_state *s)
{
    static const short order[19] = { 16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15 };
    short len[320];
    pn_png_huffman lc, lit, dist;
    int nlen = need_bits(s, 5), ndist = need_bits(s, 5), ncode = need_bits(s, 4);
    if (nlen < 0 || ndist < 0 || ncode < 0 || (nlen += 257) > 286 || (ndist += 1) > 30)
        return -1;
    ncode += 4;
    memset(len, 0, sizeof(len));
    for (int i = 0; i < ncode; i++) {
        int v = need_bits(s, 3);
        if (v < 0)
            return -1;
        len[order[i]] = (short)v;
    }
    if (build_huffman(&lc, len, 19) != 0)
        return -1;
    for (int i = 0; i < nlen + ndist;) {
        int sym = decode_sym(s, &lc), rep = 0;
        short val = 0;
        if (sym < 0)
            return -1;
        if (sym < 16) {
            len[i++] = (short)sym;
            continue;
        }
        if (sym == 16) {
            if (i == 0)
                return -1;
            val = len[i - 1];
            rep = 3 + need_bits(s, 2);
        } else {
            rep = sym == 17 ? 3 + need_bits(s, 3) : 11 + need_bits(s, 7);
        }
        if (rep < 3 || i + rep > nlen + ndist)
            return -1;
        while (rep--)
            len[i++] = val;
    }
    if (len[256] == 0 || build_huffman(&lit, len, nlen) != 0 || build_huffman(&dist, len + nlen, ndist) != 0)
        return -1;
    return inflate_codes(s, &lit, &dist);
}

int pn_png_inflate_zlib(const unsigned char *src, size_t n, unsigned char *dst, size_t want)
{
    if (n < 6 || (src[0] & 0x0f) != 8 || ((src[0] << 8) | src[1]) % 31 != 0 || (src[1] & 0x20))
        return -1;
    pn_png_inflate_state s = { src, n, 2, 0, 0, dst, want, 0 };
    for (int last = 0; !last;) {
        last = need_bits(&s, 1);
        int type = need_bits(&s, 2);
        int rc = last < 0 || type < 0 ? -1 : type == 0 ? inflate_stored(&s) : type == 1 ? inflate_fixed(&s)
                                                    : type == 2 ? inflate_dynamic(&s) : -1;
        if (rc != 0)
            return -1;
    }
    return s.out == want ? 0 : -1;
}

/* ---- PNG container ---- */

/* CRC-32 (IEEE) a nibble at a time from a constant table: no shared state to initialise. */
static uint32_t crc32_of(const unsigned char *p, size_t n)
{
    static const uint32_t nib[16] = { 0x00000000u, 0x1db71064u, 0x3b6e20c8u, 0x26d930acu, 0x76dc4190u, 0x6b6b51f4u,
                                      0x4db26158u, 0x5005713cu, 0xedb88320u, 0xf00f9344u, 0xd6d6a3e8u, 0xcb61b38cu,
                                      0x9b64c2b0u, 0x86d3d2d4u, 0xa00ae278u, 0xbdbdf21cu };
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < n; i++) {
        c ^= p[i];
        c = nib[c & 15] ^ (c >> 4);
        c = nib[c & 15] ^ (c >> 4);
    }
    return c ^ 0xffffffffu;
}

static uint32_t be32(const unsigned char *p)
{
    return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3];
}

static int paeth(int a, int b, int c)
{
    int p = a + b - c, pa = abs(p - a), pb = abs(p - b), pc = abs(p - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

/* Undo the row filters in place; `bpp` bytes per pixel. */
static int unfilter(unsigned char *raw, int w, int h, int bpp, unsigned char *out)
{
    const size_t stride = (size_t)w * bpp;
    for (int y = 0; y < h; y++) {
        const unsigned char *in = raw + y * (stride + 1);
        unsigned char *row = out + y * stride, *prev = y ? row - stride : NULL;
        int f = in[0];
        if (f > 4)
            return -1;
        for (size_t x = 0; x < stride; x++) {
            int a = x >= (size_t)bpp ? row[x - bpp] : 0, b = prev ? prev[x] : 0;
            int c = prev && x >= (size_t)bpp ? prev[x - bpp] : 0;
            int pred = f == 0 ? 0 : f == 1 ? a : f == 2 ? b : f == 3 ? (a + b) / 2 : paeth(a, b, c);
            row[x] = (unsigned char)(in[1 + x] + pred);
        }
    }
    return 0;
}

/* Walk the chunks: IHDR fields and the concatenated IDAT data (caller frees *idat). */
static int read_chunks(const unsigned char *p, size_t n, int *w, int *h, int *ctype, unsigned char **idat,
                       size_t *idat_n)
{
    size_t pos = 8, cap = 0;
    int seen_ihdr = 0, seen_iend = 0;
    *idat = NULL;
    *idat_n = 0;
    while (!seen_iend) {
        if (pos + 12 > n)
            return -1;
        uint32_t len = be32(p + pos);
        if (len > n - pos - 12 || crc32_of(p + pos + 4, len + 4) != be32(p + pos + 8 + len))
            return -1;
        const unsigned char *type = p + pos + 4, *data = p + pos + 8;
        if (!memcmp(type, "IHDR", 4) && len == 13) {
            *w = (int)be32(data);
            *h = (int)be32(data + 4);
            *ctype = data[9];
            if (data[8] != 8 || data[10] || data[11] || data[12] || *w <= 0 || *h <= 0 || *w > 16384 || *h > 16384 ||
                (uint64_t)*w * (uint64_t)*h > PN_PNG_MAX_PIXELS)
                return -1;
            seen_ihdr = 1;
        } else if (!memcmp(type, "IDAT", 4)) {
            if (*idat_n + len > cap) {
                cap = (*idat_n + len) * 2;
                unsigned char *g = realloc(*idat, cap);
                if (!g)
                    return -1;
                *idat = g;
            }
            memcpy(*idat + *idat_n, data, len);
            *idat_n += len;
        } else if (!memcmp(type, "IEND", 4)) {
            seen_iend = 1;
        }
        pos += 12 + len;
    }
    return seen_ihdr && *idat_n ? 0 : -1;
}

int pn_png_decode(const unsigned char *png, size_t n, uint8_t **rgb, int *w, int *h, uint8_t **alpha)
{
    unsigned char *idat = NULL, *raw = NULL, *pix = NULL;
    size_t idat_n = 0;
    int ctype = -1, rc = -1;
    if (!png || !rgb || !w || !h)
        return -1;
    *rgb = NULL;
    if (alpha)
        *alpha = NULL;
    if (n < 8 || memcmp(png, "\x89PNG\r\n\x1a\n", 8) != 0 || read_chunks(png, n, w, h, &ctype, &idat, &idat_n) != 0)
        goto out;
    const int bpp = ctype == 0 ? 1 : ctype == 4 ? 2 : ctype == 2 ? 3 : ctype == 6 ? 4 : 0;
    const int has_alpha = ctype == 4 || ctype == 6;
    const size_t px = (size_t)*w * (size_t)*h, stride = (size_t)*w * (size_t)bpp;
    if (!bpp || !(raw = malloc((stride + 1) * (size_t)*h)) || !(pix = malloc(stride * (size_t)*h)) ||
        !(*rgb = malloc(px * 3)) || (alpha && has_alpha && !(*alpha = malloc(px))))
        goto out;
    if (pn_png_inflate_zlib(idat, idat_n, raw, (stride + 1) * (size_t)*h) != 0 || unfilter(raw, *w, *h, bpp, pix) != 0)
        goto out;
    for (size_t i = 0; i < px; i++) {
        const unsigned char *s = pix + i * (size_t)bpp;
        for (int c = 0; c < 3; c++)
            (*rgb)[3 * i + (size_t)c] = s[bpp < 3 ? 0 : c];
        if (alpha && has_alpha)
            (*alpha)[i] = s[bpp - 1];
    }
    rc = 0;
out:
    if (rc != 0) {
        free(*rgb);
        *rgb = NULL;
        if (alpha) {
            free(*alpha);
            *alpha = NULL;
        }
    }
    free(idat);
    free(raw);
    free(pix);
    return rc;
}

static unsigned char *put32(unsigned char *p, uint32_t v)
{
    p[0] = (unsigned char)(v >> 24);
    p[1] = (unsigned char)(v >> 16);
    p[2] = (unsigned char)(v >> 8);
    p[3] = (unsigned char)v;
    return p + 4;
}

/* One chunk at p: length, type, data, CRC. Returns the end. */
static unsigned char *put_chunk(unsigned char *p, const char *type, const unsigned char *data, uint32_t len)
{
    p = put32(p, len);
    memcpy(p, type, 4);
    if (len)
        memmove(p + 4, data, len);
    uint32_t c = crc32_of(p, len + 4);
    return put32(p + 4 + len, c);
}

int pn_png_encode(const uint8_t *rgb, int w, int h, unsigned char **png, size_t *n)
{
    if (!rgb || !png || !n || w < 1 || h < 1 || (uint64_t)w * (uint64_t)h > PN_PNG_MAX_PIXELS)
        return -1;
    const size_t stride = (size_t)w * 3, raw_n = (stride + 1) * (size_t)h;
    const size_t blocks = raw_n / 65535 + 1, z_n = 2 + raw_n + 5 * blocks + 4;
    unsigned char *z = malloc(z_n), *out = malloc(8 + 25 + 12 + z_n + 12);
    if (!z || !out) {
        free(z);
        free(out);
        return -1;
    }
    unsigned char *q = z;
    *q++ = 0x78;
    *q++ = 0x01;
    uint32_t a = 1, b = 0;
    size_t left = raw_n, at = 0;
    while (left || at == 0) {
        size_t k = left < 65535 ? left : 65535;
        *q++ = (unsigned char)(k == left);
        q[0] = (unsigned char)k;
        q[1] = (unsigned char)(k >> 8);
        q[2] = (unsigned char)~k;
        q[3] = (unsigned char)(~k >> 8);
        q += 4;
        for (size_t i = 0; i < k; i++, at++) {
            size_t row = at / (stride + 1), col = at % (stride + 1);
            unsigned char v = col == 0 ? 0 : rgb[row * stride + col - 1];
            *q++ = v;
            a = (a + v) % 65521u;
            b = (b + a) % 65521u;
        }
        left -= k;
        if (raw_n == 0)
            break;
    }
    q = put32(q, b << 16 | a);
    unsigned char ihdr[13], *p = out;
    put32(ihdr, (uint32_t)w);
    put32(ihdr + 4, (uint32_t)h);
    ihdr[8] = 8, ihdr[9] = 2, ihdr[10] = ihdr[11] = ihdr[12] = 0;
    memcpy(p, "\x89PNG\r\n\x1a\n", 8);
    p = put_chunk(p + 8, "IHDR", ihdr, 13);
    p = put_chunk(p, "IDAT", z, (uint32_t)(q - z));
    p = put_chunk(p, "IEND", NULL, 0);
    free(z);
    *png = out;
    *n = (size_t)(p - out);
    return 0;
}
