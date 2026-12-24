/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   audio_flac_read.h
 * @brief  Test-only FLAC decoder (RFC 9639): STREAMINFO, frame headers with CRC-8, constant /
 *         verbatim / fixed / LPC subframes with wasted bits, Rice residuals (4/5-bit, escape),
 *         all channel assignments, CRC-16, and the MD5 of the decoded samples.
 *
 * Written independently of flac_enc.c from the specification so the two do not share a
 * misreading; the round-trip test also runs the reference `flac -t` when it is installed.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_TESTS_AUDIO_FLAC_READ_H
#define PN_TESTS_AUDIO_FLAC_READ_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../src/audio/md5.h"

typedef struct {
    const uint8_t *p;
    size_t len, bitpos;
    int err;
} flr_bits;

static uint32_t flr_get(flr_bits *b, int n)
{
    uint32_t v = 0;
    for (int i = 0; i < n; i++) {
        size_t byte = b->bitpos >> 3;
        if (byte >= b->len) {
            b->err = 1;
            return 0;
        }
        v = (v << 1) | ((b->p[byte] >> (7 - (b->bitpos & 7))) & 1u);
        b->bitpos++;
    }
    return v;
}

static int32_t flr_signed(flr_bits *b, int n)
{
    uint32_t v = flr_get(b, n);
    if (n < 32 && (v & (1u << (n - 1))))
        return (int32_t)(v | ~((1u << n) - 1));
    return (int32_t)v;
}

static uint8_t flr_crc8(const uint8_t *p, size_t n)
{
    uint8_t c = 0;
    for (size_t i = 0; i < n; i++) {
        c ^= p[i];
        for (int k = 0; k < 8; k++)
            c = (uint8_t)(c & 0x80 ? (c << 1) ^ 0x07 : c << 1);
    }
    return c;
}

static uint16_t flr_crc16(const uint8_t *p, size_t n)
{
    uint16_t c = 0;
    for (size_t i = 0; i < n; i++) {
        c ^= (uint16_t)(p[i] << 8);
        for (int k = 0; k < 8; k++)
            c = (uint16_t)(c & 0x8000 ? (c << 1) ^ 0x8005 : c << 1);
    }
    return c;
}

typedef struct {
    int rate, channels, bits;
    uint64_t total;
    uint8_t md5[16];
    int32_t *samples;     /* interleaved */
    size_t frames;        /* decoded per channel */
    int frames_decoded;
    char why[96];         /* first error */
} flr_stream;

static int flr_residual(flr_bits *b, int32_t *out, size_t block, int order)
{
    int method = (int)flr_get(b, 2), part_order = (int)flr_get(b, 4);
    int pbits = method == 0 ? 4 : 5, escape = method == 0 ? 15 : 31;
    size_t parts = (size_t)1 << part_order, pos = (size_t)order;

    if (method > 1)
        return -1;
    for (size_t p = 0; p < parts; p++) {
        size_t n = (block >> part_order) - (p == 0 ? (size_t)order : 0);
        int k = (int)flr_get(b, pbits);
        if (k == escape) {
            int raw = (int)flr_get(b, 5);
            for (size_t i = 0; i < n; i++)
                out[pos++] = raw ? flr_signed(b, raw) : 0;
            continue;
        }
        for (size_t i = 0; i < n; i++) {
            uint32_t q = 0, u;
            while (flr_get(b, 1) == 0 && !b->err)
                q++;
            u = (q << k) | (k ? flr_get(b, k) : 0);
            out[pos++] = (int32_t)((u >> 1) ^ (0u - (u & 1)));
        }
    }
    return b->err ? -1 : 0;
}

static int flr_subframe(flr_bits *b, int32_t *x, size_t block, int bps)
{
    int type, wasted = 0;

    if (flr_get(b, 1) != 0)
        return -1;
    type = (int)flr_get(b, 6);
    if (flr_get(b, 1)) {
        wasted = 1;
        while (flr_get(b, 1) == 0 && !b->err)
            wasted++;
        bps -= wasted;
    }
    if (type == 0) {
        int32_t v = flr_signed(b, bps);
        for (size_t i = 0; i < block; i++)
            x[i] = v;
    } else if (type == 1) {
        for (size_t i = 0; i < block; i++)
            x[i] = flr_signed(b, bps);
    } else if (type >= 8 && type <= 12) {
        static const int coef[5][4] = { { 0 }, { 1 }, { 2, -1 }, { 3, -3, 1 }, { 4, -6, 4, -1 } };
        int order = type - 8;
        for (int i = 0; i < order; i++)
            x[i] = flr_signed(b, bps);
        if (flr_residual(b, x, block, order) != 0)
            return -1;
        for (size_t i = (size_t)order; i < block; i++) {
            int64_t pred = 0;
            for (int j = 0; j < order; j++)
                pred += (int64_t)coef[order][j] * x[i - 1 - (size_t)j];
            x[i] = (int32_t)(x[i] + pred);
        }
    } else if (type >= 32) {
        int order = type - 31, precision, shift;
        int32_t qlp[32];
        for (int i = 0; i < order; i++)
            x[i] = flr_signed(b, bps);
        precision = (int)flr_get(b, 4) + 1;
        shift = flr_signed(b, 5);
        if (precision == 16 || shift < 0)
            return -1;
        for (int i = 0; i < order; i++)
            qlp[i] = flr_signed(b, precision);
        if (flr_residual(b, x, block, order) != 0)
            return -1;
        for (size_t i = (size_t)order; i < block; i++) {
            int64_t sum = 0;
            for (int j = 0; j < order; j++)
                sum += (int64_t)qlp[j] * x[i - 1 - (size_t)j];
            x[i] = (int32_t)(x[i] + (sum >> shift));
        }
    } else {
        return -1;
    }
    for (size_t i = 0; wasted && i < block; i++)
        x[i] = (int32_t)((uint32_t)x[i] << wasted);
    return b->err ? -1 : 0;
}

static int flr_frame(flr_stream *s, const uint8_t *d, size_t len, size_t *used)
{
    static const int rates[12] = { 0, 88200, 176400, 192000, 8000, 16000, 22050, 24000,
                                   32000, 44100, 48000, 96000 };
    static const int sizes[8] = { 0, 8, 12, 0, 16, 20, 24, 32 };
    flr_bits b = { d, len, 0, 0 };
    int bs_code, sr_code, assign, size_code, bps;
    size_t block = 0, hdr_end;
    int32_t *ch[8];
    uint32_t lead;

    if (flr_get(&b, 14) != 0x3FFE || flr_get(&b, 1) != 0)
        return -1;
    flr_get(&b, 1);
    bs_code = (int)flr_get(&b, 4);
    sr_code = (int)flr_get(&b, 4);
    assign = (int)flr_get(&b, 4);
    size_code = (int)flr_get(&b, 3);
    if (flr_get(&b, 1) != 0)
        return -1;
    lead = flr_get(&b, 8);
    if (lead & 0x80) {
        int ones = 0;
        while (ones < 8 && (lead & (0x80u >> ones)))
            ones++;
        if (ones < 2 || ones > 7)
            return -1;
        for (int i = 1; i < ones; i++)
            if ((flr_get(&b, 8) & 0xC0) != 0x80)
                return -1;
    }
    if (bs_code == 1) block = 192;
    else if (bs_code >= 2 && bs_code <= 5) block = (size_t)576 << (bs_code - 2);
    else if (bs_code == 6) block = flr_get(&b, 8) + 1;
    else if (bs_code == 7) block = flr_get(&b, 16) + 1;
    else if (bs_code >= 8) block = (size_t)256 << (bs_code - 8);
    if (sr_code == 12) flr_get(&b, 8);
    else if (sr_code == 13 || sr_code == 14) flr_get(&b, 16);
    else if (sr_code >= 1 && sr_code < 12 && rates[sr_code] != s->rate) return -1;
    hdr_end = b.bitpos / 8;
    if (flr_get(&b, 8) != flr_crc8(d, hdr_end))
        return -2;
    bps = size_code ? sizes[size_code] : s->bits;
    if (block == 0 || bps != s->bits || (assign < 8 && assign + 1 != s->channels))
        return -1;
    for (int c = 0; c < s->channels; c++) {
        int extra = (assign == 8 && c == 1) || (assign == 9 && c == 0) || (assign == 10 && c == 1);
        ch[c] = malloc(sizeof(int32_t) * block);
        if (flr_subframe(&b, ch[c], block, bps + extra) != 0)
            return -1;
    }
    for (size_t i = 0; i < block; i++) {
        if (assign == 8) ch[1][i] = ch[0][i] - ch[1][i];
        else if (assign == 9) ch[0][i] += ch[1][i];
        else if (assign == 10) {
            int64_t mid = ((int64_t)ch[0][i] << 1) | (ch[1][i] & 1), side = ch[1][i];
            ch[0][i] = (int32_t)((mid + side) >> 1);
            ch[1][i] = (int32_t)((mid - side) >> 1);
        }
    }
    if (b.bitpos & 7)
        flr_get(&b, 8 - (int)(b.bitpos & 7));
    if (flr_crc16(d, b.bitpos / 8) != (uint16_t)flr_get(&b, 16))
        return -3;
    s->samples = realloc(s->samples, sizeof(int32_t) * (s->frames + block) * (size_t)s->channels);
    for (size_t i = 0; i < block; i++)
        for (int c = 0; c < s->channels; c++)
            s->samples[(s->frames + i) * (size_t)s->channels + (size_t)c] = ch[c][i];
    for (int c = 0; c < s->channels; c++)
        free(ch[c]);
    s->frames += block;
    *used = b.bitpos / 8;
    return b.err ? -1 : 0;
}

/* Decode a whole stream; 0 on success (CRCs good, MD5 matches when STREAMINFO has one). */
static int flr_decode(const uint8_t *d, size_t len, flr_stream *s)
{
    size_t pos = 4;
    int last = 0;

    memset(s, 0, sizeof(*s));
    if (len < 42 || memcmp(d, "fLaC", 4) != 0)
        return snprintf(s->why, sizeof(s->why), "no fLaC marker"), -1;
    while (!last && pos + 4 <= len) {
        int type = d[pos] & 0x7F;
        size_t blen = (size_t)d[pos + 1] << 16 | (size_t)d[pos + 2] << 8 | d[pos + 3];
        last = d[pos] >> 7;
        if (type == 0) {
            const uint8_t *si = d + pos + 4;
            uint64_t packed = 0;
            for (int i = 0; i < 8; i++)
                packed = packed << 8 | si[10 + i];
            s->rate = (int)(packed >> 44);
            s->channels = (int)((packed >> 41) & 7) + 1;
            s->bits = (int)((packed >> 36) & 31) + 1;
            s->total = packed & 0xFFFFFFFFFull;
            memcpy(s->md5, si + 18, 16);
        }
        pos += 4 + blen;
    }
    while (pos < len) {
        size_t used = 0;
        int rc = flr_frame(s, d + pos, len - pos, &used);
        if (rc != 0)
            return snprintf(s->why, sizeof(s->why), "frame %d: error %d", s->frames_decoded, rc), -1;
        pos += used;
        s->frames_decoded++;
    }
    if (s->total && s->total != s->frames)
        return snprintf(s->why, sizeof(s->why), "total %llu != decoded %zu",
                        (unsigned long long)s->total, s->frames), -1;
    {
        static const uint8_t zero[16] = { 0 };
        if (memcmp(s->md5, zero, 16) != 0) {
            pn_md5 ctx;
            uint8_t got[16], buf[4];
            int bytes = (s->bits + 7) / 8;
            pn_md5_init(&ctx);
            for (size_t i = 0; i < s->frames * (size_t)s->channels; i++) {
                for (int k = 0; k < bytes; k++)
                    buf[k] = (uint8_t)(s->samples[i] >> (8 * k));
                pn_md5_update(&ctx, buf, (size_t)bytes);
            }
            pn_md5_final(&ctx, got);
            if (memcmp(got, s->md5, 16) != 0)
                return snprintf(s->why, sizeof(s->why), "MD5 mismatch"), -1;
        }
    }
    return 0;
}

#endif /* PN_TESTS_AUDIO_FLAC_READ_H */
