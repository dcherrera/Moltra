/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   mp3_internal.h
 * @brief  Shared pieces of the Layer III encoder: the bit writer and the per-granule
 *         quantise + Huffman stage (mp3_huff.c) that mp3_enc.c drives.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_AUDIO_MP3_INTERNAL_H
#define PN_AUDIO_MP3_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#define MP3_GRANULE 576

typedef struct {
    uint8_t *data;
    size_t cap;        /* bytes available */
    size_t bitpos;
} mp3_bits;

static inline void mp3_put(mp3_bits *w, uint32_t value, int n)
{
    for (int i = n - 1; i >= 0; i--) {
        size_t byte = w->bitpos >> 3;

        if (byte < w->cap && ((value >> i) & 1u))
            w->data[byte] |= (uint8_t)(0x80u >> (w->bitpos & 7));
        w->bitpos++;
    }
}

/* One granule of one channel after quantisation: the side-info fields and its main-data bits. */
typedef struct {
    int ix[MP3_GRANULE];
    int global_gain;
    int big_values;            /* pairs */
    int count1;                /* quadruples */
    int table_select[3];
    int region0_count, region1_count;
    int count1_table;          /* 0 = A, 1 = B */
    int part2_3_length;        /* bits */
} mp3_granule;

/** Long-block scalefactor band boundaries (23 entries, 0..576) for the MPEG-1 rate index
 *  (0 = 44.1 kHz, 1 = 48 kHz, 2 = 32 kHz). */
const int *mp3_sfb_long(int rate_index);

/** Quantise xr[576] with the smallest global gain whose Huffman cost fits max_bits. */
void mp3_quantize_granule(const float *xr, int rate_index, int max_bits, mp3_granule *g);

/** Write the granule's Huffman-coded main data (no scalefactors: slen 0). */
void mp3_write_huffman(mp3_bits *w, const mp3_granule *g, int rate_index);

#endif /* PN_AUDIO_MP3_INTERNAL_H */
