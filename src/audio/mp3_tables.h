/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   mp3_tables.h
 * @brief  ISO/IEC 11172-3 Layer III tables used by the MP3 encoder (mp3_tables.c is generated
 *         by tools/gen_mp3_tables.c).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_AUDIO_MP3_TABLES_H
#define PN_AUDIO_MP3_TABLES_H

#include <stdint.h>

typedef struct {
    const uint32_t *codes;  /* (code << 5) | length, index x * size + y; NULL: table not used */
    int size;               /* values 0..size-1 per symbol (16 = 15 plus escape) */
    int linbits;
} pn_mp3_huff_table;

extern const pn_mp3_huff_table pn_mp3_huff[32];
extern const uint32_t pn_mp3_count1_a[16];
extern const uint32_t pn_mp3_count1_b[16];
extern const int32_t pn_mp3_synth_window[512]; /* D[n] * 65536 */

#endif /* PN_AUDIO_MP3_TABLES_H */
