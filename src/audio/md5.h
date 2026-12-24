/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   md5.h
 * @brief  MD5 (RFC 1321), incremental; FLAC's STREAMINFO carries the MD5 of the raw samples.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_AUDIO_MD5_H
#define PN_AUDIO_MD5_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t state[4];
    uint64_t bytes;
    uint8_t block[64];
} pn_md5;

void pn_md5_init(pn_md5 *ctx);
void pn_md5_update(pn_md5 *ctx, const void *data, size_t len);
void pn_md5_final(pn_md5 *ctx, uint8_t digest[16]);

#endif /* PN_AUDIO_MD5_H */
