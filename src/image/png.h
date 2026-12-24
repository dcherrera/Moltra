/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   png.h
 * @brief  PNG for image models, no compression library: decode 8-bit gray / gray+alpha / RGB / RGBA,
 *         non-interlaced (own RFC 1950/1951 inflate) to packed RGB plus optional alpha; encode packed
 *         RGB with stored deflate blocks. Images above PN_PNG_MAX_PIXELS are refused before any
 *         allocation, so a small compressed file cannot ask for a huge buffer.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_IMAGE_PNG_H
#define PN_IMAGE_PNG_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PN_PNG_MAX_PIXELS (4096u * 4096u)

/** zlib-stream inflate into exactly `want` bytes. 0, or -1 on a corrupt, short or long stream. */
int pn_png_inflate_zlib(const unsigned char *src, size_t n, unsigned char *dst, size_t want);

/**
 * Decode to packed RGB (`*rgb`, w * h * 3, caller frees). With `alpha` non-NULL, an image that has an
 * alpha channel also gets `*alpha` (w * h, caller frees); one without gets *alpha = NULL. Returns 0, or
 * -1 on a corrupt / truncated file or a form not taken (16-bit, palette, interlace, too large).
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
int pn_png_decode(const unsigned char *png, size_t n, uint8_t **rgb, int *w, int *h, uint8_t **alpha);

/**
 * Encode packed RGB (w * h * 3) as PNG (`*png`, caller frees, `*n` bytes). Returns 0, or -1 on bad
 * arguments or allocation failure.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
int pn_png_encode(const uint8_t *rgb, int w, int h, unsigned char **png, size_t *n);

#ifdef __cplusplus
}
#endif

#endif /* PN_IMAGE_PNG_H */
