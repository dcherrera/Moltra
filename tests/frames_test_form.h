/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   frames_test_form.h
 * @brief  Test fixture for POST /v1/frames/interpolations: build a multipart/form-data body from
 *         text fields and PNG files, and make small RGB test frames. Header-only (static), shared
 *         by test_frames_request.c and test_openai_frames.c.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#ifndef PN_TEST_FRAMES_TEST_FORM_H
#define PN_TEST_FRAMES_TEST_FORM_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../src/image/png.h"

#define FT_BOUNDARY "frames-test-boundary"
#define FT_CONTENT_TYPE "multipart/form-data; boundary=" FT_BOUNDARY

typedef struct {
    char  *data;
    size_t len, cap;
} ft_body;

static void ft_put(ft_body *b, const void *p, size_t n)
{
    if (b->len + n + 1 > b->cap) {
        size_t cap = (b->len + n + 1) * 2;
        char *d = realloc(b->data, cap);
        if (!d)
            return;
        b->data = d;
        b->cap = cap;
    }
    memcpy(b->data + b->len, p, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void ft_puts(ft_body *b, const char *s) { ft_put(b, s, strlen(s)); }

/* A text field. */
static void ft_field(ft_body *b, const char *name, const char *value)
{
    ft_puts(b, "--" FT_BOUNDARY "\r\nContent-Disposition: form-data; name=\"");
    ft_puts(b, name);
    ft_puts(b, "\"\r\n\r\n");
    ft_puts(b, value);
    ft_puts(b, "\r\n");
}

/* A file field. */
static void ft_file(ft_body *b, const char *name, const void *bytes, size_t n)
{
    ft_puts(b, "--" FT_BOUNDARY "\r\nContent-Disposition: form-data; name=\"");
    ft_puts(b, name);
    ft_puts(b, "\"; filename=\"");
    ft_puts(b, name);
    ft_puts(b, ".png\"\r\nContent-Type: image/png\r\n\r\n");
    ft_put(b, bytes, n);
    ft_puts(b, "\r\n");
}

static void ft_end(ft_body *b) { ft_puts(b, "--" FT_BOUNDARY "--\r\n"); }

/* A w x h RGB8 frame filled from a seed (malloc'd). */
static uint8_t *ft_frame(int w, int h, int seed)
{
    uint8_t *rgb = malloc((size_t)w * (size_t)h * 3);
    for (size_t i = 0; rgb && i < (size_t)w * (size_t)h * 3; i++)
        rgb[i] = (uint8_t)((i * 7u + (size_t)seed * 31u) & 0xffu);
    return rgb;
}

/* The same frame as a PNG (malloc'd, *n bytes), or NULL. */
static unsigned char *ft_png(int w, int h, int seed, size_t *n)
{
    uint8_t *rgb = ft_frame(w, h, seed);
    unsigned char *png = NULL;
    if (!rgb || pn_png_encode(rgb, w, h, &png, n) != 0)
        png = NULL;
    free(rgb);
    return png;
}

#endif /* PN_TEST_FRAMES_TEST_FORM_H */
