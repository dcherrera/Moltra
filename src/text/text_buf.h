/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   text_buf.h
 * @brief  Growable NUL-terminated string used by the text front end (normaliser, number words).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_TEXT_BUF_H
#define PN_TEXT_BUF_H

#include <stdlib.h>
#include <string.h>

typedef struct {
    char *s;
    size_t len, cap;
    int oom;
} pn_text_buf;

static inline void pn_tb_putn(pn_text_buf *b, const char *s, size_t n)
{
    if (b->oom)
        return;
    if (b->len + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 64;
        char *grown;

        while (cap < b->len + n + 1)
            cap *= 2;
        grown = realloc(b->s, cap);
        if (!grown) {
            b->oom = 1;
            return;
        }
        b->s = grown;
        b->cap = cap;
    }
    memcpy(b->s + b->len, s, n);
    b->len += n;
    b->s[b->len] = 0;
}

static inline void pn_tb_puts(pn_text_buf *b, const char *s)
{
    pn_tb_putn(b, s, strlen(s));
}

static inline void pn_tb_putc(pn_text_buf *b, char c)
{
    pn_tb_putn(b, &c, 1);
}

/* Append a word, with one space before it unless the buffer is empty or ends in a space, a
 * hyphen, a newline or an opening bracket / quote. */
static inline void pn_tb_word(pn_text_buf *b, const char *w)
{
    if (b->len && !strchr(" -\n([{\"\x27/", b->s[b->len - 1]))
        pn_tb_putc(b, ' ');
    pn_tb_puts(b, w);
}

#endif /* PN_TEXT_BUF_H */
