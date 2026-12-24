/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   text_num.c
 * @brief  Implementation of the English number words.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "text_num.h"

#include <string.h>

static const char *ONES[20] = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen",
};
static const char *TENS[10] = {
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
};
static const char *SCALES[7] = {
    "", "thousand", "million", "billion", "trillion", "quadrillion", "quintillion",
};

/* 0 < n < 1000 */
static void below_thousand(pn_text_buf *b, unsigned n)
{
    if (n >= 100) {
        pn_tb_word(b, ONES[n / 100]);
        pn_tb_word(b, "hundred");
        n %= 100;
        if (n == 0)
            return;
    }
    if (n < 20) {
        pn_tb_word(b, ONES[n]);
        return;
    }
    pn_tb_word(b, TENS[n / 10]);
    if (n % 10) {
        pn_tb_putc(b, '-');
        pn_tb_puts(b, ONES[n % 10]);
    }
}

void pn_num_cardinal(pn_text_buf *b, uint64_t n)
{
    unsigned groups[7];
    int count = 0;

    if (n == 0) {
        pn_tb_word(b, "zero");
        return;
    }
    while (n) {
        groups[count++] = (unsigned)(n % 1000);
        n /= 1000;
    }
    for (int g = count - 1; g >= 0; g--) {
        if (!groups[g])
            continue;
        below_thousand(b, groups[g]);
        if (g)
            pn_tb_word(b, SCALES[g]);
    }
}

/* Turn the last word of the buffer (a cardinal) into its ordinal. */
static void ordinalize_tail(pn_text_buf *b)
{
    static const struct { const char *card, *ord; } irregular[] = {
        { "one", "first" }, { "two", "second" }, { "three", "third" }, { "five", "fifth" },
        { "eight", "eighth" }, { "nine", "ninth" }, { "twelve", "twelfth" },
    };
    size_t start = b->len;

    while (start > 0 && b->s[start - 1] != ' ' && b->s[start - 1] != '-')
        start--;
    for (size_t i = 0; i < sizeof(irregular) / sizeof(irregular[0]); i++) {
        if (strcmp(b->s + start, irregular[i].card) == 0) {
            b->len = start;
            b->s[b->len] = 0;
            pn_tb_puts(b, irregular[i].ord);
            return;
        }
    }
    if (b->len > start && b->s[b->len - 1] == 'y') {
        b->len--;
        pn_tb_puts(b, "ieth");
        return;
    }
    pn_tb_puts(b, "th");
}

void pn_num_ordinal(pn_text_buf *b, uint64_t n)
{
    pn_num_cardinal(b, n);
    ordinalize_tail(b);
}

void pn_num_year(pn_text_buf *b, uint64_t n)
{
    unsigned hi = (unsigned)(n / 100), lo = (unsigned)(n % 100);

    if (n < 1000 || n > 9999 || (hi % 10 == 0 && lo < 10)) {
        pn_num_cardinal(b, n);
        return;
    }
    below_thousand(b, hi);
    if (lo == 0) {
        pn_tb_word(b, "hundred");
    } else if (lo < 10) {
        pn_tb_word(b, "oh");
        pn_tb_word(b, ONES[lo]);
    } else {
        below_thousand(b, lo);
    }
}

void pn_num_digits(pn_text_buf *b, const char *digits, int count)
{
    for (int i = 0; i < count; i++)
        if (digits[i] >= '0' && digits[i] <= '9')
            pn_tb_word(b, ONES[digits[i] - '0']);
}

void pn_num_denominator(pn_text_buf *b, uint64_t n, int plural)
{
    if (n == 2) {
        pn_tb_word(b, plural ? "halves" : "half");
        return;
    }
    if (n == 4) {
        pn_tb_word(b, plural ? "quarters" : "quarter");
        return;
    }
    pn_num_ordinal(b, n);
    if (plural)
        pn_tb_putc(b, 's');
}
