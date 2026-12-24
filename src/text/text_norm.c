/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   text_norm.c
 * @brief  Implementation of the English normaliser: a left-to-right scanner that recognises a
 *         token at the cursor (currency, number with its suffix, word / abbreviation, symbol),
 *         writes its spoken form and moves past it. Word-level tables (abbreviations, months,
 *         units, roman numerals) are in text_norm_words.c.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "text_norm.h"

#include <ctype.h>
#include <stdint.h>
#include <string.h>
#include <strings.h>

#include "text_buf.h"
#include "text_norm_internal.h"
#include "text_num.h"

/* ---- number tokens ----------------------------------------------------------------------- */

const char *tn_parse_number(const char *p, tn_number *n)
{
    memset(n, 0, sizeof(*n));
    n->int_start = p;
    while (isdigit((unsigned char)*p)) {
        if (n->int_digits < 19)
            n->int_value = n->int_value * 10 + (uint64_t)(*p - '0');
        n->int_digits++;
        p++;
        /* thousands separators: ",ddd" not followed by another digit */
        if (*p == ',' && isdigit((unsigned char)p[1]) && isdigit((unsigned char)p[2]) &&
            isdigit((unsigned char)p[3]) && !isdigit((unsigned char)p[4]) && n->int_digits <= 3 + 3 * 6) {
            n->grouped = 1;
            p++;
        }
    }
    if (*p == '.' && isdigit((unsigned char)p[1])) {
        n->frac = p + 1;
        p++;
        while (isdigit((unsigned char)*p)) {
            n->frac_digits++;
            p++;
        }
    }
    n->overflow = n->int_digits > 18;
    n->end = p;
    return p;
}

int tn_is_year(const tn_number *n)
{
    return !n->grouped && !n->frac && n->int_digits == 4 && n->int_value >= 1100 &&
           n->int_value <= 2099;
}

/* Cardinal (or digit by digit for leading zeros / overflow), then "point d d d". */
void tn_say_number(pn_text_buf *b, const tn_number *n)
{
    if (n->overflow || (n->int_digits > 1 && n->int_start[0] == '0' && !n->grouped))
        pn_num_digits(b, n->int_start, n->int_digits);
    else
        pn_num_cardinal(b, n->int_value);
    if (n->frac) {
        pn_tb_word(b, "point");
        pn_num_digits(b, n->frac, n->frac_digits);
    }
}

/* "am", "a.m.", "AM", "pm" ... starting at p; returns its length (0 if none). */
static size_t am_pm(const char *p, char *which)
{
    static const char *forms[] = { "a.m.", "p.m.", "am", "pm", "a.m", "p.m" };

    for (size_t i = 0; i < sizeof(forms) / sizeof(forms[0]); i++) {
        size_t len = strlen(forms[i]);

        if (strncasecmp(p, forms[i], len) == 0 && !isalpha((unsigned char)p[len])) {
            *which = (char)tolower((unsigned char)p[0]);
            return len;
        }
    }
    return 0;
}

static void say_am_pm(pn_text_buf *b, char which)
{
    pn_tb_word(b, which == 'a' ? "a" : "p");
    pn_tb_word(b, "m");
}

/* ---- number with what follows it -------------------------------------------------------- */

static const char *say_time(pn_text_buf *b, const tn_number *h, const char *p)
{
    unsigned minutes = (unsigned)(p[1] - '0') * 10 + (unsigned)(p[2] - '0');
    const char *q = p + 3, *s;
    char which = 0;
    size_t ap;

    if (*q == ':' && isdigit((unsigned char)q[1]) && isdigit((unsigned char)q[2]))
        q += 3; /* seconds are not read */
    s = q;
    while (*s == ' ')
        s++;
    ap = am_pm(s, &which);
    pn_num_cardinal(b, h->int_value);
    if (minutes == 0 && !ap) {
        pn_tb_word(b, "o'clock");
    } else if (minutes > 0 && minutes < 10) {
        pn_tb_word(b, "oh");
        pn_num_cardinal(b, minutes);
    } else if (minutes) {
        pn_num_cardinal(b, minutes);
    }
    if (ap) {
        say_am_pm(b, which);
        q = s + ap;
        /* "p.m." ending a sentence keeps its full stop */
        if (q[-1] == '.' && (*q == 0 || (*q == ' ' && isupper((unsigned char)q[1]))))
            pn_tb_putc(b, '.');
    }
    return q;
}

static const char *say_slash(pn_text_buf *b, const tn_number *a, const char *p)
{
    tn_number d, y;
    const char *q = tn_parse_number(p + 1, &d);

    if (*q == '/' && isdigit((unsigned char)q[1]) && a->int_value >= 1 && a->int_value <= 12 &&
        d.int_value >= 1 && d.int_value <= 31) {
        const char *r = tn_parse_number(q + 1, &y);

        pn_tb_word(b, tn_month_name((int)a->int_value));
        pn_num_ordinal(b, d.int_value);
        pn_tb_putc(b, ',');
        if (y.int_digits == 2)
            pn_num_year(b, 2000 + y.int_value);
        else
            pn_num_year(b, y.int_value);
        return r;
    }
    if (!a->frac && !d.frac && d.int_value >= 2 && d.int_value <= 16 && a->int_value < 1000) {
        pn_num_cardinal(b, a->int_value);
        pn_num_denominator(b, d.int_value, a->int_value != 1);
        return q;
    }
    tn_say_number(b, a);
    pn_tb_word(b, "over");
    tn_say_number(b, &d);
    return q;
}

static int is_dash(const char *p, size_t *len)
{
    if (*p == '-') {
        *len = 1;
        return 1;
    }
    if ((unsigned char)p[0] == 0xE2 && (unsigned char)p[1] == 0x80 && (unsigned char)p[2] == 0x93) {
        *len = 3; /* en dash */
        return 1;
    }
    return 0;
}

static const char *say_range_or_digits(pn_text_buf *b, const tn_number *a, const char *p, size_t dash)
{
    tn_number c, d;
    const char *q = tn_parse_number(p + dash, &c), *r;

    /* phone-style groups: 555-1234, 800-555-1234 */
    if (!a->grouped && !c.grouped && a->int_digits == 3 && (c.int_digits == 4 || c.int_digits == 3)) {
        size_t dash2;

        if (c.int_digits == 3 && is_dash(q, &dash2) && isdigit((unsigned char)q[dash2])) {
            r = tn_parse_number(q + dash2, &d);
            if (d.int_digits == 4) {
                pn_num_digits(b, a->int_start, 3);
                pn_tb_putc(b, ',');
                pn_num_digits(b, c.int_start, 3);
                pn_tb_putc(b, ',');
                pn_num_digits(b, d.int_start, 4);
                return r;
            }
        } else if (c.int_digits == 4) {
            pn_num_digits(b, a->int_start, 3);
            pn_tb_putc(b, ',');
            pn_num_digits(b, c.int_start, 4);
            return q;
        }
    }
    if (tn_is_year(a) && (tn_is_year(&c) || c.int_digits == 2)) {
        pn_num_year(b, a->int_value);
        pn_tb_word(b, "to");
        if (c.int_digits == 2)
            pn_num_year(b, a->int_value / 100 * 100 + c.int_value);
        else
            pn_num_year(b, c.int_value);
        return q;
    }
    tn_say_number(b, a);
    pn_tb_word(b, "to");
    tn_say_number(b, &c);
    return q;
}

/* Decades: "1990s" -> "nineteen nineties", "80s" -> "eighties". */
static void say_decade(pn_text_buf *b, const tn_number *n)
{
    if (n->int_digits == 4)
        pn_num_year(b, n->int_value);
    else
        pn_num_cardinal(b, n->int_value);
    if (b->len && b->s[b->len - 1] == 'y') {
        b->len--;
        pn_tb_puts(b, "ies");
    } else {
        pn_tb_putc(b, 's');
    }
}

static int ordinal_suffix(const tn_number *n, const char *p)
{
    unsigned last = (unsigned)(n->int_value % 10), tens = (unsigned)(n->int_value % 100 / 10);
    const char *want = "th";

    if (n->frac || isalpha((unsigned char)p[2]))
        return 0;
    if (tens != 1 && last == 1)
        want = "st";
    else if (tens != 1 && last == 2)
        want = "nd";
    else if (tens != 1 && last == 3)
        want = "rd";
    return strncasecmp(p, want, 2) == 0;
}

/* p is at a digit. Returns the position after everything consumed. */
static const char *say_number_token(pn_text_buf *b, const char *p)
{
    tn_number n;
    const char *q = tn_parse_number(p, &n), *s;
    size_t len;
    char which;

    if (*q == ':' && isdigit((unsigned char)q[1]) && isdigit((unsigned char)q[2]) &&
        !isdigit((unsigned char)q[3]) && !n.frac && n.int_value <= 24)
        return say_time(b, &n, q);
    if (isalpha((unsigned char)q[0]) && isalpha((unsigned char)q[1]) && ordinal_suffix(&n, q)) {
        pn_num_ordinal(b, n.int_value);
        return q + 2;
    }
    if (*q == 's' && !isalpha((unsigned char)q[1]) && !n.frac &&
        (n.int_digits == 4 || (n.int_digits == 2 && n.int_value % 10 == 0))) {
        say_decade(b, &n);
        return q + 1;
    }
    if (*q == '%') {
        tn_say_number(b, &n);
        pn_tb_word(b, "percent");
        return q + 1;
    }
    if (*q == '/' && isdigit((unsigned char)q[1]))
        return say_slash(b, &n, q);
    if (is_dash(q, &len) && isdigit((unsigned char)q[len]))
        return say_range_or_digits(b, &n, q, len);
    s = q;
    while (*s == ' ' && s - q < 1)
        s++;
    if ((len = am_pm(s, &which)) != 0) {
        pn_num_cardinal(b, n.int_value);
        say_am_pm(b, which);
        return s + len;
    }
    if ((len = tn_say_unit(b, &n, s)) != 0)
        return s + len;
    if (tn_is_year(&n))
        pn_num_year(b, n.int_value);
    else
        tn_say_number(b, &n);
    if (isalpha((unsigned char)*q))
        pn_tb_putc(b, ' ');
    return q;
}

/* ---- currency ---------------------------------------------------------------------------- */

static size_t currency_symbol(const char *p, int *kind)
{
    if (*p == '$') {
        *kind = 0;
        return 1;
    }
    if ((unsigned char)p[0] == 0xC2 && (unsigned char)p[1] == 0xA3) {
        *kind = 1; /* pound sign */
        return 2;
    }
    if ((unsigned char)p[0] == 0xE2 && (unsigned char)p[1] == 0x82 && (unsigned char)p[2] == 0xAC) {
        *kind = 2; /* euro sign */
        return 3;
    }
    return 0;
}

static const char *say_currency(pn_text_buf *b, const char *p, size_t sym_len, int kind)
{
    static const char *unit[3][2] = { { "dollar", "dollars" }, { "pound", "pounds" }, { "euro", "euros" } };
    static const char *sub[3][2] = { { "cent", "cents" }, { "penny", "pence" }, { "cent", "cents" } };
    static const struct { const char *word; const char *say; int glued; } magnitudes[] = {
        { " thousand", "thousand", 0 }, { " million", "million", 0 }, { " billion", "billion", 0 },
        { " trillion", "trillion", 0 }, { "K", "thousand", 1 }, { "k", "thousand", 1 },
        { "M", "million", 1 }, { "bn", "billion", 1 }, { "B", "billion", 1 },
    };
    tn_number n;
    const char *q = tn_parse_number(p + sym_len, &n);

    for (size_t i = 0; i < sizeof(magnitudes) / sizeof(magnitudes[0]); i++) {
        size_t len = strlen(magnitudes[i].word);

        if (strncmp(q, magnitudes[i].word, len) == 0 && !isalpha((unsigned char)q[len])) {
            tn_say_number(b, &n);
            pn_tb_word(b, magnitudes[i].say);
            pn_tb_word(b, unit[kind][1]);
            return q + len;
        }
    }
    if (n.frac && n.frac_digits == 2) {
        unsigned cents = (unsigned)(n.frac[0] - '0') * 10 + (unsigned)(n.frac[1] - '0');

        if (n.int_value || !cents) {
            pn_num_cardinal(b, n.int_value);
            pn_tb_word(b, unit[kind][n.int_value != 1]);
        }
        if (cents) {
            if (n.int_value)
                pn_tb_word(b, "and");
            pn_num_cardinal(b, cents);
            pn_tb_word(b, sub[kind][cents != 1]);
        }
        return q;
    }
    tn_say_number(b, &n);
    pn_tb_word(b, unit[kind][n.int_value != 1 || n.frac]);
    return q;
}

/* ---- symbols ------------------------------------------------------------------------------ */

static size_t match_symbol(const char *p, const char **say)
{
    static const struct { const char *sym; const char *say; } symbols[] = {
        { "&", "and" }, { "+", "plus" }, { "=", "equals" }, { "@", "at" },
        { "\xC2\xB0" "F", "degrees Fahrenheit" }, { "\xC2\xB0" "C", "degrees Celsius" },
        { "\xC2\xB0", "degrees" }, { "\xC3\x97", "times" }, { "%", "percent" },
    };

    for (size_t i = 0; i < sizeof(symbols) / sizeof(symbols[0]); i++) {
        size_t len = strlen(symbols[i].sym);

        if (strncmp(p, symbols[i].sym, len) == 0) {
            *say = symbols[i].say;
            return len;
        }
    }
    return 0;
}

/* ---- driver ------------------------------------------------------------------------------- */

char *pn_text_normalize(const char *text)
{
    pn_text_buf b = { 0 };
    const char *p = text;
    const char *say;
    int kind;

    pn_tb_puts(&b, "");
    while (*p) {
        unsigned char c = (unsigned char)*p;
        size_t len;

        if ((len = currency_symbol(p, &kind)) && isdigit((unsigned char)p[len])) {
            p = say_currency(&b, p, len, kind);
        } else if (c == '-' && isdigit((unsigned char)p[1]) &&
                   (p == text || p[-1] == ' ' || p[-1] == '(' || p[-1] == '\n')) {
            pn_tb_word(&b, "minus");
            p = say_number_token(&b, p + 1);
        } else if (c == '#' && isdigit((unsigned char)p[1])) {
            pn_tb_word(&b, "number");
            p = say_number_token(&b, p + 1);
        } else if (isdigit(c)) {
            p = say_number_token(&b, p);
        } else if (isalpha(c)) {
            p = tn_say_word(&b, text, p);
        } else if (c == ' ' || c == '\t') {
            if (b.len && b.s[b.len - 1] != ' ' && b.s[b.len - 1] != '\n')
                pn_tb_putc(&b, ' ');
            p++;
        } else if ((len = match_symbol(p, &say)) != 0 && (p[len] == ' ' || isdigit((unsigned char)p[len]) ||
                                                       isalpha((unsigned char)p[len]) || !p[len])) {
            pn_tb_word(&b, say);
            p += len;
            if (*p && *p != ' ')
                pn_tb_putc(&b, ' ');
        } else {
            pn_tb_putc(&b, *p++);
        }
    }
    while (b.len && b.s[b.len - 1] == ' ')
        b.s[--b.len] = 0;
    if (b.oom) {
        free(b.s);
        return NULL;
    }
    return b.s;
}
