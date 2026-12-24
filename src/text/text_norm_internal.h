/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   text_norm_internal.h
 * @brief  Shared pieces of the normaliser: the parsed number token and the word-level rules
 *         (text_norm_words.c) the scanner in text_norm.c calls.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_TEXT_NORM_INTERNAL_H
#define PN_TEXT_NORM_INTERNAL_H

#include <stdint.h>

#include "text_buf.h"

typedef struct {
    const char *int_start, *frac, *end;
    uint64_t int_value;
    int int_digits, frac_digits;
    int grouped;    /* had thousands separators */
    int overflow;   /* more than 18 integer digits: read digit by digit */
} tn_number;

const char *tn_parse_number(const char *p, tn_number *n);
int tn_is_year(const tn_number *n);
void tn_say_number(pn_text_buf *b, const tn_number *n);

/** "January" .. "December" for 1..12. */
const char *tn_month_name(int month);
/** If s starts with a unit (km, kg, mph ...), say number + unit and return the unit's length. */
size_t tn_say_unit(pn_text_buf *b, const tn_number *n, const char *s);
/** Say the word at p (abbreviation, month date, roman numeral or plain); returns its end. */
const char *tn_say_word(pn_text_buf *b, const char *text, const char *p);

#endif /* PN_TEXT_NORM_INTERNAL_H */
