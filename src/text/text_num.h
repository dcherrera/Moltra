/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   text_num.h
 * @brief  English number words (US style, no "and"): cardinals up to the quintillions,
 *         ordinals, years, digit strings, decimals.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_TEXT_NUM_H
#define PN_TEXT_NUM_H

#include <stdint.h>

#include "text_buf.h"

/** 1234 -> "one thousand two hundred thirty-four". */
void pn_num_cardinal(pn_text_buf *b, uint64_t n);
/** 21 -> "twenty-first". */
void pn_num_ordinal(pn_text_buf *b, uint64_t n);
/** 1984 -> "nineteen eighty-four", 1905 -> "nineteen oh five", 2000 -> "two thousand",
 *  2007 -> "two thousand seven", 1900 -> "nineteen hundred", 2024 -> "twenty twenty-four". */
void pn_num_year(pn_text_buf *b, uint64_t n);
/** "0451" -> "zero four five one". */
void pn_num_digits(pn_text_buf *b, const char *digits, int count);
/** Plural ordinal for a fraction's denominator: 3 -> "thirds", 2 -> "halves", 4 -> "quarters". */
void pn_num_denominator(pn_text_buf *b, uint64_t n, int plural);

#endif /* PN_TEXT_NUM_H */
