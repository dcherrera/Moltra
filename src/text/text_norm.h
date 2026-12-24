/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   text_norm.h
 * @brief  English text normalisation for speech: numbers, currency, percents, times, dates,
 *         ordinals, years and decades, ranges, fractions, units, phone-style digit groups,
 *         common abbreviations and titles, roman numerals after names and section words,
 *         and symbols, all turned into words. US English in v1.
 *
 * Punctuation that carries prosody (. , ! ? ; : quotes) is kept; an abbreviation's period is
 * dropped unless it also ends the sentence. Text that is not recognised passes through
 * unchanged (UTF-8 bytes are copied as they are).
 *
 * @status None
 * @issues - Heteronym-like readings ("St." Saint / Street, "Dr." Doctor / Drive) are decided
 *           by capitalisation of the neighbour words only.
 * @todo   None
 */
#ifndef PN_TEXT_NORM_H
#define PN_TEXT_NORM_H

/** Normalised copy of text (malloc'd, NUL-terminated), or NULL on allocation failure. */
char *pn_text_normalize(const char *text);

#endif /* PN_TEXT_NORM_H */
