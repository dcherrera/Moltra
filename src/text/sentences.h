/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   sentences.h
 * @brief  Sentence and paragraph splitter for narration: paragraphs at blank lines, sentences
 *         at . ! ? and the ellipsis (with trailing closing quotes / brackets) when the next text
 *         starts a new sentence; not after titles, initials, dotted acronyms or inside numbers.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_TEXT_SENTENCES_H
#define PN_TEXT_SENTENCES_H

#include <stddef.h>

typedef struct {
    size_t start, end;  /* byte span in the text, whitespace trimmed */
    int paragraph;      /* 0-based paragraph index */
} pn_sentence;

/** Split text; *out is malloc'd (free it). Returns the sentence count, or -1 on no memory. */
long pn_split_sentences(const char *text, pn_sentence **out);

#endif /* PN_TEXT_SENTENCES_H */
