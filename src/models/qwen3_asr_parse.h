/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_parse.h
 * @brief  Qwen3-ASR output text: the reference repetition fix (detect_and_fix_repetitions, threshold 20) and
 *         the parse of "language X<asr_text>text" / "language None<asr_text>" / untagged output into
 *         (language, text). Code-point exact like the reference (which works on Python str).
 *         Self-contained (libc only) so reference tools can compile it alone.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN3_ASR_PARSE_H
#define PN_QWEN3_ASR_PARSE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PN_ASR_REPEAT_THRESHOLD 20

/**
 * detect_and_fix_repetitions(text, threshold): a run of more than `threshold` equal characters becomes one;
 * then the first pattern (1-20 characters) repeated `threshold`+ times in a row is kept once (recursively on
 * the rest). Returns a new UTF-8 string (caller frees), or NULL on allocation failure.
 */
char *pn_asr_fix_repetitions(const char *utf8, int threshold);

/**
 * parse_asr_output(raw): strip, repetition fix, split at "<asr_text>". `language` gets the canonical language
 * name ("" when none / "language None"); `*no_speech` = 1 for "language None" with empty text. `forced_language`
 * (may be NULL) means the output is plain text. Returns the text (new string, caller frees) or NULL.
 */
char *pn_asr_parse_output(const char *raw, const char *forced_language, char *language, size_t language_cap,
                          int *no_speech);

/** The length of the longest prefix of s[0..n) that ends on a whole UTF-8 character (a streamed delta stops there
 * while a character is still split across tokens). */
size_t pn_asr_utf8_whole(const char *s, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* PN_QWEN3_ASR_PARSE_H */
