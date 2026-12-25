/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   g2p_internal.h
 * @brief  Shared state of the English G2P: the gold / silver lexicons (sorted word and
 *         pronunciation arrays copied from the model file), the token context that flows
 *         right to left, the lexicon functions (g2p_lex.c), phoneme-string helpers and the
 *         out-of-vocabulary fallbacks (g2p_fallback.c).
 *
 * Phoneme strings are UTF-8. A "stress" argument is a double where G2P_NO_STRESS means none, matching
 * the reference's None / -2 / -1 / -0.5 / 0 / 0.5 / 1 / 2 cases.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_TEXT_G2P_INTERNAL_H
#define PN_TEXT_G2P_INTERNAL_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "g2p_en.h"
#include "text_buf.h"

typedef struct {
    const char *word, *pron;  /* NUL-terminated, in blob */
} g2p_entry;

typedef struct {
    char *blob;
    g2p_entry *e;
    size_t n;
} g2p_dict;

typedef struct {
    int future_vowel;   /* -1 none (end / punctuation), 0 consonant, 1 vowel */
    int future_to;
} g2p_ctx;

struct pn_g2p {
    int british;
    g2p_dict gold, silver;
    pn_g2p_fallback fallback;
    void *espeak;        /* dlopen handle, or NULL */
};

#define G2P_NO_STRESS (-1000.0)  /* "None": not NAN, which -ffast-math may assume away */
#define G2P_IS_NO_STRESS(s) ((s) <= -999.0)

/* lexicon (g2p_lex.c) */
const g2p_entry *g2p_dict_find(const g2p_dict *d, const char *word);
/** Pronunciation of word or NULL (rating 4 gold, 3 silver in *rating). tag is NULL (no POS
 *  tagger) or a word class the special cases set ("DT", "VBD"). Result is malloc'd. */
char *g2p_lookup(pn_g2p *g, const char *word, const char *tag, double stress, const g2p_ctx *ctx, int *rating);
char *g2p_get_word(pn_g2p *g, const char *word, const char *tag, double stress, const g2p_ctx *ctx, int *rating);
/** The token as the reference Lexicon.__call__ sees it (case stress, numbers spelled). */
char *g2p_lexicon_token(pn_g2p *g, const char *word, const char *tag, const g2p_ctx *ctx, int *rating);
char *g2p_apply_stress(const char *ps, double stress);
char *g2p_spell_letters(pn_g2p *g, const char *word);  /* get_NNP */

/* phoneme helpers */
int g2p_is_vowel(uint32_t cp);
int g2p_is_consonant(uint32_t cp);
size_t g2p_utf8_next(const char *s, uint32_t *cp);
/** Last code point of s (0 if empty) and, optionally, the one before. */
uint32_t g2p_last_cp(const char *s, uint32_t *before);
char *g2p_concat(const char *a, const char *b);

/* fallbacks (g2p_fallback.c): phonemes for an out-of-vocabulary word, or NULL */
char *g2p_fallback_word(pn_g2p *g, const char *word);

/* letter-to-sound rules (g2p_nrl.c over g2p_nrl_rules.c) */
typedef struct {
    const char *left, *match, *right, *out;  /* contexts, letters, ARPAbet-style output */
} g2p_nrl_rule;
extern const g2p_nrl_rule *const g2p_nrl_rules[27];
/** Misaki phonemes for a word by the NRL rules, one primary stress; NULL if no letters. */
char *g2p_nrl_word(const char *word);
int g2p_espeak_open(pn_g2p *g);
void g2p_espeak_close(pn_g2p *g);

#endif /* PN_TEXT_G2P_INTERNAL_H */
