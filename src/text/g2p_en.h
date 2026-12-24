/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   g2p_en.h
 * @brief  English grapheme-to-phoneme for Kokoro: text (already normalised by text_norm) ->
 *         misaki phoneme symbols. Behaviour follows misaki's en.G2P (gold then silver
 *         lexicon, POS-table entries, -s / -ed / -ing morphology, stress rules, letter
 *         spelling, the "a / an / the / to / in / used / I" hand rules by the next word) with
 *         no POS tagger: a POS-table entry takes its DEFAULT reading. Words the lexicons and
 *         morphology cannot read go to the fallback chain (espeak-ng when its library is
 *         present, then letter-to-sound rules, then spelling) and are counted.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_TEXT_G2P_EN_H
#define PN_TEXT_G2P_EN_H

#include <stddef.h>

typedef enum {
    PN_G2P_FALLBACK_AUTO = 0,  /* espeak-ng if loadable, else rules, else spell */
    PN_G2P_FALLBACK_RULES,     /* letter-to-sound rules, then spell */
    PN_G2P_FALLBACK_SPELL,     /* spell letters */
    PN_G2P_FALLBACK_NONE       /* drop the word (counted) */
} pn_g2p_fallback;

typedef struct pn_g2p pn_g2p;

typedef struct {
    int words;        /* word tokens read */
    int oov_words;    /* words the lexicons + morphology could not read */
    int espeak_words; /* of those, read by espeak-ng */
} pn_g2p_stats;

/** Lexicons from a kokoro GGUF (g2p.us_* or g2p.gb_* arrays). NULL with a reason. */
pn_g2p *pn_g2p_load(const char *gguf_path, int british, pn_g2p_fallback fallback, char *err, size_t err_cap);
void pn_g2p_free(pn_g2p *g);

/** Phonemes of one sentence (malloc'd UTF-8), punctuation kept as Kokoro's symbols.
 *  stats may be NULL; counts are added to it. */
char *pn_g2p_phonemize(pn_g2p *g, const char *text, pn_g2p_stats *stats);

#endif /* PN_TEXT_G2P_EN_H */
