/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   g2p_nrl.c
 * @brief  Letter-to-sound rules for out-of-vocabulary words (the NRL table in
 *         g2p_nrl_rules.c): left-to-right rule matching as in the 1985 phoneme.c (with its
 *         left-context loop fixed to test every pattern symbol), then ARPAbet -> misaki symbols
 *         and one primary stress before the first full vowel (before the first vowel when all
 *         are schwas). Used when espeak-ng is not present; spelling is the last resort.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "g2p_internal.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

static int nrl_vowel(char c)
{
    return c == 'A' || c == 'E' || c == 'I' || c == 'O' || c == 'U';
}

static int nrl_consonant(char c)
{
    return isupper((unsigned char)c) && !nrl_vowel(c);
}

static int nrl_voiced(char c)
{
    return c && strchr("BDVGJLMNRWZ", c) != NULL;
}

static int nrl_front(char c)
{
    return c == 'E' || c == 'I' || c == 'Y';
}

/* pattern against the text ending at ctx (read right to left); the word has a ' ' pad before. */
static int left_match(const char *pat, const char *ctx)
{
    const char *t = ctx;

    for (const char *p = pat + strlen(pat); p-- > pat;) {
        if (isalpha((unsigned char)*p) || *p == '\'' || *p == ' ') {
            if (*p != *t)
                return 0;
            t--;
            continue;
        }
        switch (*p) {
        case '#':
            if (!nrl_vowel(*t))
                return 0;
            while (nrl_vowel(*--t))
                ;
            break;
        case ':':
            while (nrl_consonant(*t))
                t--;
            break;
        case '^':
            if (!nrl_consonant(*t--))
                return 0;
            break;
        case '.':
            if (!nrl_voiced(*t--))
                return 0;
            break;
        case '+':
            if (!nrl_front(*t--))
                return 0;
            break;
        default:
            return 0;
        }
    }
    return 1;
}

/* pattern against the text starting at ctx (left to right); the word has a ' ' pad after. */
static int right_match(const char *pat, const char *ctx)
{
    const char *t = ctx;

    for (const char *p = pat; *p; p++) {
        if (isalpha((unsigned char)*p) || *p == '\'' || *p == ' ') {
            if (*p != *t)
                return 0;
            t++;
            continue;
        }
        switch (*p) {
        case '#':
            if (!nrl_vowel(*t))
                return 0;
            while (nrl_vowel(*++t))
                ;
            break;
        case ':':
            while (nrl_consonant(*t))
                t++;
            break;
        case '^':
            if (!nrl_consonant(*t++))
                return 0;
            break;
        case '.':
            if (!nrl_voiced(*t++))
                return 0;
            break;
        case '+':
            if (!nrl_front(*t++))
                return 0;
            break;
        case '%': /* ER E ES ED ING ELY */
            if (*t == 'E') {
                t++;
                if (t[0] == 'L' && t[1] == 'Y')
                    t += 2;
                else if (*t == 'R' || *t == 'S' || *t == 'D')
                    t++;
            } else if (t[0] == 'I' && t[1] == 'N' && t[2] == 'G') {
                t += 3;
            } else {
                return 0;
            }
            break;
        default:
            return 0;
        }
    }
    return 1;
}

/* ARPAbet code -> misaki symbol; vowel 1 full, 2 schwa (stress goes elsewhere first). */
typedef struct {
    const char *code, *sym, *stressed;
    int vowel;
} nrl_phone;

static const nrl_phone phones[] = {
    { "IY", "i", NULL, 1 },       { "IH", "\xC9\xAA", NULL, 1 }, { "EY", "A", NULL, 1 },
    { "EH", "\xC9\x9B", NULL, 1 }, { "AE", "\xC3\xA6", NULL, 1 }, { "AA", "\xC9\x91", NULL, 1 },
    { "AO", "\xC9\x94", NULL, 1 }, { "OW", "O", NULL, 1 },        { "UH", "\xCA\x8A", NULL, 1 },
    { "UW", "u", NULL, 1 },        { "AH", "\xCA\x8C", NULL, 1 }, { "AY", "I", NULL, 1 },
    { "AW", "W", NULL, 1 },        { "OY", "Y", NULL, 1 },
    { "ER", "\xC9\x99\xC9\xB9", "\xC9\x9C\xC9\xB9", 1 },          { "AX", "\xC9\x99", NULL, 2 },
    { "TH", "\xCE\xB8", NULL, 0 }, { "DH", "\xC3\xB0", NULL, 0 }, { "SH", "\xCA\x83", NULL, 0 },
    { "ZH", "\xCA\x92", NULL, 0 }, { "HH", "h", NULL, 0 },        { "NG", "\xC5\x8B", NULL, 0 },
    { "CH", "\xCA\xA7", NULL, 0 }, { "WH", "w", NULL, 0 },        { "y", "j", NULL, 0 },
    { "r", "\xC9\xB9", NULL, 0 },  { "j", "\xCA\xA4", NULL, 0 },  { "g", "\xC9\xA1", NULL, 0 },
};

static const nrl_phone *phone_at(const char *s, size_t *len)
{
    for (size_t i = 0; i < sizeof(phones) / sizeof(phones[0]); i++) {
        size_t n = strlen(phones[i].code);
        if (strncmp(s, phones[i].code, n) == 0) {
            *len = n;
            return &phones[i];
        }
    }
    *len = 1;
    return NULL;
}

/* ARPAbet output string of a whole word -> misaki symbols with one primary stress. */
static char *to_misaki(const char *arpa)
{
    pn_text_buf b = { 0 };
    const char *p;
    const char *stress_at = NULL;
    size_t n;

    for (p = arpa; *p; p += n) { /* the stressed vowel: first full, else first schwa */
        const nrl_phone *ph = phone_at(p, &n);
        if (ph && ph->vowel == 1) {
            stress_at = p;
            break;
        }
        if (ph && ph->vowel == 2 && !stress_at)
            stress_at = p;
    }
    pn_tb_puts(&b, "");
    for (p = arpa; *p; p += n) {
        const nrl_phone *ph = phone_at(p, &n);
        if (p == stress_at)
            pn_tb_puts(&b, "\xCB\x88");
        if (ph)
            pn_tb_puts(&b, p == stress_at && ph->stressed ? ph->stressed : ph->sym);
        else if (islower((unsigned char)*p))
            pn_tb_putc(&b, *p);
    }
    return b.s;
}

char *g2p_nrl_word(const char *word)
{
    size_t len = strlen(word);
    char *w = malloc(len + 3);
    pn_text_buf arpa = { 0 };
    size_t k = 0;
    char *ps;

    if (!w)
        return NULL;
    w[k++] = ' ';
    for (const char *p = word; *p; p++)
        if (isalpha((unsigned char)*p) || *p == '\'')
            w[k++] = (char)toupper((unsigned char)*p);
    w[k++] = ' ';
    w[k] = 0;
    if (k == 2) {
        free(w);
        return NULL;
    }
    pn_tb_puts(&arpa, "");
    for (size_t i = 1; i + 1 < k;) {
        int type = isupper((unsigned char)w[i]) ? w[i] - 'A' + 1 : 0;
        const g2p_nrl_rule *r = g2p_nrl_rules[type];
        size_t mlen = 0;

        for (; r->match; r++) {
            mlen = strlen(r->match);
            if (strncmp(w + i, r->match, mlen) == 0 && left_match(r->left, w + i - 1) &&
                right_match(r->right, w + i + mlen))
                break;
        }
        if (!r->match || mlen == 0) { /* no rule (cannot happen with the catch-alls): skip it */
            i++;
            continue;
        }
        if (strcmp(r->out, " ") != 0)
            pn_tb_puts(&arpa, r->out);
        i += mlen;
    }
    free(w);
    ps = arpa.len ? to_misaki(arpa.s) : NULL;
    free(arpa.s);
    return ps;
}
