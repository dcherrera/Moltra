/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   sentences.c
 * @brief  Implementation of the sentence splitter: one pass, a candidate end at each
 *         terminator run, accepted when what follows starts a sentence and the word before a
 *         period is not a title, an initial or a dotted acronym.
 *
 * @status None
 * @issues - "etc." and dotted acronyms before a capital are ambiguous: "etc." splits, acronyms
 *           do not (a missed split only merges two sentences into one chunk).
 * @todo   None
 */
#include "sentences.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

static const char *NO_SPLIT_AFTER[] = {
    "Mr", "Mrs", "Ms", "Dr", "Prof", "St", "Gen", "Capt", "Lt", "Col", "Sgt", "Rev", "Hon", "Mt",
    "Fr", "No", "vs", "Fig", "Vol", "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug", "Sep", "Sept",
    "Oct", "Nov", "Dec", "approx", "Jr", "Sr", "Inc", "Ltd", "Co", "Ave", "Blvd", "Rd",
};

static int is_space(char c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

/* Length of a closing quote / bracket at p (ASCII or the UTF-8 right quotes, guillemet). */
static size_t closer(const char *p)
{
    const unsigned char *u = (const unsigned char *)p;

    if (*p == '"' || *p == '\'' || *p == ')' || *p == ']')
        return 1;
    if (u[0] == 0xE2 && u[1] == 0x80 && (u[2] == 0x9D || u[2] == 0x99))
        return 3;
    if (u[0] == 0xC2 && u[1] == 0xBB)
        return 2;
    return 0;
}

static size_t terminator(const char *p)
{
    const unsigned char *u = (const unsigned char *)p;

    if (*p == '.' || *p == '!' || *p == '?')
        return 1;
    if (u[0] == 0xE2 && u[1] == 0x80 && u[2] == 0xA6)
        return 3; /* ellipsis */
    return 0;
}

/* The next text after whitespace starts a sentence: capital, digit, opening quote, or end. */
static int starts_sentence(const char *q)
{
    const unsigned char *u = (const unsigned char *)q;

    if (!*q)
        return 1;
    if (isupper(u[0]) || isdigit(u[0]) || *q == '"' || *q == '\'' || *q == '(' || *q == '[')
        return 1;
    return u[0] == 0xE2 && u[1] == 0x80 && (u[2] == 0x9C || u[2] == 0x98); /* left quotes */
}

/* Is the word ending right before the period at `dot` one we never split after? */
static int no_split_word(const char *text, const char *dot)
{
    const char *s = dot;
    size_t n;

    while (s > text && isalpha((unsigned char)s[-1]))
        s--;
    n = (size_t)(dot - s);
    if (n == 1 && isupper((unsigned char)s[0]))
        return 1; /* initial: "J. Smith" */
    if (s > text + 1 && s[-1] == '.' && isalpha((unsigned char)s[-2]) && n == 1)
        return 1; /* dotted acronym: "U.S." */
    for (size_t i = 0; i < sizeof(NO_SPLIT_AFTER) / sizeof(NO_SPLIT_AFTER[0]); i++)
        if (strlen(NO_SPLIT_AFTER[i]) == n && strncmp(s, NO_SPLIT_AFTER[i], n) == 0)
            return 1;
    return 0;
}

static int push(pn_sentence **out, size_t *count, size_t *cap, const char *text, size_t start,
                size_t end, int paragraph)
{
    while (start < end && is_space(text[start]))
        start++;
    while (end > start && is_space(text[end - 1]))
        end--;
    if (start == end)
        return 0;
    if (*count == *cap) {
        size_t grown_cap = *cap ? *cap * 2 : 16;
        pn_sentence *grown = realloc(*out, sizeof(pn_sentence) * grown_cap);

        if (!grown)
            return -1;
        *out = grown;
        *cap = grown_cap;
    }
    (*out)[*count].start = start;
    (*out)[*count].end = end;
    (*out)[*count].paragraph = paragraph;
    (*count)++;
    return 0;
}

/* A blank line starts at p (newline, optional spaces, newline). Returns its length or 0. */
static size_t blank_line(const char *p)
{
    const char *q = p;

    if (*q != '\n')
        return 0;
    q++;
    while (*q == ' ' || *q == '\t' || *q == '\r')
        q++;
    if (*q != '\n')
        return 0;
    while (is_space(*q))
        q++;
    return (size_t)(q - p);
}

long pn_split_sentences(const char *text, pn_sentence **out)
{
    size_t count = 0, cap = 0, start = 0, i = 0, len;
    int paragraph = 0;

    *out = NULL;
    while (text[i]) {
        if ((len = blank_line(text + i)) != 0) {
            if (push(out, &count, &cap, text, start, i, paragraph) != 0)
                goto oom;
            if (count && (*out)[count - 1].paragraph == paragraph)
                paragraph++;
            i += len;
            start = i;
            continue;
        }
        if ((len = terminator(text + i)) != 0) {
            size_t j = i, dot = i;

            while ((len = terminator(text + j)) != 0)
                j += len;
            while ((len = closer(text + j)) != 0)
                j += len;
            if ((text[j] == 0 || is_space(text[j]))) {
                size_t k = j;

                while (text[k] == ' ' || text[k] == '\t')
                    k++;
                if (starts_sentence(text + k) || text[k] == '\n') {
                    if (!(text[dot] == '.' && j == dot + 1 && no_split_word(text, text + dot))) {
                        if (push(out, &count, &cap, text, start, j, paragraph) != 0)
                            goto oom;
                        start = j;
                    }
                }
            }
            i = j;
            continue;
        }
        i++;
    }
    if (push(out, &count, &cap, text, start, i, paragraph) != 0)
        goto oom;
    return (long)count;
oom:
    free(*out);
    *out = NULL;
    return -1;
}
