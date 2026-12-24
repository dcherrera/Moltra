/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_text_sentences.c
 * @brief  Sentence splitter cases: abbreviations and titles, initials, decimals, quotes after the
 *         stop, ellipses, ?! runs, paragraphs at blank lines, lowercase continuations.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "../src/text/sentences.h"

#include <stdlib.h>
#include <string.h>

#include "audio_check.h"

/* Expected sentences joined with " | ", paragraph breaks as " || ". */
static const struct { const char *in, *want; } CASES[] = {
    { "Hello there. How are you?", "Hello there. | How are you?" },
    { "Mr. Smith went to Washington. He stayed.", "Mr. Smith went to Washington. | He stayed." },
    { "Dr. J. R. Jones arrived.", "Dr. J. R. Jones arrived." },
    { "Pi is 3.14159. It is irrational.", "Pi is 3.14159. | It is irrational." },
    { "He said \"Stop.\" Then he left.", "He said \"Stop.\" | Then he left." },
    { "Wait... What was that?", "Wait... | What was that?" },
    { "Well... it was late.", "Well... it was late." },
    { "Really?! Yes.", "Really?! | Yes." },
    { "First paragraph. Still first.\n\nSecond paragraph.", "First paragraph. | Still first. || Second paragraph." },
    { "e.g. this is fine. Next.", "e.g. this is fine. | Next." },
    { "She lives in the U.S. now.", "She lives in the U.S. now." },
    { "Line one\n\n\n  \nLine two", "Line one || Line two" },
    { "No stop at the end", "No stop at the end" },
    { "Ends with quote.\" Next one.", "Ends with quote.\" | Next one." },
    { "It costs $5. 10 people came.", "It costs $5. | 10 people came." },
    { "Chapter 1.\nIt begins.", "Chapter 1. | It begins." },
    { "  \n  ", "" },
};

static void join(const char *text, pn_sentence *s, long n, char *out, size_t cap)
{
    size_t len = 0;

    out[0] = 0;
    for (long i = 0; i < n; i++) {
        const char *sep = i == 0 ? "" : (s[i].paragraph != s[i - 1].paragraph ? " || " : " | ");
        len += (size_t)snprintf(out + len, cap - len, "%s%.*s", sep, (int)(s[i].end - s[i].start),
                                text + s[i].start);
    }
}

int main(void)
{
    char got[512];

    for (size_t i = 0; i < sizeof(CASES) / sizeof(CASES[0]); i++) {
        pn_sentence *s = NULL;
        long n = pn_split_sentences(CASES[i].in, &s);

        join(CASES[i].in, s, n, got, sizeof(got));
        CHECK(n >= 0 && strcmp(got, CASES[i].want) == 0, "\"%s\" -> \"%s\" (want \"%s\")", CASES[i].in,
              got, CASES[i].want);
        free(s);
    }
    {
        pn_sentence *s = NULL;
        const char *t = "A. B.\n\nC.";
        long n = pn_split_sentences("One.\n\nTwo. Three.", &s);
        CHECK(n == 3 && s[0].paragraph == 0 && s[1].paragraph == 1 && s[2].paragraph == 1, "paragraph ids");
        free(s);
        (void)t;
    }
    return check_report("test_text_sentences");
}
