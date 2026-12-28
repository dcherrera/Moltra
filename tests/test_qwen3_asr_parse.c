/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_qwen3_asr_parse.c
 * @brief  Qwen3-ASR output handling: the tagged / "language None" / untagged / forced-language parse, the
 *         repetition fix (character runs, patterns, recursion, code points not bytes), and the whole-UTF-8 prefix
 *         a streamed delta stops at.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/models/qwen3_asr_parse.h"

static int failures;

static void check_parse(const char *raw, const char *forced, const char *want_text, const char *want_lang,
                        int want_no_speech)
{
    char lang[32];
    int no_speech = -1;
    char *text = pn_asr_parse_output(raw, forced, lang, sizeof(lang), &no_speech);
    if (!text || strcmp(text, want_text) != 0 || strcmp(lang, want_lang) != 0 || no_speech != want_no_speech) {
        fprintf(stderr, "FAIL parse(\"%s\") = (\"%s\", \"%s\", %d), want (\"%s\", \"%s\", %d)\n", raw,
                text ? text : "(null)", lang, no_speech, want_text, want_lang, want_no_speech);
        failures++;
    }
    free(text);
}

/* pn_asr_utf8_whole(s, n) == want */
static void check_whole(const char *s, size_t n, size_t want)
{
    size_t got = pn_asr_utf8_whole(s, n);
    if (got != want) {
        fprintf(stderr, "FAIL utf8_whole(%zu bytes) = %zu, want %zu\n", n, got, want);
        failures++;
    }
}

static char *repeat(const char *unit, int times, const char *tail)
{
    size_t n = strlen(unit) * (size_t)times + strlen(tail) + 1;
    char *s = malloc(n);
    s[0] = 0;
    for (int i = 0; i < times; i++)
        strcat(s, unit);
    strcat(s, tail);
    return s;
}

static void check_fix(const char *unit, int times, const char *prefix_tail, const char *want)
{
    char *in = repeat(unit, times, prefix_tail), *got = pn_asr_fix_repetitions(in, 20);
    if (!got || strcmp(got, want) != 0) {
        fprintf(stderr, "FAIL fix(\"%s\" x %d + \"%s\") = \"%s\", want \"%s\"\n", unit, times, prefix_tail,
                got ? got : "(null)", want);
        failures++;
    }
    free(in);
    free(got);
}

int main(void)
{
    check_parse("language English<asr_text>Hello world.", NULL, "Hello world.", "English", 0);
    check_parse("  language None<asr_text>  ", NULL, "", "", 1);
    check_parse("language none<asr_text>stray", NULL, "stray", "", 0);
    check_parse("  plain text \n", NULL, "plain text", "", 0);
    check_parse("language cHINese\n<asr_text>\xe4\xbd\xa0\xe5\xa5\xbd", NULL, "\xe4\xbd\xa0\xe5\xa5\xbd", "Chinese", 0);
    check_parse("Hello there", "English", "Hello there", "English", 0);
    check_parse("", NULL, "", "", 1);
    check_fix("a", 25, "b", "ab");
    check_fix("a", 20, "b", "aaaaaaaaaaaaaaaaaaaab");   /* 21 characters: under 2 x threshold, unchanged */
    check_fix("a", 19, "b", "aaaaaaaaaaaaaaaaaaab");
    check_fix("ha", 25, "", "ha");
    check_fix("ha", 20, "", "ha");   /* exactly 2 x threshold characters */
    check_fix("ab", 20, "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd", "abcd");   /* the rest is fixed too */
    check_fix("ab", 19, "c", "abababababababababababababababababababc");
    check_fix("\xc3\xa9", 21, "", "\xc3\xa9");
    char *mixed = pn_asr_fix_repetitions("xyabababababababababababababababababababababz", 20);
    if (!mixed || strcmp(mixed, "xyabz") != 0) {
        fprintf(stderr, "FAIL fix(xy + ab x 21 + z) = \"%s\"\n", mixed ? mixed : "(null)");
        failures++;
    }
    free(mixed);
    check_whole("ab", 2, 2);
    check_whole("ab\xc3", 3, 2);          /* \xc3\xa4 = ä, its second byte not decoded yet */
    check_whole("ab\xc3\xa4", 4, 4);
    check_whole("\xe4\xbd", 2, 0);        /* half of a 3-byte character */
    check_whole("\xe4\xbd\xa0", 3, 3);
    check_whole("x\xf0\x9f\x98", 4, 1);   /* 3 of a 4-byte character */
    check_whole("\xf0\x9f\x98\x80", 4, 4);
    check_whole("", 0, 0);
    if (failures) {
        fprintf(stderr, "test_qwen3_asr_parse: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_qwen3_asr_parse: ok\n");
    return 0;
}
