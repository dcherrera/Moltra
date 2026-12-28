/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_parse.c
 * @brief  Port of the Qwen3-ASR reference output handling: detect_and_fix_repetitions (character runs, then
 *         repeated patterns, recursively) and parse_asr_output, on code points.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "qwen3_asr_parse.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_PATTERN 20

typedef struct {
    uint32_t *v;
    size_t n, cap;
} cps;

static int cps_push(cps *s, uint32_t c)
{
    if (s->n == s->cap) {
        size_t cap = s->cap ? s->cap * 2 : 64;
        uint32_t *g = realloc(s->v, cap * sizeof(*g));
        if (!g)
            return -1;
        s->v = g;
        s->cap = cap;
    }
    s->v[s->n++] = c;
    return 0;
}

static int cps_append(cps *s, const uint32_t *v, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (cps_push(s, v[i]) != 0)
            return -1;
    return 0;
}

static int decode_utf8(const char *in, cps *out)
{
    const unsigned char *p = (const unsigned char *)in;
    while (*p) {
        uint32_t c = *p;
        int extra = c < 0x80 ? 0 : (c & 0xe0) == 0xc0 ? 1 : (c & 0xf0) == 0xe0 ? 2 : (c & 0xf8) == 0xf0 ? 3 : -1;
        int ok = extra >= 0;
        if (extra > 0)
            c &= 0x3fu >> extra;
        for (int k = 1; ok && k <= extra; k++) {
            ok = (p[k] & 0xc0) == 0x80;
            c = (c << 6) | (p[k] & 0x3fu);
        }
        if (cps_push(out, ok ? c : 0xfffd) != 0)
            return -1;
        p += ok ? extra + 1 : 1;
    }
    return 0;
}

static char *encode_utf8(const uint32_t *v, size_t n)
{
    char *out = malloc(n * 4 + 1), *o = out;
    for (size_t i = 0; out && i < n; i++) {
        uint32_t c = v[i];
        if (c < 0x80) {
            *o++ = (char)c;
        } else if (c < 0x800) {
            *o++ = (char)(0xc0 | (c >> 6));
            *o++ = (char)(0x80 | (c & 0x3f));
        } else if (c < 0x10000) {
            *o++ = (char)(0xe0 | (c >> 12));
            *o++ = (char)(0x80 | ((c >> 6) & 0x3f));
            *o++ = (char)(0x80 | (c & 0x3f));
        } else {
            *o++ = (char)(0xf0 | (c >> 18));
            *o++ = (char)(0x80 | ((c >> 12) & 0x3f));
            *o++ = (char)(0x80 | ((c >> 6) & 0x3f));
            *o++ = (char)(0x80 | (c & 0x3f));
        }
    }
    if (out)
        *o = 0;
    return out;
}

/* fix_char_repeats: a run longer than thresh becomes one character. */
static int fix_char_repeats(const cps *s, int thresh, cps *out)
{
    for (size_t i = 0; i < s->n;) {
        size_t count = 1;
        while (i + count < s->n && s->v[i + count] == s->v[i])
            count++;
        if (cps_append(out, s->v + i, count > (size_t)thresh ? 1 : count) != 0)
            return -1;
        i += count;
    }
    return 0;
}

static int same(const uint32_t *a, const uint32_t *b, size_t k)
{
    return memcmp(a, b, k * sizeof(uint32_t)) == 0;
}

/* fix_pattern_repeats(s[0, n)): the first pattern repeated thresh+ times is kept once; recurse on the rest. */
static int fix_pattern_repeats(const uint32_t *s, size_t n, size_t thresh, cps *out)
{
    if (n < thresh * 2)
        return cps_append(out, s, n);
    size_t i = 0;
    while (i + thresh * 2 <= n) {
        for (size_t k = 1; k <= MAX_PATTERN && i + k * thresh <= n; k++) {
            size_t rep = 1;
            while (rep < thresh && same(s + i + rep * k, s + i, k))
                rep++;
            if (rep < thresh)
                continue;
            size_t end = i + thresh * k;
            while (end + k <= n && same(s + end, s + i, k))
                end += k;
            if (cps_append(out, s + i, k) != 0)
                return -1;
            return fix_pattern_repeats(s + end, n - end, thresh, out);
        }
        if (cps_push(out, s[i++]) != 0)
            return -1;
    }
    return cps_append(out, s + i, n - i);
}

char *pn_asr_fix_repetitions(const char *utf8, int threshold)
{
    cps in = { 0 }, runs = { 0 }, out = { 0 };
    char *result = NULL;
    if (threshold > 0 && decode_utf8(utf8, &in) == 0 && fix_char_repeats(&in, threshold, &runs) == 0 &&
        fix_pattern_repeats(runs.v, runs.n, (size_t)threshold, &out) == 0)
        result = encode_utf8(out.v, out.n);
    free(in.v);
    free(runs.v);
    free(out.v);
    return result;
}

/* Python str.isspace() for the characters model output can hold. */
static int is_space(unsigned char c)
{
    return c == ' ' || (c >= '\t' && c <= '\r') || (c >= 0x1c && c <= 0x1f);
}

/* A new copy of s[a, b) with ASCII whitespace stripped from both ends. */
static char *strip_copy(const char *a, const char *b)
{
    while (a < b && is_space((unsigned char)*a))
        a++;
    while (b > a && is_space((unsigned char)b[-1]))
        b--;
    char *out = malloc((size_t)(b - a) + 1);
    if (out) {
        memcpy(out, a, (size_t)(b - a));
        out[b - a] = 0;
    }
    return out;
}

static int starts_with_ci(const char *s, const char *prefix)
{
    for (; *prefix; s++, prefix++) {
        char c = *s >= 'A' && *s <= 'Z' ? (char)(*s + 32) : *s;
        if (c != *prefix)
            return 0;
    }
    return 1;
}

/* The language of the first "language X" line of meta[0, len): first letter upper, the rest lower. */
static void meta_language(const char *meta, size_t len, char *language, size_t cap)
{
    const char *p = meta, *end = meta + len;
    while (p < end) {
        const char *eol = p;
        while (eol < end && *eol != '\n' && *eol != '\r' && *eol != '\v' && *eol != '\f')
            eol++;
        char *line = strip_copy(p, eol);
        int done = line && line[0] && starts_with_ci(line, "language ");
        if (done) {
            char *val = strip_copy(line + 9, line + strlen(line));
            size_t n = 0;
            for (; val && val[n] && n + 1 < cap; n++)
                language[n] = n == 0 ? (val[n] >= 'a' && val[n] <= 'z' ? (char)(val[n] - 32) : val[n])
                                     : (val[n] >= 'A' && val[n] <= 'Z' ? (char)(val[n] + 32) : val[n]);
            language[n] = 0;
            free(val);
        }
        free(line);
        if (done)
            return;
        p = eol < end ? eol + 1 : end;
    }
}

static int contains_ci(const char *hay, size_t len, const char *needle)
{
    size_t m = strlen(needle);
    for (size_t i = 0; i + m <= len; i++)
        if (starts_with_ci(hay + i, needle))
            return 1;
    return 0;
}

char *pn_asr_parse_output(const char *raw, const char *forced_language, char *language, size_t language_cap,
                          int *no_speech)
{
    if (language_cap)
        language[0] = 0;
    *no_speech = 0;
    char *s = raw ? strip_copy(raw, raw + strlen(raw)) : NULL, *fixed = NULL, *text = NULL;
    if (!s || !s[0]) {
        *no_speech = s != NULL;
        return s;
    }
    if (!(fixed = pn_asr_fix_repetitions(s, PN_ASR_REPEAT_THRESHOLD)))
        goto out;
    if (forced_language) {
        snprintf(language, language_cap, "%s", forced_language);
        text = fixed;
        fixed = NULL;
        goto out;
    }
    const char *tag = strstr(fixed, "<asr_text>");
    if (!tag) {
        text = strip_copy(fixed, fixed + strlen(fixed));
        goto out;
    }
    text = strip_copy(tag + 10, tag + strlen(tag));
    if (contains_ci(fixed, (size_t)(tag - fixed), "language none"))
        *no_speech = text && !text[0];
    else
        meta_language(fixed, (size_t)(tag - fixed), language, language_cap);
out:
    free(s);
    free(fixed);
    return text;
}

size_t pn_asr_utf8_whole(const char *s, size_t n)
{
    size_t i = n;
    while (i > 0 && n - i < 4 && ((unsigned char)s[i - 1] & 0xC0) == 0x80)   /* back over continuation bytes */
        i--;
    if (i == 0)
        return n < 4 ? 0 : n;   /* continuation bytes only: wait for their lead, or pass 4+ on as malformed */
    unsigned char lead = (unsigned char)s[i - 1];
    size_t want = lead < 0x80 ? 1 : (lead & 0xE0) == 0xC0 ? 2 : (lead & 0xF0) == 0xE0 ? 3
                : (lead & 0xF8) == 0xF0 ? 4 : 1;
    return n - (i - 1) < want ? i - 1 : n;
}
