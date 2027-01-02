/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   g2p_en.c
 * @brief  English G2P driver following misaki's en.G2P: tokens (words, punctuation, sub-tokens
 *         of hyphenated / camel-case words), read right to left so each word sees whether the
 *         next word starts with a vowel, a consonant or nothing; sub-token groups try the
 *         longest lexicon match first; resolve_tokens' stress demotion; the ɾ -> T, ʔ -> t
 *         mapping of the v1.0 symbol set.
 *
 * Without a POS tagger the hand rules get their tags from the words: "a" / "A" before a word
 * is an article, "I" a pronoun, "in" a preposition, "used" before "to" a past tense.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "g2p_internal.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "../formats/gguf.h"
#include "../formats/gguf_ingot.h"
#include "../models/gguf_strings.h"

#define G2P_MAX_TOKENS 2048
#define G2P_MAX_SUB 32

typedef struct {
    char text[256];
    char *ps;          /* phonemes (malloc'd) or NULL */
    int whitespace;    /* a space follows */
    int punct;         /* 1 punctuation, 2 punctuation opening a word */
    int prespace;
    int group;         /* index of its sub-token group, -1 alone */
} g2p_tok;

/* ---- loading ------------------------------------------------------------------------------- */

static int load_dict(pn_gguf_file *f, const char *name, g2p_dict *d, char *err, size_t cap)
{
    char kw[96], kp[96];
    pn_gguf_arr *words, *prons;
    pn_gguf_str_cursor cw, cp;
    size_t total = 0, pos = 0;

    snprintf(kw, sizeof(kw), "g2p.%s.words", name);
    snprintf(kp, sizeof(kp), "g2p.%s.prons", name);
    words = pn_gguf_get_arr(f, kw);
    prons = pn_gguf_get_arr(f, kp);
    if (!words || !prons || words->n != prons->n)
        return snprintf(err, cap, "model file has no %s lexicon", name), -1;
    cw = pn_gguf_str_begin(words);
    cp = pn_gguf_str_begin(prons);
    for (uint64_t i = 0; i < words->n; i++) {
        const char *s;
        size_t lw, lp;
        if (!pn_gguf_str_next(&cw, &s, &lw) || !pn_gguf_str_next(&cp, &s, &lp))
            return snprintf(err, cap, "model file's %s lexicon is not two string arrays", name), -1;
        total += lw + 1 + lp + 1;
    }
    d->blob = malloc(total);
    d->e = malloc(sizeof(g2p_entry) * words->n);
    if (!d->blob || !d->e)
        return snprintf(err, cap, "out of memory"), -1;
    cw = pn_gguf_str_begin(words);
    cp = pn_gguf_str_begin(prons);
    for (uint64_t i = 0; i < words->n; i++) {
        const char *s = NULL;
        size_t len = 0;

        pn_gguf_str_next(&cw, &s, &len);   /* both arrays were walked above: every call returns one */
        memcpy(d->blob + pos, s, len);
        d->blob[pos + len] = 0;
        d->e[i].word = d->blob + pos;
        pos += len + 1;
        pn_gguf_str_next(&cp, &s, &len);
        memcpy(d->blob + pos, s, len);
        d->blob[pos + len] = 0;
        d->e[i].pron = d->blob + pos;
        pos += len + 1;
    }
    d->n = (size_t)words->n;
    return 0;
}

pn_g2p *pn_g2p_load(const char *path, int british, pn_g2p_fallback fallback, char *err, size_t cap)
{
    pn_g2p *g = calloc(1, sizeof(*g));
    pn_gguf_file *f = pn_gguf_open_any(path);

    if (!g || !f) {
        snprintf(err, cap, !g ? "out of memory" : "cannot open %s", path);
        goto fail;
    }
    if (pn_gguf_is_coded(f) && pn_gguf_acquire(f, NULL, NULL, 1) != 0) {
        snprintf(err, cap, "cannot decode %s", path);
        goto fail;
    }
    g->british = british;
    g->fallback = fallback;
    if (load_dict(f, british ? "gb_gold" : "us_gold", &g->gold, err, cap) != 0 ||
        load_dict(f, british ? "gb_silver" : "us_silver", &g->silver, err, cap) != 0)
        goto fail;
    pn_gguf_close(f);
    if (fallback == PN_G2P_FALLBACK_AUTO)
        g2p_espeak_open(g);
    return g;
fail:
    if (f)
        pn_gguf_close(f);
    pn_g2p_free(g);
    return NULL;
}

void pn_g2p_free(pn_g2p *g)
{
    if (!g)
        return;
    g2p_espeak_close(g);
    free(g->gold.blob);
    free(g->gold.e);
    free(g->silver.blob);
    free(g->silver.e);
    free(g);
}

/* ---- tokens -------------------------------------------------------------------------------- */

/* Kokoro punctuation symbols (misaki PUNCTS) and the ones that end a vowel context. */
static int is_punct_symbol(const char *s, size_t n)
{
    static const char *p[] = { ";", ":", ",", ".", "!", "?", "\xE2\x80\x94", "\xE2\x80\xA6", "\"",
                               "\xE2\x80\x9C", "\xE2\x80\x9D", "(", ")" };
    for (size_t i = 0; i < sizeof(p) / sizeof(p[0]); i++)
        if (strlen(p[i]) == n && memcmp(s, p[i], n) == 0)
            return 1;
    return 0;
}

static size_t punct_len(const char *s)
{
    const unsigned char *u = (const unsigned char *)s;

    if (strchr(";:,.!?\"()[]'", *s) && *s)
        return 1;
    if (u[0] == 0xE2 && u[1] == 0x80 && (u[2] == 0x94 || u[2] == 0xA6 || u[2] == 0x9C || u[2] == 0x9D ||
                                         u[2] == 0x98 || u[2] == 0x99 || u[2] == 0x93))
        return 3;
    return 0;
}

static int add_tok(g2p_tok *t, int *n, const char *s, size_t len, int punct, int group)
{
    if (*n >= G2P_MAX_TOKENS || len == 0)
        return -1;
    memset(&t[*n], 0, sizeof(g2p_tok));
    snprintf(t[*n].text, sizeof(t[*n].text), "%.*s", (int)(len < 255 ? len : 255), s);
    t[*n].punct = punct;
    t[*n].group = group;
    (*n)++;
    return 0;
}

static int cls(char c)
{
    if (isdigit((unsigned char)c))
        return 1;
    if (c == '-' || c == '_')
        return 2;
    if (isalpha((unsigned char)c) || (unsigned char)c >= 0x80 || c == '\'')
        return 0;
    return 3;
}

/* misaki subtokenize, ASCII form: letter runs (with in-word apostrophes, split at lower ->
 * Upper and before the last capital of an UPPER run followed by lower case), digit runs,
 * hyphen / underscore runs, other characters one by one. */
static int subtokenize(const char *w, size_t len, g2p_tok *t, int *n, int group)
{
    size_t i = 0;

    while (i < len) {
        size_t j = i + 1;
        int c = cls(w[i]);

        if (c == 0) {
            while (j < len && cls(w[j]) == 0) {
                if (islower((unsigned char)w[j - 1]) && isupper((unsigned char)w[j]))
                    break;
                if (isupper((unsigned char)w[j - 1]) && isupper((unsigned char)w[j]) && j + 1 < len &&
                    islower((unsigned char)w[j + 1]))
                    break;
                j++;
            }
        } else if (c == 1 || c == 2) {
            while (j < len && cls(w[j]) == c)
                j++;
        }
        if (add_tok(t, n, w + i, j - i, 0, group) != 0)
            return -1;
        i = j;
    }
    return 0;
}

/* "eighty-two", "twenty-first": number words the normaliser hyphenates; the reference reads
 * them as separate words (its number path splits on non-letters). Returns the hyphen or NULL. */
static const char *number_hyphen(const char *s, const char *end)
{
    static const char *tens[] = { "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety" };

    for (size_t i = 0; i < sizeof(tens) / sizeof(tens[0]); i++) {
        size_t n = strlen(tens[i]);
        if ((size_t)(end - s) > n + 1 && strncasecmp(s, tens[i], n) == 0 && s[n] == '-' &&
            isalpha((unsigned char)s[n + 1]) && !memchr(s + n + 1, '-', (size_t)(end - s) - n - 1))
            return s + n;
    }
    return NULL;
}

static int tokenize(const char *text, g2p_tok *t, int *n, int *groups)
{
    const char *p = text;

    *n = 0;
    while (*p) {
        const char *start, *end, *wend;
        size_t pl;

        while (*p == ' ' || *p == '\n' || *p == '\t')
            p++;
        if (!*p)
            break;
        start = p;
        while (*p && *p != ' ' && *p != '\n' && *p != '\t')
            p++;
        end = p;
        while (start < end && (pl = punct_len(start)) != 0) {      /* leading punctuation */
            add_tok(t, n, start, pl, 2, -1);   /* 2: opening position */
            start += pl;
        }
        wend = end;
        for (;;) {                                                 /* trailing punctuation */
            const char *q = start;
            const char *last = NULL;
            while (q < wend) {
                pl = punct_len(q);
                if (pl && q + pl == wend && !(*q == '\'' && q > start && q[-1] == 's'))
                    last = q;
                q += pl ? pl : 1;
            }
            if (!last)
                break;
            wend = last;
        }
        if (start < wend && number_hyphen(start, wend)) {
            const char *h = number_hyphen(start, wend);
            add_tok(t, n, start, (size_t)(h - start), 0, -1);
            t[*n - 1].whitespace = 1;
            add_tok(t, n, h + 1, (size_t)(wend - h - 1), 0, -1);
        } else if (start < wend) {
            int sub_start = *n, has_split = 0;

            for (const char *q = start; q < wend; q++)
                if (*q == '-' || *q == '_' || (q > start && islower((unsigned char)q[-1]) && isupper((unsigned char)*q)))
                    has_split = 1;
            if (has_split && !(wend - start == 1)) {
                subtokenize(start, (size_t)(wend - start), t, n, *groups);
                if (*n - sub_start > 1)
                    (*groups)++;
                else
                    t[sub_start].group = -1;
            } else {
                add_tok(t, n, start, (size_t)(wend - start), 0, -1);
            }
        }
        for (const char *q = wend; q < end;) {
            pl = punct_len(q);
            if (!pl)
                pl = 1;
            add_tok(t, n, q, pl, 1, -1);
            q += pl;
        }
        if (*n > 0 && *p)
            t[*n - 1].whitespace = 1;
    }
    return 0;
}

/* ---- context and tags ---------------------------------------------------------------------- */

static void update_ctx(g2p_ctx *ctx, const char *ps, const char *text)
{
    if (ps) {
        const char *s = ps;
        uint32_t cp;
        size_t n;

        while ((n = g2p_utf8_next(s, &cp)) != 0) {
            int non_quote_punct = strchr(";:,.!?", (int)cp) && cp < 0x80 ? 1 : (cp == 0x2014 || cp == 0x2026);
            if (non_quote_punct) {
                ctx->future_vowel = -1;
                break;
            }
            if (g2p_is_vowel(cp) || g2p_is_consonant(cp)) {
                ctx->future_vowel = g2p_is_vowel(cp);
                break;
            }
            s += n;
        }
    }
    ctx->future_to = !strcmp(text, "to") || !strcmp(text, "To") || !strcmp(text, "TO");
}

/* The POS tag a hand rule needs, from the next token. */
static const char *guess_tag(const g2p_tok *t, int n, int i, const g2p_ctx *ctx)
{
    const char *w = t[i].text;
    int next_word = i + 1 < n && !t[i + 1].punct;

    if (!strcmp(w, "a") || (!strcmp(w, "A") && next_word && strlen(t[i + 1].text) > 1))
        return "DT";
    if (!strcmp(w, "I"))
        return "PRP";
    if (!strcmp(w, "in") || !strcmp(w, "In") || !strcmp(w, "IN"))
        return "IN";
    if ((!strcmp(w, "used") || !strcmp(w, "Used") || !strcmp(w, "USED")) && ctx->future_to)
        return "VBD";
    if (!strcmp(w, "THE"))
        return "DT";
    return NULL;
}

static int all_junk(const char *s)
{
    for (; *s; s++)
        if (!strchr("',-._/", *s))
            return 0;
    return 1;
}

static char *read_word(pn_g2p *g, const char *text, const char *tag, const g2p_ctx *ctx, pn_g2p_stats *st,
                       int allow_fallback)
{
    int rating;
    char *ps = g2p_lexicon_token(g, text, tag, ctx, &rating);

    if (!ps && allow_fallback) {
        if (st)
            st->oov_words++;
        ps = g2p_fallback_word(g, text);
        if (ps && g->espeak && st)
            st->espeak_words++;
    }
    return ps;
}

static double stress_weight(const char *ps)
{
    double w = 0;
    uint32_t cp;
    size_t n;

    while (ps && (n = g2p_utf8_next(ps, &cp)) != 0) {
        w += (cp == 'A' || cp == 'I' || cp == 'O' || cp == 'Q' || cp == 'W' || cp == 'Y' || cp == 0x2A4 ||
              cp == 0x2A7) ? 2 : 1;
        ps += n;
    }
    return w;
}

/* resolve_tokens: spacing and stress demotion inside one sub-token group [a, b). */
static void resolve_group(g2p_tok *t, int a, int b)
{
    char text[1024] = "";
    int kinds[3] = { 0 }, prespace, idx[G2P_MAX_SUB], n_idx = 0, primaries = 0;

    for (int i = a; i < b; i++)
        strncat(text, t[i].text, sizeof(text) - strlen(text) - 1);
    for (const char *c = text; *c; c++)
        if (!strchr("',-._/", *c))
            kinds[isalpha((unsigned char)*c) || (unsigned char)*c >= 0x80 ? 0 : (isdigit((unsigned char)*c) ? 1 : 2)] = 1;
    prespace = strchr(text, ' ') || strchr(text, '/') || kinds[0] + kinds[1] + kinds[2] > 1;
    for (int i = a; i < b; i++) {
        if (!t[i].ps) {
            if (i == b - 1 && strchr(";:,.!?", t[i].text[0]) && t[i].text[1] == 0)
                t[i].ps = strdup(t[i].text);
            else if (all_junk(t[i].text))
                t[i].ps = strdup("");
        } else if (i > a) {
            t[i].prespace = prespace;
        }
    }
    if (prespace)
        return;
    for (int i = a; i < b && n_idx < G2P_MAX_SUB; i++)
        if (t[i].ps && *t[i].ps) {
            idx[n_idx++] = i;
            primaries += strstr(t[i].ps, "\xCB\x88") != NULL;
        }
    if (n_idx == 2 && strlen(t[idx[0]].text) == 1) {
        char *r = g2p_apply_stress(t[idx[1]].ps, -0.5);
        free(t[idx[1]].ps);
        t[idx[1]].ps = r;
        return;
    }
    if (n_idx < 2 || primaries <= (n_idx + 1) / 2)
        return;
    /* sorted by (has primary, weight, index): the first half get demoted */
    for (int k = 0; k < n_idx / 2; k++) {
        int best = -1;
        for (int j = 0; j < n_idx; j++) {
            int i = idx[j];
            if (i < 0)
                continue;
            if (best < 0) {
                best = j;
                continue;
            }
            {
                int bi = idx[best], p_i = strstr(t[i].ps, "\xCB\x88") != NULL, p_b = strstr(t[bi].ps, "\xCB\x88") != NULL;
                double w_i = stress_weight(t[i].ps), w_b = stress_weight(t[bi].ps);
                if (p_i < p_b || (p_i == p_b && (w_i < w_b || (w_i == w_b && i < bi))))
                    best = j;
            }
        }
        {
            int i = idx[best];
            char *r = g2p_apply_stress(t[i].ps, -0.5);
            free(t[i].ps);
            t[i].ps = r;
            idx[best] = -1;
        }
    }
}

/* misaki's longest-match loop over a sub-token group [a, b). Returns 1 when the whole group
 * should go to the fallback. */
static int read_group(pn_g2p *g, g2p_tok *t, int a, int b, g2p_ctx *ctx, pn_g2p_stats *st)
{
    int left = a, right = b;

    while (left < right) {
        char merged[1024] = "";
        char *ps;

        for (int i = left; i < right; i++)
            strncat(merged, t[i].text, sizeof(merged) - strlen(merged) - 1);
        ps = read_word(g, merged, NULL, ctx, st, 0);
        if (ps) {
            t[left].ps = ps;
            for (int i = left + 1; i < right; i++)
                t[i].ps = strdup("");
            update_ctx(ctx, ps, merged);
            right = left;
            left = a;
        } else if (left + 1 < right) {
            left++;
        } else {
            right--;
            if (!t[right].ps) {
                if (all_junk(t[right].text))
                    t[right].ps = strdup("");
                else
                    return 1;
            }
            left = a;
        }
    }
    return 0;
}

static void punct_phonemes(g2p_tok *tk)
{
    const char *s = tk->text;
    size_t n = strlen(s);

    if (!strcmp(s, "\"")) /* spaCy tags a straight quote `` or '': misaki writes curly ones */
        tk->ps = strdup(tk->punct == 2 ? "\xE2\x80\x9C" : "\xE2\x80\x9D");
    else if (is_punct_symbol(s, n))
        tk->ps = strdup(s);
    else if (!strcmp(s, "[") || !strcmp(s, "\xE2\x80\x98"))
        tk->ps = strdup("");
    else if (!strcmp(s, "]") || !strcmp(s, "\xE2\x80\x99") || !strcmp(s, "'"))
        tk->ps = strdup("");
    else if (!strcmp(s, "\xE2\x80\x93") || !strcmp(s, "-"))
        tk->ps = strdup("\xE2\x80\x94");
    else
        tk->ps = strdup("");
}

static char *assemble(g2p_tok *t, int n)
{
    pn_text_buf b = { 0 };

    pn_tb_puts(&b, "");
    for (int i = 0; i < n; i++) {
        const char *ps = t[i].ps ? t[i].ps : "";
        if (t[i].prespace && b.len && b.s[b.len - 1] != ' ' && *ps)
            pn_tb_putc(&b, ' ');
        for (const char *p = ps; *p; p++) {
            if ((unsigned char)p[0] == 0xC9 && (unsigned char)p[1] == 0xBE) {        /* ɾ -> T */
                pn_tb_putc(&b, 'T');
                p++;
            } else if ((unsigned char)p[0] == 0xCA && (unsigned char)p[1] == 0x94) { /* ʔ -> t */
                pn_tb_putc(&b, 't');
                p++;
            } else {
                pn_tb_putc(&b, *p);
            }
        }
        if (t[i].whitespace && (i + 1 == n || t[i + 1].group < 0 || t[i + 1].group != t[i].group))
            pn_tb_putc(&b, ' ');
    }
    while (b.len && b.s[b.len - 1] == ' ')
        b.s[--b.len] = 0;
    return b.s;
}

char *pn_g2p_phonemize(pn_g2p *g, const char *text, pn_g2p_stats *st)
{
    g2p_tok *t = calloc(G2P_MAX_TOKENS, sizeof(g2p_tok));
    int n = 0, groups = 0;
    g2p_ctx ctx = { -1, 0 };
    char *out;

    if (!t)
        return NULL;
    tokenize(text, t, &n, &groups);
    for (int i = n - 1; i >= 0;) {
        if (t[i].group >= 0) {
            int b = i + 1, a = i;
            while (a > 0 && t[a - 1].group == t[i].group)
                a--;
            if (st)
                st->words++;
            if (read_group(g, t, a, b, &ctx, st)) {
                char merged[1024] = "";
                for (int k = a; k < b; k++) {
                    strncat(merged, t[k].text, sizeof(merged) - strlen(merged) - 1);
                    free(t[k].ps);
                    t[k].ps = strdup("");
                }
                free(t[a].ps);
                if (st)
                    st->oov_words++;
                t[a].ps = g2p_fallback_word(g, merged);
                update_ctx(&ctx, t[a].ps, merged);
            } else {
                resolve_group(t, a, b);
            }
            i = a - 1;
            continue;
        }
        if (t[i].punct) {
            punct_phonemes(&t[i]);
        } else {
            if (st)
                st->words++;
            t[i].ps = read_word(g, t[i].text, guess_tag(t, n, i, &ctx), &ctx, st, 1);
        }
        update_ctx(&ctx, t[i].ps, t[i].text);
        i--;
    }
    out = assemble(t, n);
    for (int i = 0; i < n; i++)
        free(t[i].ps);
    free(t);
    return out;
}
