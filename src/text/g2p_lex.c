/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   g2p_lex.c
 * @brief  The lexicon half of the English G2P, following misaki's en.Lexicon: gold then silver
 *         lookup with POS-table entries, letter spelling (get_NNP), the hand-written special
 *         cases, the stress rules (apply_stress / restress), -s / -ed / -ing morphology and the
 *         known-word test that gates it.
 *
 * @status None
 * @issues - No POS tagger: callers pass the tags the special cases need (DT, IN, PRP, VBD)
 *           from the neighbour words; POS tables otherwise read DEFAULT.
 * @todo   None
 */
#include "g2p_internal.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

#include "text_num.h"

#define PRIMARY "\xCB\x88"    /* U+02C8 */
#define SECONDARY "\xCB\x8C"  /* U+02CC */
#define CP_PRIMARY 0x02C8u
#define CP_SECONDARY 0x02CCu

/* ---- code points ------------------------------------------------------------------------- */

size_t g2p_utf8_next(const char *s, uint32_t *cp)
{
    const unsigned char *u = (const unsigned char *)s;

    if (u[0] < 0x80) { *cp = u[0]; return u[0] ? 1 : 0; }
    if ((u[0] & 0xE0) == 0xC0) { *cp = (uint32_t)(u[0] & 0x1F) << 6 | (u[1] & 0x3F); return 2; }
    if ((u[0] & 0xF0) == 0xE0) { *cp = (uint32_t)(u[0] & 0x0F) << 12 | (uint32_t)(u[1] & 0x3F) << 6 | (u[2] & 0x3F); return 3; }
    *cp = (uint32_t)(u[0] & 0x07) << 18 | (uint32_t)(u[1] & 0x3F) << 12 | (uint32_t)(u[2] & 0x3F) << 6 | (u[3] & 0x3F);
    return 4;
}

static void put_cp(pn_text_buf *b, uint32_t cp)
{
    char out[4];
    size_t n;

    if (cp < 0x80) { out[0] = (char)cp; n = 1; }
    else if (cp < 0x800) { out[0] = (char)(0xC0 | cp >> 6); out[1] = (char)(0x80 | (cp & 0x3F)); n = 2; }
    else if (cp < 0x10000) { out[0] = (char)(0xE0 | cp >> 12); out[1] = (char)(0x80 | ((cp >> 6) & 0x3F)); out[2] = (char)(0x80 | (cp & 0x3F)); n = 3; }
    else { out[0] = (char)(0xF0 | cp >> 18); out[1] = (char)(0x80 | ((cp >> 12) & 0x3F)); out[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); out[3] = (char)(0x80 | (cp & 0x3F)); n = 4; }
    pn_tb_putn(b, out, n);
}

static int in_set(uint32_t cp, const uint32_t *set, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (set[i] == cp)
            return 1;
    return 0;
}

int g2p_is_vowel(uint32_t cp)
{
    static const uint32_t v[] = { 'A', 'I', 'O', 'Q', 'W', 'Y', 'a', 'i', 'u', 0xE6, 0x251, 0x252, 0x254,
                                  0x259, 0x25B, 0x25C, 0x26A, 0x28A, 0x28C, 0x1D7B };
    return in_set(cp, v, sizeof(v) / sizeof(v[0]));
}

int g2p_is_consonant(uint32_t cp)
{
    static const uint32_t c[] = { 'b', 'd', 'f', 'h', 'j', 'k', 'l', 'm', 'n', 'p', 's', 't', 'v', 'w', 'z',
                                  0xF0, 0x14B, 0x261, 0x279, 0x27E, 0x283, 0x292, 0x2A4, 0x2A7, 0x3B8 };
    return in_set(cp, c, sizeof(c) / sizeof(c[0]));
}

static int is_us_tau(uint32_t cp)
{
    static const uint32_t t[] = { 'A', 'I', 'O', 'W', 'Y', 'i', 'u', 0xE6, 0x251, 0x259, 0x25B, 0x26A, 0x279,
                                  0x28A, 0x28C };
    return in_set(cp, t, sizeof(t) / sizeof(t[0]));
}

uint32_t g2p_last_cp(const char *s, uint32_t *before)
{
    uint32_t last = 0, prev = 0, cp;
    size_t n;

    while ((n = g2p_utf8_next(s, &cp)) != 0) {
        prev = last;
        last = cp;
        s += n;
    }
    if (before)
        *before = prev;
    return last;
}

char *g2p_concat(const char *a, const char *b)
{
    size_t la = strlen(a), lb = strlen(b);
    char *r = malloc(la + lb + 1);

    if (r) {
        memcpy(r, a, la);
        memcpy(r + la, b, lb + 1);
    }
    return r;
}

/* s without its last code point, plus tail */
static char *drop_last_concat(const char *s, const char *tail)
{
    size_t n = strlen(s);

    while (n > 0 && ((unsigned char)s[n - 1] & 0xC0) == 0x80)
        n--;
    if (n > 0)
        n--;
    {
        char *r = malloc(n + strlen(tail) + 1);
        if (r) {
            memcpy(r, s, n);
            strcpy(r + n, tail);
        }
        return r;
    }
}

/* ---- stress -------------------------------------------------------------------------------- */

static int has(const char *s, const char *mark)
{
    return strstr(s, mark) != NULL;
}

static int has_vowel(const char *s)
{
    uint32_t cp;
    size_t n;

    while ((n = g2p_utf8_next(s, &cp)) != 0) {
        if (g2p_is_vowel(cp))
            return 1;
        s += n;
    }
    return 0;
}

/* Replace every `from` mark with `to` (NULL deletes). */
static char *replace_mark(const char *s, uint32_t from, const char *to)
{
    pn_text_buf b = { 0 };
    uint32_t cp;
    size_t n;

    pn_tb_puts(&b, "");
    while ((n = g2p_utf8_next(s, &cp)) != 0) {
        if (cp == from) {
            if (to)
                pn_tb_puts(&b, to);
        } else {
            pn_tb_putn(&b, s, n);
        }
        s += n;
    }
    return b.s;
}

/* Each stress mark moves to just before the first vowel at or after it. */
static char *restress(const char *ps)
{
    uint32_t cps[1024];
    double key[1024];
    int n = 0, order[1024];
    size_t step;
    pn_text_buf b = { 0 };

    while ((step = g2p_utf8_next(ps, &cps[n])) != 0 && n < 1023) {
        ps += step;
        n++;
    }
    for (int i = 0; i < n; i++) {
        key[i] = i;
        if (cps[i] == CP_PRIMARY || cps[i] == CP_SECONDARY)
            for (int j = i; j < n; j++)
                if (g2p_is_vowel(cps[j])) {
                    key[i] = j - 0.5;
                    break;
                }
        order[i] = i;
    }
    for (int i = 1; i < n; i++) { /* stable insertion sort by key */
        int o = order[i], j = i - 1;
        while (j >= 0 && key[order[j]] > key[o]) {
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = o;
    }
    pn_tb_puts(&b, "");
    for (int i = 0; i < n; i++)
        put_cp(&b, cps[order[i]]);
    return b.s;
}

char *g2p_apply_stress(const char *ps, double stress)
{
    int any = has(ps, PRIMARY) || has(ps, SECONDARY);

    if (!ps)
        return NULL;
    if (G2P_IS_NO_STRESS(stress))
        return strdup(ps);
    if (stress < -1) {
        char *a = replace_mark(ps, CP_PRIMARY, NULL), *r = replace_mark(a, CP_SECONDARY, NULL);
        free(a);
        return r;
    }
    if (stress == -1 || ((stress == 0 || stress == -0.5) && has(ps, PRIMARY))) {
        char *a = replace_mark(ps, CP_SECONDARY, NULL), *r = replace_mark(a, CP_PRIMARY, SECONDARY);
        free(a);
        return r;
    }
    if ((stress == 0 || stress == 0.5 || stress == 1) && !any) {
        char *with, *r;
        if (!has_vowel(ps))
            return strdup(ps);
        with = g2p_concat(SECONDARY, ps);
        r = restress(with);
        free(with);
        return r;
    }
    if (stress >= 1 && !has(ps, PRIMARY) && has(ps, SECONDARY))
        return replace_mark(ps, CP_SECONDARY, PRIMARY);
    if (stress > 1 && !any) {
        char *with, *r;
        if (!has_vowel(ps))
            return strdup(ps);
        with = g2p_concat(PRIMARY, ps);
        r = restress(with);
        free(with);
        return r;
    }
    return strdup(ps);
}

/* ---- dictionaries -------------------------------------------------------------------------- */

const g2p_entry *g2p_dict_find(const g2p_dict *d, const char *word)
{
    size_t lo = 0, hi = d->n;

    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        int c = strcmp(d->e[mid].word, word);
        if (c == 0)
            return &d->e[mid];
        if (c < 0)
            lo = mid + 1;
        else
            hi = mid;
    }
    return NULL;
}

/* A POS-table value "DEFAULT=x|NOUN=|None=y": the reading for key, "" for a null, NULL if absent. */
static char *pos_get(const char *table, const char *key)
{
    size_t kl = strlen(key);
    const char *p = table;

    while (p && *p) {
        const char *eq = strchr(p, '='), *bar = strchr(p, '|');
        if (!eq)
            break;
        if ((size_t)(eq - p) == kl && strncmp(p, key, kl) == 0) {
            size_t vl = bar ? (size_t)(bar - eq - 1) : strlen(eq + 1);
            return strndup(eq + 1, vl);
        }
        p = bar ? bar + 1 : NULL;
    }
    return NULL;
}

static int is_pos_table(const char *pron)
{
    return strncmp(pron, "DEFAULT=", 8) == 0 || (strchr(pron, '=') && strchr(pron, '|'));
}

static const char *parent_tag(const char *tag)
{
    if (!tag)
        return NULL;
    if (strncmp(tag, "VB", 2) == 0)
        return "VERB";
    if (strncmp(tag, "NN", 2) == 0)
        return "NOUN";
    if (strncmp(tag, "ADV", 3) == 0 || strncmp(tag, "RB", 2) == 0)
        return "ADV";
    if (strncmp(tag, "ADJ", 3) == 0 || strncmp(tag, "JJ", 2) == 0)
        return "ADJ";
    return tag;
}

/* ---- word shape (Python str semantics on ASCII; other bytes count as lower-case letters) -- */

static int is_lower(const char *w)
{
    for (; *w; w++)
        if (*w >= 'A' && *w <= 'Z')
            return 0;
    return 1;
}

static int is_upper(const char *w)
{
    for (; *w; w++)
        if (*w >= 'a' && *w <= 'z')
            return 0;
    return 1;
}

static int is_alpha(const char *w)
{
    if (!*w)
        return 0;
    for (; *w; w++)
        if (!isalpha((unsigned char)*w) && (unsigned char)*w < 0x80)
            return 0;
    return 1;
}

static int lexicon_ords(const char *w)
{
    for (; *w; w++)
        if (!(*w == '\'' || *w == '-' || isalpha((unsigned char)*w)) || (unsigned char)*w >= 0x80)
            return 0;
    return 1;
}

static char *lowered(const char *w)
{
    char *r = strdup(w);
    for (char *p = r; p && *p; p++)
        *p = (char)tolower((unsigned char)*p);
    return r;
}

static int ends(const char *w, const char *suffix)
{
    size_t a = strlen(w), b = strlen(suffix);
    return a >= b && strcmp(w + a - b, suffix) == 0;
}

static char *cut(const char *w, size_t drop, const char *add)
{
    size_t n = strlen(w) - drop;
    char *r = malloc(n + strlen(add) + 1);
    if (r) {
        memcpy(r, w, n);
        strcpy(r + n, add);
    }
    return r;
}

static const char *SYMBOL_WORDS[][2] = { { "%", "percent" }, { "&", "and" }, { "+", "plus" }, { "@", "at" } };

static const char *symbol_word(const char *w)
{
    for (size_t i = 0; i < sizeof(SYMBOL_WORDS) / sizeof(SYMBOL_WORDS[0]); i++)
        if (strcmp(w, SYMBOL_WORDS[i][0]) == 0)
            return SYMBOL_WORDS[i][1];
    return NULL;
}

static int in_dicts(pn_g2p *g, const char *w)
{
    return g2p_dict_find(&g->gold, w) || g2p_dict_find(&g->silver, w);
}

static int is_known(pn_g2p *g, const char *w)
{
    char *l;
    int r;

    if (in_dicts(g, w) || symbol_word(w))
        return 1;
    if (!is_alpha(w) || !lexicon_ords(w))
        return 0;
    if (strlen(w) == 1)
        return 1;
    l = lowered(w);
    r = is_upper(w) && g2p_dict_find(&g->gold, l);
    free(l);
    return r ? 1 : is_upper(w + 1);
}

/* ---- lookup -------------------------------------------------------------------------------- */

char *g2p_spell_letters(pn_g2p *g, const char *word)
{
    pn_text_buf b = { 0 };
    char *stressed, *last;

    pn_tb_puts(&b, "");
    for (const char *p = word; *p; p++) {
        char key[2] = { (char)toupper((unsigned char)*p), 0 };
        const g2p_entry *e;

        if (!isalpha((unsigned char)*p))
            continue;
        e = g2p_dict_find(&g->gold, key);
        if (!e || is_pos_table(e->pron)) {
            free(b.s);
            return NULL;
        }
        pn_tb_puts(&b, e->pron);
    }
    stressed = g2p_apply_stress(b.s, 0);
    free(b.s);
    last = stressed ? strstr(stressed, SECONDARY) : NULL;
    for (char *p = last; p; p = strstr(p + 1, SECONDARY))
        last = p;
    if (last)
        memcpy(last, PRIMARY, 2); /* rsplit(secondary, 1) joined with primary */
    return stressed;
}

char *g2p_lookup(pn_g2p *g, const char *word, const char *tag, double stress, const g2p_ctx *ctx, int *rating)
{
    char *w = strdup(word), *ps = NULL, *r;
    const g2p_entry *e;

    if (is_upper(w) && !g2p_dict_find(&g->gold, w)) {
        free(w);
        w = lowered(word);
    }
    e = g2p_dict_find(&g->gold, w);
    *rating = 4;
    if (!e) {
        e = g2p_dict_find(&g->silver, w);
        *rating = 3;
    }
    if (e && is_pos_table(e->pron)) {
        char *none = (ctx && ctx->future_vowel < 0) ? pos_get(e->pron, "None") : NULL;
        if (none) {
            ps = none;
        } else {
            const char *t = parent_tag(tag);
            char *v = t ? pos_get(e->pron, tag) : NULL;
            if (!v && t)
                v = pos_get(e->pron, t);
            ps = v ? v : pos_get(e->pron, "DEFAULT");
        }
        if (ps && !*ps) {
            free(ps);
            ps = NULL;
        }
    } else if (e) {
        ps = strdup(e->pron);
    }
    if (!ps) {
        ps = g2p_spell_letters(g, w);
        *rating = 3;
        free(w);
        return ps;
    }
    free(w);
    r = g2p_apply_stress(ps, stress);
    free(ps);
    return r;
}

static char *ending_s(pn_g2p *g, char *stem)
{
    uint32_t last = stem ? g2p_last_cp(stem, NULL) : 0;
    char *r;

    if (!stem || !*stem)
        return free(stem), NULL;
    if (last == 'p' || last == 't' || last == 'k' || last == 'f' || last == 0x3B8)
        r = g2p_concat(stem, "s");
    else if (last == 's' || last == 'z' || last == 0x283 || last == 0x292 || last == 0x2A7 || last == 0x2A4)
        r = g2p_concat(stem, g->british ? "\xC9\xAAz" : "\xE1\xB5\xBBz");
    else
        r = g2p_concat(stem, "z");
    free(stem);
    return r;
}

static char *ending_ed(pn_g2p *g, char *stem)
{
    uint32_t before, last = stem ? g2p_last_cp(stem, &before) : 0;
    char *r;

    if (!stem || !*stem)
        return free(stem), NULL;
    if (last == 'p' || last == 'k' || last == 'f' || last == 0x3B8 || last == 0x283 || last == 's' || last == 0x2A7)
        r = g2p_concat(stem, "t");
    else if (last == 'd')
        r = g2p_concat(stem, g->british ? "\xC9\xAA" "d" : "\xE1\xB5\xBB" "d");
    else if (last != 't')
        r = g2p_concat(stem, "d");
    else if (g->british || before == 0)
        r = g2p_concat(stem, "\xC9\xAA" "d");
    else if (is_us_tau(before))
        r = drop_last_concat(stem, "\xC9\xBE\xE1\xB5\xBB" "d");
    else
        r = g2p_concat(stem, "\xE1\xB5\xBB" "d");
    free(stem);
    return r;
}

static char *ending_ing(pn_g2p *g, char *stem)
{
    uint32_t before, last = stem ? g2p_last_cp(stem, &before) : 0;
    char *r;

    if (!stem || !*stem)
        return free(stem), NULL;
    if (g->british && (last == 0x259 || last == 0x2D0)) {
        free(stem);
        return NULL;
    }
    if (!g->british && last == 't' && before && is_us_tau(before))
        r = drop_last_concat(stem, "\xC9\xBE\xC9\xAA\xC5\x8B");
    else
        r = g2p_concat(stem, "\xC9\xAA\xC5\x8B");
    free(stem);
    return r;
}

static char *stem_s(pn_g2p *g, const char *w, const char *tag, double stress, const g2p_ctx *ctx, int *rating)
{
    size_t n = strlen(w);
    char *stem = NULL;

    if (n < 3 || !ends(w, "s"))
        return NULL;
    if (!ends(w, "ss") && (stem = cut(w, 1, ""), is_known(g, stem)))
        ;
    else if (free(stem), stem = cut(w, 2, ""),
             (ends(w, "'s") || (n > 4 && ends(w, "es") && !ends(w, "ies"))) && is_known(g, stem))
        ;
    else if (free(stem), stem = cut(w, 3, "y"), n > 4 && ends(w, "ies") && is_known(g, stem))
        ;
    else {
        free(stem);
        return NULL;
    }
    {
        char *ps = g2p_lookup(g, stem, tag, stress, ctx, rating);
        free(stem);
        return ending_s(g, ps);
    }
}

static char *stem_ed(pn_g2p *g, const char *w, const char *tag, double stress, const g2p_ctx *ctx, int *rating)
{
    size_t n = strlen(w);
    char *stem = NULL, *ps;

    if (n < 4 || !ends(w, "d"))
        return NULL;
    if (!ends(w, "dd") && (stem = cut(w, 1, ""), is_known(g, stem)))
        ;
    else if (free(stem), stem = cut(w, 2, ""), n > 4 && ends(w, "ed") && !ends(w, "eed") && is_known(g, stem))
        ;
    else {
        free(stem);
        return NULL;
    }
    ps = g2p_lookup(g, stem, tag, stress, ctx, rating);
    free(stem);
    return ending_ed(g, ps);
}

static int doubled_consonant_ing(const char *w)
{
    static const char *doubles = "bcdgklmnprstvxz";
    size_t n = strlen(w);

    if (n >= 5 && ends(w, "cking"))
        return 1;
    return n >= 5 && w[n - 4] == w[n - 5] && strchr(doubles, w[n - 4]) && ends(w, "ing");
}

static char *stem_ing(pn_g2p *g, const char *w, const char *tag, double stress, const g2p_ctx *ctx, int *rating)
{
    size_t n = strlen(w);
    char *stem = NULL, *ps;

    if (n < 5 || !ends(w, "ing"))
        return NULL;
    if (n > 5 && (stem = cut(w, 3, ""), is_known(g, stem)))
        ;
    else if (free(stem), stem = cut(w, 3, "e"), is_known(g, stem))
        ;
    else if (free(stem), stem = cut(w, 4, ""), n > 5 && doubled_consonant_ing(w) && is_known(g, stem))
        ;
    else {
        free(stem);
        return NULL;
    }
    ps = g2p_lookup(g, stem, tag, stress, ctx, rating);
    free(stem);
    return ending_ing(g, ps);
}

/* ---- special cases and the word entry point ------------------------------------------------ */

static char *gold_reading(pn_g2p *g, const char *word, const char *key)
{
    const g2p_entry *e = g2p_dict_find(&g->gold, word);

    if (!e)
        return NULL;
    return key ? pos_get(e->pron, key) : (is_pos_table(e->pron) ? pos_get(e->pron, "DEFAULT") : strdup(e->pron));
}

static int tag_is(const char *tag, const char *t)
{
    return tag && strcmp(tag, t) == 0;
}

static char *special_case(pn_g2p *g, const char *w, const char *tag, double stress, const g2p_ctx *ctx, int *rating)
{
    const char *sym = symbol_word(w);

    *rating = 4;
    if (sym)
        return g2p_lookup(g, sym, NULL, G2P_NO_STRESS, ctx, rating);
    if (!strcmp(w, "a") || !strcmp(w, "A"))
        return strdup(tag_is(tag, "DT") ? "\xC9\x90" : PRIMARY "A");
    if (!strcmp(w, "am") || !strcmp(w, "Am") || !strcmp(w, "AM")) {
        if (tag && strncmp(tag, "NN", 2) == 0)
            return g2p_spell_letters(g, w);
        if (ctx->future_vowel < 0 || strcmp(w, "am") != 0 || (!G2P_IS_NO_STRESS(stress) && stress > 0))
            return gold_reading(g, "am", NULL);
        return strdup("\xC9\x90m");
    }
    if (!strcmp(w, "an") || !strcmp(w, "An") || !strcmp(w, "AN"))
        return strdup("\xC9\x90n");
    if (!strcmp(w, "I") && tag_is(tag, "PRP"))
        return strdup(SECONDARY "I");
    if (!strcmp(w, "to") || !strcmp(w, "To") || (!strcmp(w, "TO") && (tag_is(tag, "TO") || tag_is(tag, "IN"))))
        return ctx->future_vowel < 0 ? gold_reading(g, "to", NULL)
                                     : strdup(ctx->future_vowel ? "t\xCA\x8A" : "t\xC9\x99");
    if (!strcmp(w, "in") || !strcmp(w, "In") || (!strcmp(w, "IN") && !tag_is(tag, "NNP")))
        return strdup(ctx->future_vowel < 0 || !tag_is(tag, "IN") ? PRIMARY "\xC9\xAAn" : "\xC9\xAAn");
    if (!strcmp(w, "the") || !strcmp(w, "The") || (!strcmp(w, "THE") && tag_is(tag, "DT")))
        return strdup(ctx->future_vowel == 1 ? "\xC3\xB0i" : "\xC3\xB0\xC9\x99");
    if (!strcmp(w, "used") || !strcmp(w, "Used") || !strcmp(w, "USED"))
        return gold_reading(g, "used", (tag_is(tag, "VBD") || tag_is(tag, "JJ")) && ctx->future_to ? "VBD" : "DEFAULT");
    return NULL;
}

char *g2p_get_word(pn_g2p *g, const char *word, const char *tag, double stress, const g2p_ctx *ctx, int *rating)
{
    char *ps = special_case(g, word, tag, stress, ctx, rating), *wl, *w;

    if (ps)
        return ps;
    wl = lowered(word);
    w = strdup(word);
    {
        char *noapos = strdup(word);
        size_t j = 0;
        for (size_t i = 0; noapos[i]; i++)
            if (noapos[i] != '\'')
                noapos[j++] = noapos[i];
        noapos[j] = 0;
        if (strlen(word) > 1 && is_alpha(noapos) && strcmp(word, wl) != 0 && !tag_is(tag, "NNP") &&
            !in_dicts(g, word) && (is_upper(word) || is_lower(word + 1))) {
            int r2;
            char *probe = NULL;
            int ok = in_dicts(g, wl);
            if (!ok)
                ok = (probe = stem_s(g, wl, tag, stress, ctx, &r2)) || (free(probe), probe = stem_ed(g, wl, tag, stress, ctx, &r2)) ||
                     (free(probe), probe = stem_ing(g, wl, tag, stress, ctx, &r2));
            free(probe);
            if (ok) {
                free(w);
                w = strdup(wl);
            }
        }
        free(noapos);
    }
    free(wl);
    if (is_known(g, w))
        ps = g2p_lookup(g, w, tag, stress, ctx, rating);
    else if (ends(w, "s'") && (wl = cut(w, 2, "'s"), is_known(g, wl)))
        ps = g2p_lookup(g, wl, tag, stress, ctx, rating), free(wl);
    else if (ends(w, "'") && (wl = cut(w, 1, ""), is_known(g, wl)))
        ps = g2p_lookup(g, wl, tag, stress, ctx, rating), free(wl);
    else if ((ps = stem_s(g, w, tag, stress, ctx, rating)) == NULL &&
             (ps = stem_ed(g, w, tag, stress, ctx, rating)) == NULL)
        ps = stem_ing(g, w, tag, G2P_IS_NO_STRESS(stress) ? 0.5 : stress, ctx, rating);
    free(w);
    return ps;
}

/* Digits that survived normalisation are read as a cardinal, word by word. */
static char *number_reading(pn_g2p *g, const char *word, const g2p_ctx *ctx, int *rating)
{
    pn_text_buf words = { 0 }, out = { 0 };
    uint64_t v = 0;
    char *tok, *save;

    for (const char *p = word; *p; p++) {
        if (!isdigit((unsigned char)*p) || v > 100000000000000000ull)
            return NULL;
        v = v * 10 + (uint64_t)(*p - '0');
    }
    pn_num_cardinal(&words, v);
    pn_tb_puts(&out, "");
    for (tok = strtok_r(words.s, " -", &save); tok; tok = strtok_r(NULL, " -", &save)) {
        char *ps = g2p_lookup(g, tok, NULL, G2P_NO_STRESS, ctx, rating);
        if (ps) {
            if (out.len)
                pn_tb_putc(&out, ' ');
            pn_tb_puts(&out, ps);
            free(ps);
        }
    }
    free(words.s);
    *rating = 4;
    return out.s;
}

char *g2p_lexicon_token(pn_g2p *g, const char *word, const char *tag, const g2p_ctx *ctx, int *rating)
{
    double stress = is_lower(word) ? G2P_NO_STRESS : (is_upper(word) ? 2.0 : 0.5);
    char *ps;

    if (*word && strspn(word, "0123456789") == strlen(word))
        return number_reading(g, word, ctx, rating);
    ps = g2p_get_word(g, word, tag, stress, ctx, rating);
    return ps;
}
