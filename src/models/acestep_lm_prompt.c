/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_lm_prompt.c
 * @brief  ACE-Step LM prompts, CoT YAML and CoT parse (see acestep_lm_prompt.h).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "acestep_lm_prompt.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "acestep_lm_fsm.h"

static char *dup_or_null(const char *s) { return s && *s ? strdup(s) : NULL; }

int pn_ace_lm_meta_from(pn_ace_lm_meta *m, const pn_ace_prompt_in *in)
{
    memset(m, 0, sizeof(*m));
    const int instrumental = !in->lyrics || !*in->lyrics || strcmp(in->lyrics, PN_ACE_INSTRUMENTAL) == 0;
    m->caption = dup_or_null(in->caption);
    m->lyrics = strdup(instrumental ? PN_ACE_INSTRUMENTAL : in->lyrics);
    m->language = dup_or_null(instrumental ? "unknown" : in->language);
    m->keyscale = dup_or_null(in->key);
    m->timesig = dup_or_null(in->time_sig);
    m->bpm = in->bpm;
    m->duration_s = in->duration_s;
    return m->lyrics ? 0 : -1;
}

void pn_ace_lm_meta_free(pn_ace_lm_meta *m)
{
    free(m->caption), free(m->lyrics), free(m->keyscale), free(m->timesig), free(m->language);
    memset(m, 0, sizeof(*m));
}

pn_ace_prompt_in pn_ace_lm_meta_prompt(const pn_ace_lm_meta *m)
{
    pn_ace_prompt_in p = { .caption = m->caption, .lyrics = m->lyrics, .language = m->language, .key = m->keyscale,
                           .time_sig = m->timesig, .bpm = m->bpm, .duration_s = m->duration_s };
    return p;
}

/* A growable string. */
typedef struct {
    char *s;
    size_t n, cap;
    int bad;
} str_t;

static void put(str_t *b, const char *t, size_t k)
{
    if (b->bad)
        return;
    if (b->n + k + 1 > b->cap) {
        size_t c = (b->cap ? b->cap * 2 : 256) + k;
        char *s = realloc(b->s, c);
        if (!s) {
            b->bad = 1;
            return;
        }
        b->s = s, b->cap = c;
    }
    memcpy(b->s + b->n, t, k);
    b->n += k;
    b->s[b->n] = 0;
}

static void puts_(str_t *b, const char *t) { put(b, t, strlen(t)); }

/* yaml.dump's wrap of a plain scalar: a word goes on a new line ("\n  ") once the column passed 80. */
static void yaml_wrap(str_t *b, const char *key, const char *val)
{
    puts_(b, key);
    puts_(b, ":");
    int col = (int)strlen(key) + 1;
    const char *p = val;
    while (*p) {
        const char *e = strchr(p, ' ');
        const size_t k = e ? (size_t)(e - p) : strlen(p);
        if (col > 80) {
            puts_(b, "\n  ");
            col = 2;
        } else {
            puts_(b, " ");
            col++;
        }
        put(b, p, k);
        col += (int)k;
        p += k + (e ? 1 : 0);
    }
    puts_(b, "\n");
}

char *pn_ace_lm_cot_yaml(const pn_ace_lm_meta *m)
{
    str_t b = { 0 };
    char t[64];
    puts_(&b, "");
    if (m->bpm > 0)
        snprintf(t, sizeof(t), "bpm: %d\n", m->bpm), puts_(&b, t);
    if (m->caption && *m->caption)
        yaml_wrap(&b, "caption", m->caption);
    if (m->duration_s > 0)
        snprintf(t, sizeof(t), "duration: %d\n", (int)m->duration_s), puts_(&b, t);
    if (m->keyscale && *m->keyscale)
        puts_(&b, "keyscale: "), puts_(&b, m->keyscale), puts_(&b, "\n");
    if (m->language && *m->language)
        puts_(&b, "language: "), puts_(&b, m->language), puts_(&b, "\n");
    if (m->timesig && *m->timesig) {
        const size_t k = strlen(m->timesig);  /* "4/4" is written "4" */
        puts_(&b, "timesignature: ");
        put(&b, m->timesig, k >= 2 && strcmp(m->timesig + k - 2, "/4") == 0 ? k - 2 : k);
        puts_(&b, "\n");
    }
    if (b.bad) {
        free(b.s);
        return NULL;
    }
    return b.s;
}

/* Token ids under construction. */
typedef struct {
    int *v;
    int n, cap, bad;
    ft_tokenizer *tok;
} ids_t;

static void id(ids_t *x, int t)
{
    if (x->bad)
        return;
    if (x->n == x->cap) {
        int *v = realloc(x->v, sizeof(int) * (size_t)(x->cap ? 2 * x->cap : 256));
        if (!v) {
            x->bad = 1;
            return;
        }
        x->v = v, x->cap = x->cap ? 2 * x->cap : 256;
    }
    x->v[x->n++] = t;
}

static void text(ids_t *x, const char *s)
{
    int k = 0;
    int *t = *s ? pn_ace_encode(x->tok, s, &k) : NULL;
    if (*s && !t)
        x->bad = 1;
    for (int i = 0; i < k; i++)
        id(x, t[i]);
    free(t);
}

int pn_ace_lm_prompt(ft_tokenizer *tok, const pn_ace_lm_meta *m, pn_ace_lm_prompt_kind kind, int **ids, int *n)
{
    ids_t x = { NULL, 0, 0, 0, tok };
    str_t u = { 0 };
    const char *cap = m->caption ? m->caption : "", *lyr = m->lyrics ? m->lyrics : "";
    if (kind == PN_ACE_LM_PLAN_UNCOND)
        puts_(&u, "user\n# Lyric\n"), puts_(&u, lyr), puts_(&u, "\n");
    else if (kind == PN_ACE_LM_CODES_UNCOND)
        puts_(&u, "user\n" PN_ACE_LM_NEGATIVE);
    else
        puts_(&u, "user\n# Caption\n"), puts_(&u, cap), puts_(&u, "\n\n# Lyric\n"), puts_(&u, lyr), puts_(&u, "\n");
    id(&x, PN_ACE_TOK_IM_START);
    text(&x, "system\n# Instruction\n" PN_ACE_INSTR_FROM_CODES "\n\n");
    id(&x, PN_ACE_TOK_IM_END);
    text(&x, "\n");
    id(&x, PN_ACE_TOK_IM_START);
    if (!u.bad)
        text(&x, u.s);
    id(&x, PN_ACE_TOK_IM_END);
    text(&x, "\n");
    id(&x, PN_ACE_TOK_IM_START);
    text(&x, "assistant\n");
    if (kind == PN_ACE_LM_CODES || kind == PN_ACE_LM_CODES_UNCOND) {
        char *yaml = kind == PN_ACE_LM_CODES ? pn_ace_lm_cot_yaml(m) : strdup("\n");  /* empty reasoning: "\n\n" */
        str_t c = { 0 };
        puts_(&c, "\n");
        if (yaml)
            puts_(&c, yaml);
        x.bad |= !yaml || c.bad;
        id(&x, PN_ACE_TOK_THINK);
        if (!c.bad)
            text(&x, c.s);
        id(&x, PN_ACE_TOK_THINK_END);
        text(&x, "\n\n");
        free(yaml);
        free(c.s);
    }
    free(u.s);
    if (x.bad || u.bad) {
        free(x.v);
        return -1;
    }
    *ids = x.v;
    *n = x.n;
    return 0;
}

/* The value after "key:" on its line (spaces and quotes trimmed), malloc'd; NULL when absent. */
static char *field(const char *cot, size_t len, const char *key)
{
    char needle[32];
    snprintf(needle, sizeof(needle), "%s:", key);
    const char *p = NULL;
    for (const char *q = cot; q + strlen(needle) <= cot + len; q++)
        if (strncmp(q, needle, strlen(needle)) == 0) {
            p = q + strlen(needle);
            break;
        }
    if (!p)
        return NULL;
    while (p < cot + len && (*p == ' ' || *p == '\''))
        p++;
    const char *e = p;
    while (e < cot + len && *e != '\n')
        e++;
    while (e > p && (e[-1] == ' ' || e[-1] == '\'' || e[-1] == '\r'))
        e--;
    char *v = malloc((size_t)(e - p) + 1);
    if (v)
        memcpy(v, p, (size_t)(e - p)), v[e - p] = 0;
    return v;
}

/* The caption: from "caption:" to "\nduration:" (or "\nkeyscale:", or the end), whitespace collapsed. */
static char *caption_of(const char *cot, size_t len)
{
    const char *p = strstr(cot, "caption:");
    if (!p || p >= cot + len)
        return NULL;
    p += 8;
    const char *e = strstr(p, "\nduration:");
    if (!e || e > cot + len)
        e = strstr(p, "\nkeyscale:");
    if (!e || e > cot + len)
        e = cot + len;
    char *v = malloc((size_t)(e - p) + 1);
    size_t n = 0;
    int space = 1;
    for (const char *q = p; v && q < e; q++) {
        const char ch = *q == '\n' || *q == '\r' ? ' ' : *q;
        if (ch == ' ') {
            if (!space)
                v[n++] = ' ';
            space = 1;
        } else {
            v[n++] = ch;
            space = 0;
        }
    }
    while (v && n > 0 && v[n - 1] == ' ')
        n--;
    if (v)
        v[n] = 0;
    if (v && !*v) {
        free(v);
        return NULL;
    }
    return v;
}

static void take(char **dst, char *v)
{
    if (v && *v && !*dst)
        *dst = v;
    else
        free(v);
}

int pn_ace_lm_parse_cot(const char *t, pn_ace_lm_meta *out, int use_cot_caption)
{
    const char *ts = strstr(t, "<think>"), *te = strstr(t, "</think>");
    const char *cot = ts && te && ts < te ? ts + 7 : t;
    const size_t len = te && te >= cot ? (size_t)(te - cot) : strlen(cot);
    char *bpm = field(cot, len, "bpm"), *dur = field(cot, len, "duration");
    const int bpm_v = bpm ? atoi(bpm) : 0;
    const double dur_v = dur ? atof(dur) : 0;
    free(bpm), free(dur);
    if (bpm_v > 0 && out->bpm <= 0)
        out->bpm = bpm_v;
    if (dur_v > 0 && out->duration_s <= 0)
        out->duration_s = dur_v;
    take(&out->keyscale, field(cot, len, "keyscale"));
    take(&out->timesig, field(cot, len, "timesignature"));
    char *lang = field(cot, len, "language");
    if (lang && *lang && (!out->language || strcmp(out->language, "unknown") == 0)) {
        free(out->language);
        out->language = lang;
    } else {
        free(lang);
    }
    char *cap = use_cot_caption ? caption_of(cot, len) : NULL;
    if (cap) {
        free(out->caption);
        out->caption = cap;
    }
    if (out->duration_s <= 0)
        out->duration_s = 120.0;
    if (out->duration_s > 600)
        out->duration_s = 600.0;
    return bpm_v > 0 || dur_v > 0;
}
