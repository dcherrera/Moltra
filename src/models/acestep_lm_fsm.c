/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_lm_fsm.c
 * @brief  The ACE-Step LM's CoT state machine (see acestep_lm_fsm.h).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "acestep_lm_fsm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/bpe_pretokenize.h"
#include "../core/engine.h"
#include "../core/pn_log.h"

#define MASKED (-1e9f)
#define PN_ACE_FSM_MAX_NEXT 1024  /* distinct next tokens of a value set (591 durations at most) */

static const char *const FIELD_NAME[PN_ACE_F_COUNT] = { "bpm:", "caption:", "duration:", "keyscale:", "language:",
                                                         "timesignature:" };

static const char *const LANGS[] = { "ar", "az", "bg", "bn", "ca", "cs", "da", "de", "el", "en", "es", "fa", "fi",
                                     "fr", "he", "hi", "hr", "ht", "hu", "id", "is", "it", "ja", "ko", "la", "lt",
                                     "ms", "ne", "nl", "no", "pa", "pl", "pt", "ro", "ru", "sa", "sk", "sr", "sv",
                                     "sw", "ta", "te", "th", "tl", "tr", "uk", "ur", "vi", "yue", "zh", "unknown" };

int *pn_ace_encode(ft_tokenizer *tok, const char *text, int *n)
{
    *n = 0;
    return ft_get_model_type(tok) == 0 ? pn_bpe_encode(tok, text, n) : ft_encode(tok, text, n);
}

char *pn_ace_decode_token(ft_tokenizer *tok, int id)
{
    const char *s = id >= 0 && id < ft_vocab_size(tok) ? ft_id_to_token(tok, id) : NULL;
    return !s ? NULL : ft_get_model_type(tok) == 0 ? gpt2_bytes_decode(s) : strdup(s);
}

int *pn_ace_fsm_strip(ft_tokenizer *tok, const char *full, const char *prefix, int *n)
{
    int nf = 0, np = 0;
    int *f = pn_ace_encode(tok, full, &nf), *p = pn_ace_encode(tok, prefix, &np);
    int *out = NULL;
    *n = 0;
    if (f && p && nf >= np && memcmp(f, p, sizeof(int) * (size_t)np) == 0) {
        out = malloc(sizeof(int) * (size_t)(nf - np + 1));
        if (out) {
            memcpy(out, f + np, sizeof(int) * (size_t)(nf - np));
            *n = nf - np;
        }
    } else if (f) {
        /* the name merges with the value ("keyscale: C# minor"): tokenize the value part alone */
        free(out);
        out = pn_ace_encode(tok, full + strlen(prefix), n);
    }
    free(f);
    free(p);
    return out;
}

static void seqs_free(pn_ace_seqs *s)
{
    for (int i = 0; i < s->n; i++)
        free(s->v[i].tok);
    free(s->v);
    s->v = NULL;
    s->n = 0;
}

/* Add `<name> <value>\n` as tokens after the name (the space is the value's, as the original tokenizes it). 0 or -1. */
static int add_value(pn_ace_fsm *m, pn_ace_field f, const char *value)
{
    char full[96];
    snprintf(full, sizeof(full), "%s %s\n", FIELD_NAME[f], value);
    pn_ace_seqs *s = &m->vals[f];
    pn_ace_seq *v = realloc(s->v, sizeof(*v) * (size_t)(s->n + 1));
    if (!v)
        return -1;
    s->v = v;
    v[s->n].tok = pn_ace_fsm_strip(m->tok, full, FIELD_NAME[f], &v[s->n].n);
    return v[s->n++].tok ? 0 : -1;
}

static int build_values(pn_ace_fsm *m, pn_ace_field f)
{
    char b[32];
    int rc = 0;
    if (f == PN_ACE_F_BPM || f == PN_ACE_F_DURATION) {
        const int lo = f == PN_ACE_F_BPM ? 30 : 10, hi = f == PN_ACE_F_BPM ? 300 : 600;
        for (int v = lo; !rc && v <= hi; v++)
            snprintf(b, sizeof(b), "%d", v), rc = add_value(m, f, b);
    } else if (f == PN_ACE_F_KEYSCALE) {
        static const char *const notes = "ABCDEFG", *const acc[] = { "", "#", "b", "\xe2\x99\xaf", "\xe2\x99\xad" };
        for (int n = 0; !rc && n < 7; n++)
            for (int a = 0; !rc && a < 5; a++)
                for (int md = 0; !rc && md < 2; md++)
                    snprintf(b, sizeof(b), "%c%s %s", notes[n], acc[a], md ? "minor" : "major"), rc = add_value(m, f, b);
    } else if (f == PN_ACE_F_LANGUAGE) {
        for (size_t i = 0; !rc && i < sizeof(LANGS) / sizeof(LANGS[0]); i++)
            rc = add_value(m, f, LANGS[i]);
    } else if (f == PN_ACE_F_TIMESIG) {
        static const char *const ts[] = { "2", "3", "4", "6" };
        for (int i = 0; !rc && i < 4; i++)
            rc = add_value(m, f, ts[i]);
    }
    return rc;
}

int pn_ace_fsm_init(pn_ace_fsm *m, ft_tokenizer *tok, int vocab)
{
    memset(m, 0, sizeof(*m));
    m->tok = tok;
    m->vocab = vocab;
    int nn = 0;
    int *nl = pn_ace_encode(tok, "\n", &nn);
    m->newline = nl && nn > 0 ? nl[0] : -1;
    free(nl);
    int rc = m->newline < 0;
    for (int f = 0; !rc && f < PN_ACE_F_COUNT; f++) {
        m->name[f].tok = pn_ace_encode(tok, FIELD_NAME[f], &m->name[f].n);
        rc = !m->name[f].tok || m->name[f].n <= 0 || (f != PN_ACE_F_CAPTION && build_values(m, (pn_ace_field)f));
    }
    if (rc) {
        pn_logf("acestep lm: the CoT state machine does not build on this tokenizer\n");
        pn_ace_fsm_free(m);
        return -1;
    }
    pn_ace_fsm_reset(m);
    return 0;
}

void pn_ace_fsm_free(pn_ace_fsm *m)
{
    for (int f = 0; f < PN_ACE_F_COUNT; f++) {
        free(m->name[f].tok);
        seqs_free(&m->vals[f]);
        free(m->forced[f]);
    }
    free(m->acc);
    free(m->inject.tok);
    memset(m, 0, sizeof(*m));
    m->state = PN_ACE_FSM_DISABLED;
}

static void clear_inject(pn_ace_fsm *m)
{
    free(m->inject.tok);
    m->inject.tok = NULL;
    m->inject.n = m->inject_pos = 0;
}

void pn_ace_fsm_reset(pn_ace_fsm *m)
{
    m->state = 2 * PN_ACE_F_BPM;
    m->name_pos = m->n_acc = 0;
    m->caption_pending_newline = m->caption_ending = 0;
    m->n_pending = 0;
    m->pending[0] = 0;
    clear_inject(m);
}

int pn_ace_fsm_force(pn_ace_fsm *m, pn_ace_field f, const char *value)
{
    if (f == PN_ACE_F_CAPTION || !value || !*value)
        return -1;
    free(m->forced[f]);
    m->forced[f] = strdup(value);
    seqs_free(&m->vals[f]);
    return m->forced[f] && add_value(m, f, value) == 0 ? 0 : -1;
}

static int is_value(int s) { return s < PN_ACE_FSM_THINK_END && (s & 1); }
static pn_ace_field field_of(int s) { return (pn_ace_field)(s / 2); }

static int next_name(const pn_ace_fsm *m)
{
    if (m->state >= PN_ACE_FSM_THINK_END)
        return PN_ACE_FSM_CODES;
    const pn_ace_field f = field_of(m->state);
    if (f == PN_ACE_F_BPM && m->skip_caption)
        return 2 * PN_ACE_F_DURATION;
    return f + 1 < PN_ACE_F_COUNT ? 2 * (f + 1) : PN_ACE_FSM_THINK_END;
}

static void only(const pn_ace_fsm *m, float *logits, int keep)
{
    for (int v = 0; v < m->vocab; v++)
        if (v != keep)
            logits[v] = MASKED;
}

void pn_ace_fsm_mask(pn_ace_fsm *m, float *logits)
{
    const int s = m->state;
    if (s >= PN_ACE_FSM_CODES)
        return;
    if (m->inject_pos < m->inject.n) {
        only(m, logits, m->inject.tok[m->inject_pos]);
        return;
    }
    if (s == PN_ACE_FSM_THINK_END) {
        only(m, logits, PN_ACE_TOK_THINK_END);
        return;
    }
    const pn_ace_field f = field_of(s);
    if (!is_value(s) && m->name_pos < m->name[f].n) {
        only(m, logits, m->name[f].tok[m->name_pos]);
        return;
    }
    if (f == PN_ACE_F_CAPTION) {  /* free text: no audio codes */
        for (int v = PN_ACE_TOK_CODE0; v < PN_ACE_TOK_CODE0 + PN_ACE_TOK_CODES && v < m->vocab; v++)
            logits[v] = MASKED;
        return;
    }
    if (m->forced[f]) {  /* the user's value, token by token (consumed by update) */
        char full[96];
        snprintf(full, sizeof(full), "%s %s\n", FIELD_NAME[f], m->forced[f]);
        clear_inject(m);
        m->inject.tok = pn_ace_fsm_strip(m->tok, full, FIELD_NAME[f], &m->inject.n);
        if (m->inject.n > 0) {
            only(m, logits, m->inject.tok[0]);
            return;
        }
    }
    /* the next token of any value sequence that starts with what came so far; none: the line ends */
    const pn_ace_seqs *vs = &m->vals[f];
    int next[PN_ACE_FSM_MAX_NEXT], n = 0;
    float keep[PN_ACE_FSM_MAX_NEXT];
    for (int i = 0; i < vs->n; i++) {
        const pn_ace_seq *q = &vs->v[i];
        if (q->n <= m->n_acc || memcmp(q->tok, m->acc, sizeof(int) * (size_t)m->n_acc) != 0)
            continue;
        int seen = 0;
        for (int j = 0; !seen && j < n; j++)
            seen = next[j] == q->tok[m->n_acc];
        if (!seen && n < PN_ACE_FSM_MAX_NEXT && q->tok[m->n_acc] >= 0 && q->tok[m->n_acc] < m->vocab)
            next[n++] = q->tok[m->n_acc];
    }
    if (n == 0) {
        only(m, logits, m->newline);
        return;
    }
    for (int j = 0; j < n; j++)
        keep[j] = logits[next[j]];
    for (int v = 0; v < m->vocab; v++)
        logits[v] = MASKED;
    for (int j = 0; j < n; j++)
        logits[next[j]] = keep[j];
}

static int field_value_state(const char *name, size_t n)
{
    while (n > 0 && name[n - 1] == ' ')
        n--;
    for (int f = PN_ACE_F_DURATION; f < PN_ACE_F_COUNT; f++)
        if (strlen(FIELD_NAME[f]) - 1 == n && strncmp(FIELD_NAME[f], name, n) == 0)
            return 2 * f + 1;
    return -1;
}

static void enter(pn_ace_fsm *m, int state)
{
    m->state = state;
    m->name_pos = m->n_acc = 0;
}

/* Caption end: text after a new line, gathered until ':' names the next field. */
static void caption_text(pn_ace_fsm *m, int token)
{
    char *t = pn_ace_decode_token(m->tok, token);
    if (!t)
        return;
    const size_t k = strlen(t);
    if (!m->caption_ending) {
        m->caption_pending_newline = 0;
        if (k == 0 || t[0] == ' ' || t[0] == '\t') {  /* a wrapped caption line */
            free(t);
            return;
        }
        m->caption_ending = 1;
        m->n_pending = 0;
    }
    for (size_t i = 0; i < k && m->n_pending < (int)sizeof(m->pending) - 1; i++)
        m->pending[m->n_pending++] = t[i];
    m->pending[m->n_pending] = 0;
    free(t);
    const char *colon = strchr(m->pending, ':');
    const int target = colon ? field_value_state(m->pending, (size_t)(colon - m->pending)) : -1;
    if (target >= 0) {
        enter(m, target);
        m->caption_ending = 0;
        m->n_pending = 0;
        m->pending[0] = 0;
    }
}

void pn_ace_fsm_update(pn_ace_fsm *m, int token)
{
    const int s = m->state;
    if (s >= PN_ACE_FSM_CODES)
        return;
    if (m->inject_pos < m->inject.n) {
        if (++m->inject_pos == m->inject.n) {
            clear_inject(m);
            enter(m, next_name(m));
        }
        return;
    }
    if (m->caption_pending_newline || m->caption_ending) {
        caption_text(m, token);
        return;
    }
    if (s == PN_ACE_FSM_THINK_END) {
        m->state = PN_ACE_FSM_CODES;
        return;
    }
    const pn_ace_field f = field_of(s);
    if (!is_value(s)) {
        if (m->name_pos < m->name[f].n && ++m->name_pos == m->name[f].n)
            enter(m, s + 1);
        return;
    }
    if (f == PN_ACE_F_CAPTION) {
        m->caption_pending_newline = token == m->newline;  /* a wrap or the next field: decided by the next token */
        return;
    }
    if (token == m->newline) {
        enter(m, next_name(m));
        return;
    }
    if (m->n_acc == m->cap_acc) {
        int *a = realloc(m->acc, sizeof(int) * (size_t)(m->cap_acc + 16));
        if (!a)
            return;
        m->acc = a;
        m->cap_acc += 16;
    }
    m->acc[m->n_acc++] = token;
}
