/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   g2p_samples_check.c
 * @brief  G2P against reference phoneme strings (run by hand: needs the model's lexicons):
 *           g2p_samples_check <kokoro.gguf> <pairs.tsv>
 *         pairs.tsv lines "<text>\t<reference phonemes>". Prints each line that differs, the
 *         exact-match count and the character (code point) error rate over all lines.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/text/g2p_en.h"
#include "../src/text/text_norm.h"

static int cps(const char *s, unsigned *out, int cap)
{
    int n = 0;
    const unsigned char *u = (const unsigned char *)s;
    while (*u && n < cap) {
        unsigned cp;
        int len = *u < 0x80 ? 1 : (*u & 0xE0) == 0xC0 ? 2 : (*u & 0xF0) == 0xE0 ? 3 : 4;
        cp = len == 1 ? *u : len == 2 ? (*u & 0x1Fu) << 6 | (u[1] & 0x3Fu) :
             len == 3 ? (*u & 0x0Fu) << 12 | (u[1] & 0x3Fu) << 6 | (u[2] & 0x3Fu) :
             (*u & 0x07u) << 18 | (u[1] & 0x3Fu) << 12 | (u[2] & 0x3Fu) << 6 | (u[3] & 0x3Fu);
        out[n++] = cp;
        u += len;
    }
    return n;
}

static int edit_distance(const unsigned *a, int na, const unsigned *b, int nb)
{
    int *prev = malloc(sizeof(int) * (size_t)(nb + 1)), *cur = malloc(sizeof(int) * (size_t)(nb + 1)), r;
    for (int j = 0; j <= nb; j++)
        prev[j] = j;
    for (int i = 1; i <= na; i++) {
        cur[0] = i;
        for (int j = 1; j <= nb; j++) {
            int best = prev[j - 1] + (a[i - 1] != b[j - 1]);
            if (prev[j] + 1 < best) best = prev[j] + 1;
            if (cur[j - 1] + 1 < best) best = cur[j - 1] + 1;
            cur[j] = best;
        }
        memcpy(prev, cur, sizeof(int) * (size_t)(nb + 1));
    }
    r = prev[nb];
    free(prev);
    free(cur);
    return r;
}

int main(int argc, char **argv)
{
    char err[256], line[8192];
    pn_g2p *g;
    FILE *in;
    int lines = 0, exact = 0;
    long errors = 0, total = 0;
    pn_g2p_stats st = { 0 };
    static unsigned a[8192], b[8192];

    if (argc != 3) {
        fprintf(stderr, "usage: %s <kokoro.gguf> <pairs.tsv>\n", argv[0]);
        return 2;
    }
    g = pn_g2p_load(argv[1], 0, PN_G2P_FALLBACK_AUTO, err, sizeof(err));
    in = fopen(argv[2], "r");
    if (!g || !in) {
        fprintf(stderr, "load: %s\n", g ? "cannot read pairs" : err);
        return 1;
    }
    while (fgets(line, sizeof(line), in)) {
        char *tab = strchr(line, '\t'), *norm, *ps;
        int na, nb, d;

        if (!tab)
            continue;
        *tab = 0;
        tab[1 + strcspn(tab + 1, "\r\n")] = 0;
        norm = pn_text_normalize(line);
        ps = pn_g2p_phonemize(g, norm, &st);
        na = cps(ps, a, 8192);
        nb = cps(tab + 1, b, 8192);
        d = edit_distance(a, na, b, nb);
        lines++;
        exact += d == 0;
        errors += d;
        total += nb;
        if (d)
            printf("DIFF (%d)\n  text: %s\n  ours: %s\n  ref:  %s\n", d, line, ps, tab + 1);
        free(norm);
        free(ps);
    }
    printf("%d lines, %d exact, character error rate %.2f %% (%ld / %ld); words %d, oov %d\n", lines, exact,
           total ? 100.0 * errors / total : 0.0, errors, total, st.words, st.oov_words);
    pn_g2p_free(g);
    return 0;
}
