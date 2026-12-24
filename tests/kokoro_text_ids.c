/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   kokoro_text_ids.c
 * @brief  A text set -> Kokoro phoneme-id chunks, planned exactly as the narration driver does
 *         (run by hand: needs the model):
 *           kokoro_text_ids <kokoro.gguf> <texts.tsv> [--raw-text]
 *         texts.tsv lines "<id>\t<text>"; prints "<id>_<k>\t<ids>" per chunk (the input of
 *         tts_refdump and kokoro_ref_check), and the out-of-vocabulary word count on stderr.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/models/kokoro.h"
#include "../src/models/tts.h"
#include "../src/text/g2p_en.h"

static char *phonemize(void *self, const char *s, const pn_tts_opts *o, int *oov)
{
    pn_g2p_stats st = { 0 };
    char *ps = pn_g2p_phonemize(self, s, &st);

    (void)o;
    *oov += st.oov_words;
    return ps;
}

int main(int argc, char **argv)
{
    char err[256], line[65536];
    pn_kokoro *m;
    pn_g2p *g;
    pn_tts_opts o = { 0 };
    FILE *in;
    int oov = 0, chunks = 0;

    if (argc < 3) {
        fprintf(stderr, "usage: %s <kokoro.gguf> <texts.tsv> [--raw-text]\n", argv[0]);
        return 2;
    }
    if (argc > 3 && strcmp(argv[3], "--raw-text") == 0)
        o.normalize_text = PN_TTS_NORM_OFF;
    if (!(m = pn_kokoro_load(argv[1], pn_voc_ops_cpu(), err, sizeof(err))) ||
        !(g = pn_g2p_load(argv[1], 0, PN_G2P_FALLBACK_AUTO, err, sizeof(err)))) {
        fprintf(stderr, "load: %s\n", err);
        return 1;
    }
    pn_tts_backend b = { .self = g, .rate = PN_KOKORO_RATE, .max_phonemes = PN_KOKORO_MAX_IDS - 2,
                         .normalize_default = 1, .phonemize = phonemize };
    if (!(in = fopen(argv[2], "r"))) {
        fprintf(stderr, "cannot open %s\n", argv[2]);
        return 1;
    }
    while (fgets(line, sizeof(line), in)) {
        char *tab = strchr(line, '\t');
        pn_tts_chunk *c;
        int n;

        if (!tab)
            continue;
        *tab = 0;
        tab[1 + strcspn(tab + 1, "\r\n")] = 0;
        if ((n = pn_tts_plan(&b, tab + 1, &o, &c, &oov, err, sizeof(err))) < 0) {
            fprintf(stderr, "%s: %s\n", line, err);
            continue;
        }
        for (int k = 0; k < n; k++) {
            int ids[PN_KOKORO_MAX_IDS], ni = pn_kokoro_phoneme_ids(m, c[k].phonemes, ids, PN_KOKORO_MAX_IDS - 2);
            printf("%s_%d\t", line, k);
            for (int i = 0; i < ni; i++)
                printf(i ? " %d" : "%d", ids[i]);
            printf("\n");
            chunks++;
        }
        pn_tts_chunks_free(c, n);
    }
    fclose(in);
    fprintf(stderr, "%d chunks, %d out-of-vocabulary words\n", chunks, oov);
    pn_g2p_free(g);
    pn_kokoro_free(m);
    return 0;
}
