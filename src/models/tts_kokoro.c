/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   tts_kokoro.c
 * @brief  Kokoro as a pn_tts_backend: English G2P (US, or British for "en-gb" and the b*
 *         voices) -> phoneme ids (symbols outside the vocabulary dropped) -> pn_kokoro_synth
 *         with the voice pack's row for the chunk length, on the CPU op table.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../text/g2p_en.h"
#include "kokoro.h"
#include "tts.h"

/* A low-latency request's first chunk: ~1.4 s of speech (Kokoro reads ~17 phonemes a second). */
#define KK_FIRST_CHUNK 24
/* Each next chunk at most 4x the last: the K80 renders ~13 s of speech, the Mac CPU ~9 s, in the 1.4 s the first plays
 * (fewer cuts than 2x: every cut costs prosody). */
#define KK_GROW 4
/* A piece of a cut sentence takes the voice pack row of the whole sentence: the plain render's style (G2 on the K80,
 * 200 lines: chunk rows 2.26 % WER, sentence rows 1.69 %, plain 1.64 %). */
#define KK_SENTENCE_STYLE 1

typedef struct {
    pn_kokoro *m;
    char *path;
    pn_g2p *g2p[2];       /* US, GB (loaded on first use) */
    float *pack;          /* the request's voice pack [510][256] */
    int british;          /* the request's lexicon */
    const char **names;
} kk_tts;

static int kk_begin(void *self, const pn_tts_opts *o, char *err, size_t cap)
{
    kk_tts *k = self;
    const char *voice = o->voice && *o->voice ? o->voice : "af_heart";

    if (o->speed < 0.5f || o->speed > 2.0f)
        return snprintf(err, cap, "speed must be between 0.5 and 2.0"), -1;
    if (pn_kokoro_voice_pack(k->m, voice, k->pack, err, cap) != 0)
        return -1;
    if (o->lang && *o->lang) {
        if (strcmp(o->lang, "en-us") != 0 && strcmp(o->lang, "en-gb") != 0)
            return snprintf(err, cap, "language %s is not supported (en-us, en-gb)", o->lang), -1;
        k->british = strcmp(o->lang, "en-gb") == 0;
    } else {
        k->british = voice[0] == 'b';
    }
    if (!k->g2p[k->british] &&
        !(k->g2p[k->british] = pn_g2p_load(k->path, k->british, PN_G2P_FALLBACK_AUTO, err, cap)))
        return -1;
    return 0;
}

static char *kk_phonemize(void *self, const char *sentence, const pn_tts_opts *o, int *oov)
{
    kk_tts *k = self;
    pn_g2p_stats st = { 0 };
    char *ps;

    (void)o;
    ps = pn_g2p_phonemize(k->g2p[k->british], sentence, &st);
    *oov += st.oov_words;
    return ps;
}

static int kk_synth(void *self, const char *ps, int style_n, const pn_tts_opts *o, uint64_t seed, float **pcm,
                    size_t *n, char *err, size_t cap)
{
    kk_tts *k = self;
    int ids[PN_KOKORO_MAX_IDS], nid = pn_kokoro_phoneme_ids(k->m, ps, ids, PN_KOKORO_MAX_IDS - 2);
    pn_kokoro_out out;
    int row = (style_n > nid ? (style_n < PN_KOKORO_VOICE_ROWS ? style_n : PN_KOKORO_VOICE_ROWS) : nid) - 1;

    if (nid == 0) {
        *pcm = NULL;
        *n = 0;
        return 0;
    }
    if (pn_kokoro_synth(k->m, ids, nid, k->pack + (size_t)row * PN_KOKORO_STYLE, o->speed, seed, &out, err,
                        cap) != 0)
        return -1;
    *pcm = out.pcm;
    *n = out.samples;
    out.pcm = NULL;
    pn_kokoro_out_free(&out);
    return 0;
}

static int kk_voices(void *self, const char ***ids, size_t *n)
{
    kk_tts *k = self;

    *ids = k->names;
    *n = (size_t)pn_kokoro_voice_count(k->m);
    return 0;
}

static void kk_close(void *self)
{
    kk_tts *k = self;

    pn_g2p_free(k->g2p[0]);
    pn_g2p_free(k->g2p[1]);
    pn_kokoro_free(k->m);
    free(k->pack);
    free(k->names);
    free(k->path);
    free(k);
}

pn_tts_backend *pn_tts_kokoro_backend(const char *path, const struct pn_voc_ops *ops, char *err, size_t cap)
{
    kk_tts *k = calloc(1, sizeof(*k));
    pn_tts_backend *b = calloc(1, sizeof(*b));
    int nv;

    if (!k || !b || !(k->path = strdup(path)) ||
        !(k->pack = malloc(sizeof(float) * PN_KOKORO_VOICE_ROWS * PN_KOKORO_STYLE))) {
        snprintf(err, cap, "out of memory");
        goto fail;
    }
    if (!(k->m = pn_kokoro_load(path, ops ? ops : pn_voc_ops_cpu(), err, cap)))
        goto fail;
    nv = pn_kokoro_voice_count(k->m);
    if (!(k->names = malloc(sizeof(char *) * (size_t)(nv > 0 ? nv : 1)))) {
        snprintf(err, cap, "out of memory");
        goto fail;
    }
    for (int i = 0; i < nv; i++)
        k->names[i] = pn_kokoro_voice_name(k->m, i);
    *b = (pn_tts_backend){ .self = k, .rate = PN_KOKORO_RATE, .max_phonemes = PN_KOKORO_MAX_IDS - 2,
                           .normalize_default = 1, .first_chunk = KK_FIRST_CHUNK, .grow = KK_GROW,
                           .sentence_style = KK_SENTENCE_STYLE,
                           .on_die = ops && strcmp(ops->name, "cpu") != 0,
                           .begin = kk_begin, .phonemize = kk_phonemize,
                           .synth = kk_synth, .close = kk_close, .voices = kk_voices };
    return b;
fail:
    if (k)
        kk_close(k);
    free(b);
    return NULL;
}
