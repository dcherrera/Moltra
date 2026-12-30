/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   tts_qwen3tts.c
 * @status complete
 * @issues None
 * @todo   - [ ] cloned voices (pn_tts_opts.voice_data) once the consent-carrying .voice file exists (M4)
 * @brief  Qwen3-TTS as a pn_tts_backend over a model pn_load opened (model->tts): the driver's chunks are
 *         sentences of plain text (no phonemes); each renders as talker + code predictor frames (on the die
 *         when K3 attached it) through the codec, 24 kHz mono.
 *
 * Voices are x-vector-only: id "default" or another id names <voices dir>/<id>.xvec, f32
 * [spk.dim] in host order, where the voices dir is $PN_Q3T_VOICES or "<model path>.voices". Only those
 * vetted files speak: a clip is never encoded here (voice cloning needs a recorded consent).
 * A chunk renders with sampling (the model's settings) at the driver's per-chunk seed, capped at
 * Q3T_TTS_FRAMES_PER_CHAR frames per character (plus a floor): greedy and sampled runs alike can run on
 * past the text on a short line.
 */
#include <dirent.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/engine.h"
#include "qwen3tts_codec.h"
#include "qwen3tts_model.h"
#include "qwen3tts_talker.h"
#include "tts.h"

#define Q3T_TTS_RATE 24000
#define Q3T_TTS_CHUNK_CHARS 400        /* a chunk's text budget (the driver packs whole sentences up to it) */
#define Q3T_TTS_FRAMES_PER_CHAR 2      /* 12.5 frames/s: 2 per character is 0.16 s, well over speech rate */
#define Q3T_TTS_FRAMES_FLOOR 40
#define Q3T_TTS_MAX_VOICES 64
#define Q3T_TTS_ID_MAX 64

typedef struct {
    pn_model *m;
    const pn_q3tts_model *tm;
    char dir[1024];
    float *xvec;                       /* the request's voice (begin) */
    char *ids[Q3T_TTS_MAX_VOICES];
    size_t n_ids;
} q3t_tts;

/* From the stored bytes, never a float value: under -ffast-math the compiler may assume a float is finite. */
static int finite_at(const void *p)
{
    uint32_t u;
    memcpy(&u, p, sizeof(u));
    return ((u >> 23) & 0xFFu) != 0xFFu;
}

static int valid_id(const char *id)
{
    size_t n = strlen(id);
    if (n == 0 || n >= Q3T_TTS_ID_MAX || id[0] == '.')
        return 0;
    for (size_t i = 0; i < n; i++)
        if (!((id[i] >= 'a' && id[i] <= 'z') || (id[i] >= 'A' && id[i] <= 'Z') || (id[i] >= '0' && id[i] <= '9') ||
              id[i] == '_' || id[i] == '-'))
            return 0;
    return 1;
}

/* <dir>/<id>.xvec, exactly spk.dim finite floats. 0, or -1 with a reason. */
static int read_voice(const q3t_tts *s, const char *id, float *out, char *err, size_t cap)
{
    char path[1100];
    const int d = s->tm->spk.dim;
    if (!valid_id(id))
        return snprintf(err, cap, "bad voice id \"%s\"", id), -1;
    snprintf(path, sizeof(path), "%s/%s.xvec", s->dir, id);
    FILE *f = fopen(path, "rb");
    if (!f)
        return snprintf(err, cap, "no voice \"%s\" (%s)", id, path), -1;
    size_t got = fread(out, sizeof(float), (size_t)d, f);
    int extra = fgetc(f) != EOF;
    fclose(f);
#if defined(PN_Q3T_TTS_RED) && PN_Q3T_TTS_RED == 1   /* red: the size is not checked */
    (void)extra;
    if (got == 0)
#else
    if (got != (size_t)d || extra)
#endif
        return snprintf(err, cap, "voice \"%s\": not %d floats", id, d), -1;
    for (int i = 0; i < d; i++)
        if (!finite_at(out + i))
            return snprintf(err, cap, "voice \"%s\": a value is not finite", id), -1;
    return 0;
}

static int q3_begin(void *self, const pn_tts_opts *o, char *err, size_t cap)
{
    q3t_tts *s = self;
    if (o->voice_data || o->voice_len)
        return snprintf(err, cap, "cloned voices need a consent record (.voice, not built yet)"), -1;
    if (o->voice && strchr(o->voice, ','))
        return snprintf(err, cap, "voice mixes are not supported by Qwen3-TTS"), -1;
    if (!s->xvec && !(s->xvec = malloc(sizeof(float) * (size_t)s->tm->spk.dim)))
        return snprintf(err, cap, "out of memory"), -1;
    return read_voice(s, o->voice && o->voice[0] ? o->voice : "default", s->xvec, err, cap);
}

/* The chunk text is the sentence itself; no out-of-vocabulary words. */
static char *q3_phonemize(void *self, const char *sentence, const pn_tts_opts *o, int *oov)
{
    (void)self;
    (void)o;
    (void)oov;
    return strdup(sentence);
}

static const char *lang_of(const pn_tts_opts *o)
{
    return !o->lang || strncmp(o->lang, "en", 2) == 0 ? "english" : o->lang;
}

static int q3_synth(void *self, const char *text, int style_n, const pn_tts_opts *o, uint64_t seed, float **pcm,
                    size_t *n, char *err, size_t cap)
{
    (void)style_n;   /* one voice prompt for every chunk */
    q3t_tts *s = self;
    const pn_q3tts_model *tm = s->tm;
    int *codes = NULL, frames = 0, cap_frames = Q3T_TTS_FRAMES_FLOOR + Q3T_TTS_FRAMES_PER_CHAR * (int)strlen(text);
    if (cap_frames > tm->max_frames)
        cap_frames = tm->max_frames;
    pn_q3tts_gen_opts g = { .text = text, .lang = lang_of(o), .xvec = s->xvec, .seed = seed, .max_frames = cap_frames };
    *pcm = NULL;
    *n = 0;
    if (pn_q3tts_generate(s->m, &g, &codes, &frames, err, cap) != 0)
        return -1;
    const size_t ns = (size_t)frames * (size_t)pn_q3tts_codec_upsample(&tm->codec);
    float *out = frames > 0 ? calloc(ns, sizeof(float)) : NULL;
    if (frames > 0 && (!out || pn_q3tts_codec_decode_chunked(tm->ops, &tm->codec, codes, frames, Q3C_CHUNK,
                                                             Q3C_LEFT_CONTEXT, out) != 0)) {
        free(out);
        free(codes);
        return snprintf(err, cap, out ? "codec decode failed" : "out of memory"), -1;
    }
    free(codes);
    *pcm = out;
    *n = ns;
    return 0;
}

static int cmp_str(const void *a, const void *b)
{
    return strcmp(*(char *const *)a, *(char *const *)b);
}

static int q3_voices(void *self, const char ***ids, size_t *n)
{
    q3t_tts *s = self;
    char why[256];
    float *probe = malloc(sizeof(float) * (size_t)s->tm->spk.dim);   /* only voices that would speak are listed */
    DIR *d = probe ? opendir(s->dir) : NULL;
    struct dirent *e;
    for (size_t i = 0; i < s->n_ids; i++)
        free(s->ids[i]);
    s->n_ids = 0;
    while (d && (e = readdir(d)) != NULL && s->n_ids < Q3T_TTS_MAX_VOICES) {
        size_t len = strlen(e->d_name);
        if (len <= 5 || strcmp(e->d_name + len - 5, ".xvec") != 0)
            continue;
        char *id = strndup(e->d_name, len - 5);
        if (id && valid_id(id) && read_voice(s, id, probe, why, sizeof(why)) == 0)
            s->ids[s->n_ids++] = id;
        else
            free(id);
    }
    if (d)
        closedir(d);
    free(probe);
    qsort(s->ids, s->n_ids, sizeof(char *), cmp_str);
    *ids = (const char **)s->ids;
    *n = s->n_ids;
    return 0;
}

static void q3_close(void *self)
{
    q3t_tts *s = self;
    for (size_t i = 0; i < s->n_ids; i++)
        free(s->ids[i]);
    free(s->xvec);
    free(s);
}

pn_tts_backend *pn_tts_qwen3tts_backend(struct pn_model *m, char *err, size_t cap)
{
    if (!m || !m->tts)
        return snprintf(err, cap, "not a Qwen3-TTS model"), NULL;
    q3t_tts *s = calloc(1, sizeof(*s));
    pn_tts_backend *b = calloc(1, sizeof(*b));
    if (!s || !b) {
        free(s);
        free(b);
        return snprintf(err, cap, "out of memory"), NULL;
    }
    const char *env = getenv("PN_Q3T_VOICES");
    s->m = m;
    s->tm = m->tts;
    if (env && env[0])
        snprintf(s->dir, sizeof(s->dir), "%s", env);
    else
        snprintf(s->dir, sizeof(s->dir), "%s.voices", m->path ? m->path : ".");
    *b = (pn_tts_backend){ .self = s, .rate = Q3T_TTS_RATE, .max_phonemes = Q3T_TTS_CHUNK_CHARS,
                           .normalize_default = 1, .begin = q3_begin, .phonemize = q3_phonemize,
                           .synth = q3_synth, .voices = q3_voices, .close = q3_close };
    return b;
}
