/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   tts.c
 * @brief  The narration driver of tts.h: planning (paragraphs, sentences, normalisation,
 *         phonemes, packing, the waterfall cut) and rendering (per-chunk seeds, trim, pauses,
 *         fades, in-order hand-out). Model-agnostic: the model half is a pn_tts_backend.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "tts.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../audio/audio_post.h"
#include "../text/sentences.h"
#include "../text/text_norm.h"
#include "tts_turns.h"

#ifndef TTS_SESSIONS_RED
#define TTS_SESSIONS_RED 0   /* red mutation for tests/test_tts_sessions.c: 1 = every request shares one session */
#endif

uint64_t pn_tts_chunk_seed(uint64_t seed, int k)
{
    uint64_t z = seed + (uint64_t)k + 0x9E3779B97F4A7C15ull;

    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static double now_s(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* ---- planning ------------------------------------------------------------------------------- */

/* Code points in s[0, len). */
static int cp_count(const char *s, size_t len)
{
    int n = 0;

    for (size_t i = 0; i < len; i++)
        n += ((unsigned char)s[i] & 0xC0) != 0x80;
    return n;
}

/* Byte offset just past the first max code points of s (or its end). */
static size_t cp_prefix(const char *s, int max)
{
    size_t i = 0;
    int n = 0;

    while (s[i]) {
        if (((unsigned char)s[i] & 0xC0) != 0x80 && n++ == max)
            break;
        i++;
    }
    return i;
}

/* Is the symbol at s[i] (UTF-8) one of the class? Returns its byte length, or 0. */
static size_t sym_in(const char *s, size_t i, const char *const *cls)
{
    for (; *cls; cls++) {
        size_t l = strlen(*cls);
        if (strncmp(s + i, *cls, l) == 0)
            return l;
    }
    return 0;
}

/* The reference's waterfall: the byte cut (after a mark, plus a closing ) or ”) within the
 * first `fit` bytes, by class priority; else the last space; else fit (hard). *bare = 1 when
 * no mark was found (a cut between words). */
static size_t waterfall_cut(const char *s, size_t fit, int *bare)
{
    static const char *const ends[] = { "!", ".", "?", "\xE2\x80\xA6", NULL };
    static const char *const mids[] = { ":", ";", NULL };
    static const char *const commas[] = { ",", "\xE2\x80\x94", NULL };
    static const char *const *const classes[] = { ends, mids, commas };
    static const char *const bumps[] = { ")", "\xE2\x80\x9D", NULL };

    for (int c = 0; c < 3; c++) {
        size_t best = 0;
        for (size_t i = 0; i < fit; i++) {
            size_t l = sym_in(s, i, classes[c]);
            if (l && i + l <= fit) {
                size_t z = i + l, b = sym_in(s, z, bumps);
                if (b && z + b <= fit)
                    z += b;
                best = z;
            }
        }
        if (best)
            return best;
    }
    *bare = 1;
    for (size_t i = fit; i > 0; i--)
        if (s[i - 1] == ' ')
            return i - 1 > 0 ? i - 1 : fit;
    return fit;
}

typedef struct {
    pn_tts_chunk *c;
    int n, cap;
    int budget, first, max;   /* phonemes the open chunk may take: grow x the last chunk's, at least first, at most max */
    int grow;
    int sentence_style;       /* pieces of a cut sentence are styled for the sentence */
} chunk_list;

static int push_chunk(chunk_list *l, const char *ps, size_t len, int pause_ms, int style_n)
{
    if (l->n == l->cap) {
        int cap = l->cap ? l->cap * 2 : 16;
        pn_tts_chunk *c = realloc(l->c, sizeof(*c) * (size_t)cap);
        if (!c)
            return -1;
        l->c = c;
        l->cap = cap;
    }
    while (len && ps[0] == ' ')
        ps++, len--;
    while (len && ps[len - 1] == ' ')
        len--;
    if (!len)
        return 0;
    if (!(l->c[l->n].phonemes = strndup(ps, len)))
        return -1;
    l->c[l->n].pause_ms = l->n ? pause_ms : 0;
    l->c[l->n].style_n = style_n;
    l->n++;
    int next = l->grow * cp_count(ps, len);   /* it renders while this one plays (a short cut must not leave a long next) */
    l->budget = next < l->first ? l->first : next > l->max ? l->max : next;
    return 0;
}

/* Packing state: phonemes of the chunk being built, and the pause that will precede it. */
typedef struct {
    char *buf;
    size_t len, cap;
    int pause_ms;
    int style_n;   /* the rest of a cut sentence, alone: its sentence's; else 0 */
} pack_buf;

static int pack_add(pack_buf *p, const char *ps)
{
    size_t need = p->len + strlen(ps) + 2;

    if (need > p->cap) {
        char *b = realloc(p->buf, need * 2);
        if (!b)
            return -1;
        p->buf = b;
        p->cap = need * 2;
    }
    if (p->len)
        p->buf[p->len++] = ' ';
    memcpy(p->buf + p->len, ps, strlen(ps) + 1);
    p->len += strlen(ps);
    return 0;
}

static int pack_flush(chunk_list *l, pack_buf *p)
{
    int rc = p->len ? push_chunk(l, p->buf, p->len, p->pause_ms, p->style_n) : 0;

    p->len = 0;
    p->style_n = 0;
    return rc;
}

static int pause_of(int set, int def)
{
    return set < 0 ? 0 : set ? set : def;
}

/* Research overrides of a low-latency plan (A/B without a rebuild): PN_TTS_LL_FIRST (phonemes, 4-510),
 * PN_TTS_LL_GROW (2-8), PN_TTS_LL_STYLE (0 / 1). */
static void ll_overrides(chunk_list *l)
{
    const char *e;

    if ((e = getenv("PN_TTS_LL_FIRST")) && atoi(e) >= 4 && atoi(e) < l->max)
        l->first = l->budget = atoi(e);
    if ((e = getenv("PN_TTS_LL_GROW")) && atoi(e) >= 2 && atoi(e) <= 8)
        l->grow = atoi(e);
    if ((e = getenv("PN_TTS_LL_STYLE")) && (e[0] == '0' || e[0] == '1') && !e[1])
        l->sentence_style = e[0] == '1';
}

/* One sentence's phonemes into the chunk list: packed with the open chunk if it fits the
 * budget, else a new chunk; one over the budget cut by the waterfall (later pieces get the split
 * pause; a cut between words in a short first chunk gets none beyond the kept quiet). */
static int add_sentence(chunk_list *l, pack_buf *p, const char *ps, int pause_ms)
{
    int n = cp_count(ps, strlen(ps));

    if (n == 0)
        return 0;
    if (p->len && cp_count(p->buf, p->len) + 1 + n <= l->budget) {
        p->style_n = 0;   /* sentences packed together: the chunk's own */
        return pack_add(p, ps);
    }
    if (pack_flush(l, p) != 0)
        return -1;
    p->pause_ms = pause_ms;
    int style_n = l->sentence_style && n > l->budget ? (n < l->max ? n : l->max) : 0;
    while (cp_count(ps, strlen(ps)) > l->budget) {
        int bare = 0, short_cut = l->budget < l->max;
        size_t cut = waterfall_cut(ps, cp_prefix(ps, l->budget), &bare);
        if (push_chunk(l, ps, cut, p->pause_ms, style_n) != 0)
            return -1;
        p->pause_ms = bare && short_cut ? PN_TTS_PAUSE_WORD_MS : PN_TTS_PAUSE_SPLIT_MS;
        ps += cut;
        while (*ps == ' ')
            ps++;
    }
    p->style_n = style_n;
    return pack_add(p, ps);
}

void pn_tts_chunks_free(pn_tts_chunk *c, int n)
{
    for (int i = 0; c && i < n; i++)
        free(c[i].phonemes);
    free(c);
}

int pn_tts_plan(const pn_tts_backend *b, const char *text, const pn_tts_opts *o, pn_tts_chunk **out,
                int *oov_words, char *err, size_t cap)
{
    chunk_list l = { .max = b->max_phonemes };
    pack_buf p = { 0 };
    pn_sentence *s = NULL;
    long ns;
    int norm = o->normalize_text == PN_TTS_NORM_ON ||
               (o->normalize_text == PN_TTS_NORM_DEFAULT && b->normalize_default);
    int para = -1;

    *out = NULL;
    if (!text || !*text)
        return snprintf(err, cap, "no text"), -1;
    if (strlen(text) > PN_TTS_MAX_CHARS)
        return snprintf(err, cap, "text is over %d characters", PN_TTS_MAX_CHARS), -1;
    l.first = l.budget = o->low_latency && b->first_chunk > 0 && b->first_chunk < l.max ? b->first_chunk : l.max;
    l.grow = b->grow > 1 ? b->grow : 2;
    l.sentence_style = l.first < l.max && b->sentence_style;
    if (l.first < l.max)
        ll_overrides(&l);
    if ((ns = pn_split_sentences(text, &s)) < 0)
        return snprintf(err, cap, "out of memory"), -1;
    for (long i = 0; i < ns; i++) {
        char *raw = strndup(text + s[i].start, s[i].end - s[i].start);
        char *t = raw && norm ? pn_text_normalize(raw) : raw;
        char *ps = t ? b->phonemize(b->self, t, o, oov_words) : NULL;
        int pause = s[i].paragraph != para && para >= 0
                        ? pause_of(o->pause_paragraph_ms, PN_TTS_PAUSE_PARAGRAPH_MS)
                        : pause_of(o->pause_sentence_ms, PN_TTS_PAUSE_SENTENCE_MS);
        int rc;

        if (s[i].paragraph != para && pack_flush(&l, &p) != 0)
            ps = (free(ps), NULL);
        para = s[i].paragraph;
        rc = ps ? add_sentence(&l, &p, ps, pause) : -1;
        if (t != raw)
            free(t);
        free(raw);
        free(ps);
        if (rc != 0) {
            pn_tts_chunks_free(l.c, l.n);
            free(p.buf);
            free(s);
            return snprintf(err, cap, "out of memory"), -1;
        }
    }
    free(s);
    if (pack_flush(&l, &p) != 0) {
        pn_tts_chunks_free(l.c, l.n);
        free(p.buf);
        return snprintf(err, cap, "out of memory"), -1;
    }
    free(p.buf);
    if (l.n == 0) {
        free(l.c);
        return snprintf(err, cap, "nothing to say: the text has no readable words"), -1;
    }
    *out = l.c;
    return l.n;
}

/* ---- rendering ------------------------------------------------------------------------------ */

void pn_tts_result_free(pn_tts_result *r)
{
    if (!r)
        return;
    free(r->pcm);
    memset(r, 0, sizeof(*r));
}

/* Trim + fade one chunk, append the pause and it to all, hand the piece out. The quiet kept at
 * both edges (the last piece's tail, this one's lead) counts toward the pause, so the silence a
 * listener hears between two chunks is the pause asked for. *tail carries this chunk's kept
 * tail to the next join. */
static int join_chunk(pn_pcm_buf *all, const float *pcm, size_t n, int rate, int pause_ms, size_t *tail,
                      const pn_tts_progress *pr, pn_tts_chunk_fn on_chunk, void *user, int *stopped)
{
    size_t a, z, first, last, start = all->frames, fade = pn_audio_ms_frames(rate, PN_TTS_FADE_MS);
    size_t pause = pn_audio_ms_frames(rate, pause_ms), quiet;

    pn_audio_trim_span(pcm, n, 1, rate, PN_TTS_SILENCE_DBFS, PN_TTS_KEEP_MS, &a, &z);
    pn_audio_trim_span(pcm, n, 1, rate, PN_TTS_SILENCE_DBFS, 0.0, &first, &last);
    quiet = *tail + (z > a ? first - a : 0);
    if (pn_pcm_append_silence(all, pause > quiet ? pause - quiet : 0) != 0 ||
        (z > a && pn_pcm_append(all, pcm + a, z - a) != 0))
        return -1;
    if (z > a)
        pn_audio_fade(all->data + all->frames - (z - a), z - a, 1, fade, fade);
    *tail = z > a ? z - last : 0;
    if (on_chunk && on_chunk(all->data + start, all->frames - start, rate, pr, user) != 0)
        *stopped = 1;
    return 0;
}

#if TTS_SESSIONS_RED == 1
static void *g_red_session;   /* red: the first request's state, shared by every request after it */
#endif

/* The state one request runs on: its own session (*sess set, freed by the caller), else the model's. */
static int drive_self(const pn_tts_backend *b, void **self, void **sess, char *err, size_t cap)
{
    *sess = NULL;
    *self = b->self;
    if (!b->session_new)
        return 0;
#if TTS_SESSIONS_RED == 1
    if (!g_red_session)
        g_red_session = b->session_new(b->self, err, cap);
    *self = g_red_session;
    return *self ? 0 : -1;
#else
    *sess = b->session_new(b->self, err, cap);
    *self = *sess;
    return *sess ? 0 : -1;
#endif
}

int pn_tts_drive(const pn_tts_backend *b_in, const char *text, const pn_tts_opts *o_in, pn_tts_chunk_fn on_chunk,
                 void *user, pn_tts_result *out, char *err, size_t cap)
{
    pn_tts_opts o = o_in ? *o_in : (pn_tts_opts){ 0 };
    pn_tts_chunk *c = NULL;
    pn_pcm_buf all = { .channels = 1 };
    pn_tts_backend bs = *b_in, *b = &bs;
    double t0 = now_s(), t1, first_out = 0, due;
    size_t tail = 0;
    int n, stopped = 0, rc = 0;
    void *sess;

    memset(out, 0, sizeof(*out));
    out->rate = b->rate;
    if (o.speed == 0)
        o.speed = 1.0f;
    if (o.seed == 0)
        o.seed = (uint64_t)time(NULL) ^ ((uint64_t)(uintptr_t)&o << 16);
    if (b->turns)
        pn_tts_turns_enter(b->turns);
    if (drive_self(b_in, &bs.self, &sess, err, cap) != 0) {
        rc = -1;
        goto done;
    }
    if ((b->begin && b->begin(b->self, &o, err, cap) != 0) ||
        (n = pn_tts_plan(b, text, &o, &c, &out->oov_words, err, cap)) < 0) {
        rc = -1;
        goto done;
    }
    t1 = now_s();
    out->text_s = t1 - t0;
    due = pn_tts_turns_now() + PN_TTS_FIRST_AUDIO_S;
    for (int k = 0; k < n && !stopped; k++) {
        pn_tts_progress pr = { k, n, "synth" };
        float *pcm = NULL;
        size_t np = 0;

        if (b->turns)
            pn_tts_turns_take(b->turns, due);
        double ts = now_s();
        int src = b->synth(b->self, c[k].phonemes, c[k].style_n, &o, pn_tts_chunk_seed(o.seed, k), &pcm, &np, err,
                           cap);
        double tj = now_s();
        if (b->turns)
            pn_tts_turns_give(b->turns);
        if (src != 0) {
            rc = -1;
            break;
        }
        out->synth_s += tj - ts;
        rc = join_chunk(&all, pcm, np, b->rate, c[k].pause_ms, &tail, &pr, on_chunk, user, &stopped);
        if (getenv("PN_TTS_PROFILE") && atoi(getenv("PN_TTS_PROFILE")) > 0)
            fprintf(stderr, "tts profile: chunk %d of %d (%zu B phonemes): text %.1f ms, synth %.1f ms, join + hand-out "
                    "%.1f ms, audio %.2f s\n", k + 1, n, strlen(c[k].phonemes), k ? 0.0 : out->text_s * 1e3,
                    (tj - ts) * 1e3, (now_s() - tj) * 1e3, (double)np / b->rate);
        free(pcm);
        out->chunks++;
        if (rc != 0) {
            snprintf(err, cap, "out of memory");
            break;
        }
        /* the next chunk is due when the listener runs out of the audio handed out so far */
        if (k == 0)
            first_out = pn_tts_turns_now();
        due = first_out + (double)all.frames / b->rate;
    }
    pn_tts_chunks_free(c, n);
done:
    if (sess && b_in->session_free)
        b_in->session_free(sess);
    if (b->turns)
        pn_tts_turns_leave(b->turns);
    if (rc != 0) {
        pn_pcm_free(&all);
        return -1;
    }
    out->pcm = all.data;
    out->n = all.frames;
    out->audio_s = (double)all.frames / b->rate;
    return stopped ? 1 : 0;
}
