/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_tts_driver.c
 * @brief  The narration driver (src/models/tts.c) on a fake backend, no model: packing under
 *         the phoneme limit, paragraphs never packed together, the waterfall cut, pauses
 *         (sentence / paragraph / split / custom / none), the per-chunk seed rule, the streamed
 *         pieces equal the result, a stop from the callback, fades at the chunk edges, errors.
 *
 * The fake reads each sentence as its own lower-cased characters (one phoneme per byte) and
 * renders a chunk as 100 ms silence, 10 ms of tone per phoneme, 100 ms silence.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "audio_check.h"
#include "../src/models/tts.h"

#define RATE 24000
#define MS(x) ((size_t)((x) * RATE / 1000))

typedef struct {
    char got[64][600];     /* phonemes per synth call */
    uint64_t seeds[64];
    int calls;
} fake;

static char *fake_phonemize(void *self, const char *s, const pn_tts_opts *o, int *oov)
{
    char *p = strdup(s);

    (void)self, (void)o;
    for (char *q = p; q && *q; q++) {
        *q = (char)tolower((unsigned char)*q);
        if (*q == 'x')
            ++*oov;  /* "x" counts as an unknown word, to see the count carried */
    }
    return p;
}

static int fake_synth(void *self, const char *ps, int style_n, const pn_tts_opts *o, uint64_t seed, float **pcm,
                      size_t *n, char *err, size_t cap)
{
    fake *f = self;
    size_t len = strlen(ps), tone = MS(10) * len, total = MS(100) * 2 + tone;

    (void)style_n, (void)o, (void)err, (void)cap;
    if (f->calls < 64) {
        snprintf(f->got[f->calls], sizeof(f->got[0]), "%s", ps);
        f->seeds[f->calls] = seed;
    }
    f->calls++;
    *pcm = calloc(total, sizeof(float));
    for (size_t i = 0; i < total; i++)
        (*pcm)[i] = 0.002f; /* a hum under the silence threshold: unfaded edges show it */
    for (size_t i = 0; i < tone; i++) { /* 5 ms ramps: the tone itself never clicks */
        double ramp = fmin(1.0, fmin((double)i, (double)(tone - 1 - i)) / (double)MS(5));
        (*pcm)[MS(100) + i] = 0.002f + (float)(0.5 * ramp * sin(2 * M_PI * 440.0 * (double)i / RATE));
    }
    *n = total;
    return 0;
}

static pn_tts_backend make(fake *f, int max)
{
    memset(f, 0, sizeof(*f));
    return (pn_tts_backend){ .self = f, .rate = RATE, .max_phonemes = max, .phonemize = fake_phonemize,
                             .synth = fake_synth };
}

/* Concatenation of the streamed pieces (checked against the result). */
typedef struct {
    float *pcm;
    size_t n;
    int pieces, stop_at;
    int unfaded;   /* pieces whose first or last sample is not faded to ~0 */
} sink;

static int on_piece(const float *pcm, size_t n, int rate, const pn_tts_progress *p, void *user)
{
    sink *s = user;

    (void)rate;
    s->pcm = realloc(s->pcm, sizeof(float) * (s->n + n));
    memcpy(s->pcm + s->n, pcm, sizeof(float) * n);
    s->n += n;
    s->pieces++;
    if (fabsf(pcm[n - 1]) > 2e-4f || fabsf(pcm[0]) > 2e-4f)
        s->unfaded++;
    return s->stop_at >= 0 && p->k == s->stop_at;
}

static void plan_case_first(const char *name, int max, int first, const char *text, const pn_tts_opts *o, int want_n,
                            const char *const *want_ps, const int *want_pause)
{
    fake f;
    pn_tts_backend b = make(&f, max);
    b.first_chunk = first;
    pn_tts_chunk *c = NULL;
    char err[256] = "";
    int oov = 0, n = pn_tts_plan(&b, text, o, &c, &oov, err, sizeof(err));

    CHECK(n == want_n, "%s: %d chunks, want %d (%s)", name, n, want_n, err);
    for (int i = 0; i < n && i < want_n; i++) {
        CHECK(strcmp(c[i].phonemes, want_ps[i]) == 0, "%s: chunk %d \"%s\", want \"%s\"", name, i, c[i].phonemes,
              want_ps[i]);
        CHECK(c[i].pause_ms == want_pause[i], "%s: chunk %d pause %d, want %d", name, i, c[i].pause_ms,
              want_pause[i]);
        CHECK((int)strlen(c[i].phonemes) <= max, "%s: chunk %d over the limit", name, i);
    }
    pn_tts_chunks_free(c, n);
}

/* A low-latency plan with the backend's grow and sentence_style; want_style = each chunk's style_n. */
static void plan_case_ll(const char *name, int first, int grow, int style, const char *text, int want_n,
                         const char *const *want_ps, const int *want_style)
{
    fake f;
    pn_tts_backend b = make(&f, 510);
    pn_tts_opts fast = { .low_latency = 1 };
    b.first_chunk = first;
    b.grow = grow;
    b.sentence_style = style;
    pn_tts_chunk *c = NULL;
    char err[256] = "";
    int oov = 0, n = pn_tts_plan(&b, text, &fast, &c, &oov, err, sizeof(err));

    CHECK(n == want_n, "%s: %d chunks, want %d (%s)", name, n, want_n, err);
    for (int i = 0; i < n && i < want_n; i++) {
        CHECK(strcmp(c[i].phonemes, want_ps[i]) == 0, "%s: chunk %d \"%s\", want \"%s\"", name, i, c[i].phonemes,
              want_ps[i]);
        CHECK(c[i].style_n == want_style[i], "%s: chunk %d style %d, want %d", name, i, c[i].style_n, want_style[i]);
    }
    pn_tts_chunks_free(c, n);
}

static void plan_case(const char *name, int max, const char *text, const pn_tts_opts *o, int want_n,
                      const char *const *want_ps, const int *want_pause)
{
    plan_case_first(name, max, 0, text, o, want_n, want_ps, want_pause);
}

/* Low latency: a first chunk of at most first_chunk phonemes, each next one at most twice the one before (at least
 * first_chunk, at most the limit). */
static void test_plan_low_latency(void)
{
    pn_tts_opts fast = { .low_latency = 1 }, d = { 0 };

    {
        /* cuts between words at 8, then 12 (twice 6), then 18; a cut between words adds no pause */
        const char *ps[] = { "aaaaaa", "bb cccccc", "dddddddddddd eeee." };
        const int pz[] = { 0, 0, 0 };
        plan_case_first("fast words", 510, 8, "Aaaaaa bb cccccc dddddddddddd eeee.", &fast, 3, ps, pz);
    }
    {
        /* a comma inside the first budget is the cut (the split pause after it) */
        const char *ps[] = { "hello,", "two three", "four five." };
        const int pz[] = { 0, 120, 0 };
        plan_case_first("fast comma", 510, 12, "Hello, two three four five.", &fast, 3, ps, pz);
    }
    {
        /* short sentences: packed under 9, then 18 (twice 9), then 28 */
        const char *ps[] = { "a b. c d.", "e f. g h. i j.", "k l. m n." };
        const int pz[] = { 0, 300, 300 };
        plan_case_first("fast growth", 510, 9, "A b. C d. E f. G h. I j. K l. M n.", &fast, 3, ps, pz);
    }
    {
        /* a short chunk keeps the next one short (twice 1 is under 6: 6); at the limit a cut is the plain waterfall
         * (split pause) */
        const char *ps[] = { "aaaaa", "bbbbbbbbbb", "b", "cccccc", "cccc dddd." };
        const int pz[] = { 0, 0, 0, 120, 0 };
        plan_case_first("fast at the limit", 12, 6, "Aaaaa bbbbbbbbbbb cccccccccc dddd.", &fast, 5, ps, pz);
    }
    {
        /* off: no low_latency, or a model without a first chunk, plans as before */
        const char *ps[] = { "aaaaaa bb cccccc dddddddddddd eeee." };
        const int pz[] = { 0 };
        plan_case_first("fast off", 510, 8, "Aaaaaa bb cccccc dddddddddddd eeee.", &d, 1, ps, pz);
        plan_case_first("no first chunk", 510, 0, "Aaaaaa bb cccccc dddddddddddd eeee.", &fast, 1, ps, pz);
    }
    {
        /* grow 5: 8, then up to 30 (five times 6): two chunks; styles are the chunks' own */
        const char *ps[] = { "aaaaaa", "bb cccccc dddddddddddd eeee." };
        const int st[] = { 0, 0 };
        plan_case_ll("grow 5", 8, 5, 0, "Aaaaaa bb cccccc dddddddddddd eeee.", 2, ps, st);
    }
    {
        /* sentence style: every piece of the cut sentence (35 phonemes) is styled for it; a sentence packed after
         * the rest of it makes that chunk its own again; a whole short sentence keeps its own */
        const char *ps[] = { "aaaaaa", "bb cccccc dddddddddddd eeee.", "ff. g." };
        const int st[] = { 35, 35, 0 };
        plan_case_ll("sentence style", 8, 5, 1, "Aaaaaa bb cccccc dddddddddddd eeee. Ff. G.", 3, ps, st);
        const char *ps2[] = { "aaaaaa", "bb cccccc dddddddddddd eeee. ff." };
        const int st2[] = { 35, 0 };
        plan_case_ll("sentence style packed", 8, 6, 1, "Aaaaaa bb cccccc dddddddddddd eeee. Ff.", 2, ps2, st2);
    }
}

static void test_plan(void)
{
    pn_tts_opts d = { 0 }, custom = { .pause_sentence_ms = 50, .pause_paragraph_ms = 900 },
                none = { .pause_sentence_ms = -1, .pause_paragraph_ms = -1 };

    {
        const char *ps[] = { "hello there. how are you?" };
        const int pz[] = { 0 };
        plan_case("packed", 510, "Hello there. How are you?", &d, 1, ps, pz);
    }
    {
        const char *ps[] = { "one two. three four.", "five six." };
        const int pz[] = { 0, 300 };
        plan_case("limit", 20, "One two. Three four. Five six.", &d, 2, ps, pz);
    }
    {
        const char *ps[] = { "a b.", "c d." };
        const int pz[] = { 0, 700 };
        plan_case("paragraph", 510, "A b.\n\nC d.", &d, 2, ps, pz);
        plan_case("custom pauses", 510, "A b.\n\nC d.", &custom, 2, ps, (const int[]){ 0, 900 });
        plan_case("no pauses", 510, "A b.\n\nC d.", &none, 2, ps, (const int[]){ 0, 0 });
    }
    {
        /* 31 symbols at limit 20: ";" beats "," (the waterfall order); the rest is cut again */
        const char *ps[] = { "one, two;", "three four,", "five six." };
        const int pz[] = { 0, 120, 120 };
        plan_case("waterfall", 20, "One, two; three four, five six.", &d, 3, ps, pz);
    }
    {
        const char *ps[] = { "aaaa bbbb", "cccc dddd", "eeee." };
        const int pz[] = { 0, 120, 120 };
        plan_case("space cut", 10, "Aaaa bbbb cccc dddd eeee.", &d, 3, ps, pz);
    }
    {
        const char *ps[] = { "abcdefgh", "ijkl." };
        const int pz[] = { 0, 120 };
        plan_case("hard cut", 8, "Abcdefghijkl.", &d, 2, ps, pz);
    }
}

/* Runs of quiet 10 ms windows (RMS at or under -50 dBFS, the trim threshold) between loud ones:
 * the pauses a listener hears. */
static size_t quiet_gaps(const float *x, size_t n, size_t *gaps, size_t max)
{
    size_t w = MS(10), ng = 0, end = 0;
    int seen = 0;

    for (size_t lo = 0; lo + w <= n; lo += w) {
        double s = 0;
        for (size_t i = lo; i < lo + w; i++)
            s += (double)x[i] * x[i];
        if (sqrt(s / (double)w) <= 0.0031623)
            continue;
        if (seen && lo > end && ng < max)
            gaps[ng++] = lo - end;
        seen = 1;
        end = lo + w;
    }
    return ng;
}

static void test_render(void)
{
    fake f;
    pn_tts_backend b = make(&f, 20);
    pn_tts_opts o = { .seed = 42 };
    pn_tts_result r, r2;
    sink s = { .stop_at = -1 };
    char err[256] = "";
    const char *text = "One two. Three four. Five six.\n\nXylophone.";
    size_t want;
    int rc = pn_tts_drive(&b, text, &o, on_piece, &s, &r, err, sizeof(err));

    CHECK(rc == 0 && r.chunks == 3 && f.calls == 3, "render: rc %d chunks %d calls %d (%s)", rc, r.chunks, f.calls,
          err);
    CHECK(r.oov_words == 2, "render: oov %d, want 2 (six, xylophone)", r.oov_words);
    for (int k = 0; k < 3; k++)
        CHECK(f.seeds[k] == pn_tts_chunk_seed(42, k), "render: chunk %d seed", k);
    CHECK(pn_tts_chunk_seed(42, 0) != pn_tts_chunk_seed(42, 1) && pn_tts_chunk_seed(42, 1) == pn_tts_chunk_seed(43, 0),
          "seed rule is splitmix64(seed + k)");
    CHECK(pn_tts_chunk_seed(0, 0) == 0xE220A8397B1DCDAFull, "splitmix64 known value");
    /* tones, 30 ms kept before the first and after the last; between chunks the quiet heard is the
     * pause itself (300 sentence, 700 paragraph): the kept edges count toward it */
    want = MS(10) * (20 + 9 + 10) + 2 * MS(30) + MS(300) + MS(700);
    CHECK(r.n >= want - 3 * MS(10) && r.n <= want + 3 * MS(10), "render: %zu samples, want ~%zu", r.n, want);
    {
        size_t gaps[4], ng = quiet_gaps(r.pcm, r.n, gaps, 4);
        CHECK(ng == 2 && labs((long)gaps[0] - (long)MS(300)) <= (long)MS(10) &&
                  labs((long)gaps[1] - (long)MS(700)) <= (long)MS(10),
              "render: heard pauses %zu: %.1f / %.1f ms, want 300 / 700", ng, ng > 0 ? 1e3 * gaps[0] / RATE : 0.0,
              ng > 1 ? 1e3 * gaps[1] / RATE : 0.0);
    }
    CHECK(s.n == r.n && s.pieces == 3 && memcmp(s.pcm, r.pcm, sizeof(float) * r.n) == 0,
          "streamed pieces equal the result (%zu vs %zu, %d pieces)", s.n, r.n, s.pieces);
    CHECK(s.unfaded == 0, "%d pieces with unfaded edges", s.unfaded);
    for (size_t i = 1; i < r.n; i++)
        if (fabsf(r.pcm[i] - r.pcm[i - 1]) > 0.08f) {
            CHECK(0, "click at sample %zu (%.3f -> %.3f)", i, r.pcm[i - 1], r.pcm[i]);
            break;
        }
    CHECK(fabs(r.audio_s - (double)r.n / RATE) < 1e-9, "audio_s");

    /* same seed -> same audio; a stop after chunk 1 keeps the audio so far */
    b = make(&f, 20);
    memset(&s, 0, sizeof(s));
    s.stop_at = 1;
    rc = pn_tts_drive(&b, text, &o, on_piece, &s, &r2, err, sizeof(err));
    CHECK(rc == 1 && r2.chunks == 2 && f.calls == 2 && s.n == r2.n, "stop: rc %d chunks %d calls %d", rc, r2.chunks,
          f.calls);
    CHECK(r2.n < r.n && memcmp(r2.pcm, r.pcm, sizeof(float) * r2.n) == 0, "stop: audio so far, same as the full run");
    pn_tts_result_free(&r);
    pn_tts_result_free(&r2);
    free(s.pcm);
}

static void test_errors(void)
{
    fake f;
    pn_tts_backend b = make(&f, 510);
    pn_tts_result r;
    char err[256];
    char *big = malloc(PN_TTS_MAX_CHARS + 2);

    memset(big, 'a', PN_TTS_MAX_CHARS + 1);
    big[PN_TTS_MAX_CHARS + 1] = 0;
    CHECK(pn_tts_drive(&b, "", NULL, NULL, NULL, &r, err, sizeof(err)) == -1 && strstr(err, "no text"), "empty");
    CHECK(pn_tts_drive(&b, big, NULL, NULL, NULL, &r, err, sizeof(err)) == -1 && strstr(err, "over"), "oversize");
    CHECK(pn_tts_drive(&b, "   \n\n  ", NULL, NULL, NULL, &r, err, sizeof(err)) == -1, "blank: %s", err);
    CHECK(f.calls == 0, "no synth on errors");
    free(big);
}

int main(void)
{
    test_plan();
    test_plan_low_latency();
    test_render();
    test_errors();
    if (g_failed)
        fprintf(stderr, "test_tts_driver: %d FAILED\n", g_failed);
    else
        printf("test_tts_driver: ok\n");
    return g_failed ? 1 : 0;
}
