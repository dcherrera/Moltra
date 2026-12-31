/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_asr_multi_session.c
 * @brief  Two live dictations on one model (pn_asr_stream_*, the tiny Qwen3-ASR model): pushed in turns, every live
 *         text and the finish of each one are byte-identical to that dictation run alone, on two states (the serve's
 *         pool) and on one shared state (the live cache must notice the other's decode). CUDA build (one die): with
 *         two KV sets (pn_llama_kv_sets) both sessions' KV stay on the die (no hand-back while they take turns), and
 *         with one set the switches hand back and the texts are still the same. Metal build: on the GPU.
 * @status Done.
 * @issues None
 * @todo   None
 *
 * Red proof: -DPN_ASR_CACHE_RED=1 (the cache trusts a state another decode ran on) fails the shared-state case;
 * CUDA -DPN_LLAMA_CUDA_RED=9 (a set swap keeps the other session's buffers) fails the two-set case.
 * No child processes.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/models/llama.h"
#include "qwen3_asr_tiny.h"

#define DIR "build/test_asr_multi_session"
#define SR 16000
#define STEP (SR / 4)    /* a push: 0.25 s, as Argus sends */
#define MAX_TEXTS 64

static int g_failed;
static pn_model *g_m;
static const pn_asr_opts g_opts = { NULL, NULL, 24, 1 };   /* raw text, 24 tokens a pass */

static void check(int ok, const char *what)
{
    printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    g_failed |= !ok;
}

/* Two different voices: tones that move at their own rates. */
static float *make_audio(size_t n, float f0, float f1, float df)
{
    float *x = malloc(n * sizeof(float));
    for (size_t i = 0; x && i < n; i++)
        x[i] = 0.3f * sinf(2.0f * 3.14159265f * f0 * (float)i / SR) +
               0.1f * sinf(2.0f * 3.14159265f * (f1 + (float)(i / 8000) * df) * (float)i / SR);
    return x;
}

/* What one dictation showed: the text after every push that decoded, then the finish. */
typedef struct {
    char *text[MAX_TEXTS];
    int n;
    char *finish;
} transcript;

static void transcript_free(transcript *t)
{
    for (int i = 0; i < t->n; i++)
        free(t->text[i]);
    free(t->finish);
    memset(t, 0, sizeof *t);
}

typedef struct {
    pn_asr_stream *s;
    const float *x;
    size_t n, pushed;
    transcript out;
    int err;
} dictation;

static int open_dictation(dictation *d, pn_state *st, const float *x, size_t n)
{
    pn_asr_stream_opts so = { PN_ASR_STREAM_DICTATE, 1.0, 0 };
    char err[128] = "";
    memset(d, 0, sizeof *d);
    d->x = x;
    d->n = n;
    d->s = pn_asr_stream_open(g_m, st, SR, &g_opts, &so, err, sizeof err);
    return d->s ? 0 : -1;
}

/* One push; 1 while audio is left. */
static int push_one(dictation *d)
{
    if (!d->s || d->pushed + STEP > d->n)
        return 0;
    int u = pn_asr_stream_push(d->s, d->x + d->pushed, STEP);
    d->pushed += STEP;
    if (u < 0)
        d->err = 1;
    if (u > 0 && d->out.n < MAX_TEXTS) {
        pn_asr_stream_info info;
        pn_asr_stream_get(d->s, &info);
        d->out.text[d->out.n++] = strdup(info.text ? info.text : "");
    }
    return d->pushed + STEP <= d->n;
}

static void finish(dictation *d)
{
    pn_asr_result r;
    if (d->s && pn_asr_stream_finish(d->s, &r) == 0) {
        d->out.finish = strdup(r.text ? r.text : "");
        pn_asr_result_free(&r);
    } else {
        d->err = 1;
    }
    pn_asr_stream_close(d->s);
    d->s = NULL;
}

static int same(const transcript *a, const transcript *b)
{
    if (a->n != b->n || !a->finish || !b->finish || strcmp(a->finish, b->finish) != 0)
        return 0;
    for (int i = 0; i < a->n; i++)
        if (strcmp(a->text[i], b->text[i]) != 0)
            return 0;
    return 1;
}

/* A dictation alone on st. */
static int alone(pn_state *st, const float *x, size_t n, transcript *out)
{
    dictation d;
    if (open_dictation(&d, st, x, n) != 0)
        return -1;
    while (push_one(&d))
        ;
    finish(&d);
    *out = d.out;
    return d.err ? -1 : 0;
}

/* Two dictations whose pushes take turns (a on sa, b on sb; the same state is allowed). */
static int in_turns(pn_state *sa, pn_state *sb, const float *xa, size_t na, const float *xb, size_t nb,
                    transcript *oa, transcript *ob)
{
    dictation a, b;
    if (open_dictation(&a, sa, xa, na) != 0 || open_dictation(&b, sb, xb, nb) != 0)
        return -1;
    int more_a = 1, more_b = 1;
    while (more_a || more_b) {
        if (more_a)
            more_a = push_one(&a);
        if (more_b)
            more_b = push_one(&b);
    }
    finish(&a);
    finish(&b);
    *oa = a.out;
    *ob = b.out;
    return a.err || b.err ? -1 : 0;
}

static void report(const char *what, const transcript *t, const transcript *ref)
{
    printf("  %s: %d live texts, finish \"%.40s\"%s\n", what, t->n, t->finish ? t->finish : "(none)",
           ref && !same(t, ref) ? " (differs from alone)" : "");
}

int main(void)
{
    char path[256];
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    snprintf(path, sizeof path, "%s/tiny-qwen3asr.gguf", DIR);
    printf("test_asr_multi_session\n");
    setenv("PN_ASR_FINISH", "exact", 1);
#ifdef USE_METAL
    pn_load_opts lo = { 0 };
    lo.metal = 1;   /* the Metal build: the decoder and the encoder on the GPU */
    g_m = qwen3_asr_tiny_write(path) == 0 ? pn_load_ex(path, &lo) : NULL;
    printf("  decoder on %s\n", g_m && g_m->metal ? "Metal" : "the CPU");
#else
    g_m = qwen3_asr_tiny_write(path) == 0 ? pn_load(path) : NULL;
#endif
    pn_state *s1 = g_m ? pn_state_new(g_m) : NULL, *s2 = g_m ? pn_state_new(g_m) : NULL;
    check(g_m && s1 && s2, "the tiny Qwen3-ASR model loads, two states");
    size_t na = (size_t)(19.5 * SR), nb = (size_t)(17.75 * SR);   /* past 8 s: the cache keeps whole encoder windows */
    float *xa = make_audio(na, 220.0f, 700.0f, 150.0f), *xb = make_audio(nb, 330.0f, 1100.0f, -120.0f);
    if (!g_m || !s1 || !s2 || !xa || !xb) {
        printf("test_asr_multi_session: FAILED\n");
        return 1;
    }
#ifdef USE_CUDA
    int on_die = pn_llama_cuda_attention_on_die(g_m);
    printf("  decoder attention %s\n", on_die ? "on the die" : "on the host");
    if (on_die)
        check(pn_llama_kv_sets(g_m, 2) == 0, "two KV sets on the die");
#endif
    transcript ra, rb, ta, tb;
    memset(&ta, 0, sizeof ta);
    memset(&tb, 0, sizeof tb);
    int ok = alone(s1, xa, na, &ra) == 0 && alone(s2, xb, nb, &rb) == 0;
    check(ok && ra.n >= 4 && rb.n >= 4 && !same(&ra, &rb), "each dictation alone: several live passes, two different "
          "transcripts");
    report("A alone", &ra, NULL);
    report("B alone", &rb, NULL);

#ifdef USE_CUDA
    long hb0 = 0, hb1 = 0;
    int resident = 0;
    pn_llama_cuda_kv_stats(g_m, NULL, &hb0, NULL);
#endif
    ok = in_turns(s1, s2, xa, na, xb, nb, &ta, &tb) == 0;
    report("A in turns, own state", &ta, &ra);
    report("B in turns, own state", &tb, &rb);
    check(ok && same(&ta, &ra) && same(&tb, &rb), "two states, pushes in turns: each = alone, byte for byte");
#ifdef USE_CUDA
    uint64_t bytes = 0;
    pn_llama_cuda_kv_stats(g_m, &resident, &hb1, &bytes);
    if (on_die) {
        printf("  two sets: %d resident, %ld hand-backs during the turns, %.1f MB of KV on the die\n", resident,
               hb1 - hb0, (double)bytes / 1e6);
        check(resident == 2 && hb1 == hb0, "two sets: both sessions' KV stay on the die (no hand-back)");
    }
#endif
    transcript_free(&ta);
    transcript_free(&tb);

    ok = in_turns(s1, s1, xa, na, xb, nb, &ta, &tb) == 0;
    report("A in turns, one state", &ta, &ra);
    report("B in turns, one state", &tb, &rb);
    check(ok && same(&ta, &ra) && same(&tb, &rb), "one shared state, pushes in turns: each = alone (the cache notices)");
    transcript_free(&ta);
    transcript_free(&tb);

#ifdef USE_CUDA
    if (on_die) {
        check(pn_llama_kv_sets(g_m, 1) == 0, "back to one KV set");
        pn_llama_cuda_kv_stats(g_m, NULL, &hb0, NULL);
        ok = in_turns(s1, s2, xa, na, xb, nb, &ta, &tb) == 0;
        pn_llama_cuda_kv_stats(g_m, NULL, &hb1, NULL);
        printf("  one set: %ld hand-backs during the turns\n", hb1 - hb0);
        check(ok && same(&ta, &ra) && same(&tb, &rb) && hb1 > hb0,
              "one set: the switches hand the KV back, each = alone");
        transcript_free(&ta);
        transcript_free(&tb);
    }
#endif
    transcript_free(&ra);
    transcript_free(&rb);
    free(xa);
    free(xb);
    pn_state_free(s1);
    pn_state_free(s2);
    pn_model_free(g_m);
    printf(g_failed ? "test_asr_multi_session: FAILED\n" : "test_asr_multi_session: all passed\n");
    return g_failed;
}
