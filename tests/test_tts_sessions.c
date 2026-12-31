/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_tts_sessions.c
 * @brief  Several requests at once on one speech model (tts.h Sessions, tts_turns.h), on a fake backend: each
 *         request's audio is byte-identical to the same request alone while four run at once, their chunks
 *         interleave on the one device (every first chunk before any second), cap 1 runs them one after the
 *         other, admission holds a request over the cap, turns go earliest due first, every session is freed.
 *         Red proofs (tests/red_proofs.sh): TTS_SESSIONS_RED=1 (one shared session), TTS_TURNS_RED=1 (turns by
 *         arrival only).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "audio_check.h"
#include "../src/models/tts.h"
#include "../src/models/tts_turns.h"

#define RATE 24000
#define N_REQ 4
#define MAX_EV 64

static const char *k_text[N_REQ] = {
    "One two three. Four five six. Seven eight nine.",
    "Red green blue. Black and white. Grey today.",
    "Cats can climb. Dogs can dig. Fish can swim.",
    "North and south. East and west. Up and down.",
};

typedef struct {
    int req, k;
    double start, end;
} event;

/* The model: what every request shares. */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int barrier_on, at_barrier;    /* begin waits until N_REQ requests have begun */
    int made, freed;
    event ev[MAX_EV];
    int n_ev;
} fake;

/* One request's own state. */
typedef struct {
    fake *f;
    int voice;
    int chunk;
} fake_sess;

static void sleep_ms(int ms)
{
    struct timespec ts = { 0, (long)ms * 1000000L };
    nanosleep(&ts, NULL);
}

static void *fake_session_new(void *self, char *err, size_t cap)
{
    fake *f = self;
    fake_sess *s = calloc(1, sizeof(*s));

    if (!s)
        return snprintf(err, cap, "out of memory"), NULL;
    s->f = f;
    pthread_mutex_lock(&f->mu);
    f->made++;
    pthread_mutex_unlock(&f->mu);
    return s;
}

static void fake_session_free(void *session)
{
    fake_sess *s = session;

    pthread_mutex_lock(&s->f->mu);
    s->f->freed++;
    pthread_mutex_unlock(&s->f->mu);
    free(s);
}

static int fake_begin(void *self, const pn_tts_opts *o, char *err, size_t cap)
{
    fake_sess *s = self;
    fake *f = s->f;

    if (!o->voice || o->voice[0] != 'v')
        return snprintf(err, cap, "unknown voice"), -1;
    s->voice = atoi(o->voice + 1);
    s->chunk = 0;
    pthread_mutex_lock(&f->mu);
    if (f->barrier_on) {   /* every request has its voice before any renders: a shared state would show */
        f->at_barrier++;
        pthread_cond_broadcast(&f->cv);
        while (f->at_barrier < N_REQ)
            pthread_cond_wait(&f->cv, &f->mu);
    }
    pthread_mutex_unlock(&f->mu);
    return 0;
}

static char *fake_phonemize(void *self, const char *sentence, const pn_tts_opts *o, int *oov)
{
    (void)self; (void)o; (void)oov;
    return strdup(sentence);
}

/* A 1 s tone set by the voice, the phonemes and the seed; 10 ms of "device" time per chunk. */
static int fake_synth(void *self, const char *ps, int style_n, const pn_tts_opts *o, uint64_t seed, float **pcm,
                      size_t *n, char *err, size_t cap)
{
    fake_sess *s = self;
    fake *f = s->f;
    unsigned h = 2166136261u;
    size_t len = RATE;   /* 1 s of audio: a listener with one chunk has it ahead of a new one's first-audio due */
    double t0 = pn_tts_turns_now();

    (void)style_n; (void)o;
    for (const char *p = ps; *p; p++)
        h = (h ^ (unsigned char)*p) * 16777619u;
    if (!(*pcm = malloc(sizeof(float) * len)))
        return snprintf(err, cap, "out of memory"), -1;
    for (size_t i = 0; i < len; i++)
        (*pcm)[i] = 0.5f * (float)sin(2.0 * M_PI * (110.0 + 55.0 * s->voice + (h % 97)) * (double)i / RATE +
                                      (double)(seed % 1000) * 1e-3);
    *n = len;
    sleep_ms(10);
    pthread_mutex_lock(&f->mu);
    if (f->n_ev < MAX_EV)
        f->ev[f->n_ev++] = (event){ s->voice, s->chunk, t0, pn_tts_turns_now() };
    pthread_mutex_unlock(&f->mu);
    s->chunk++;
    return 0;
}

static pn_tts_backend make(fake *f, pn_tts_turns *turns)
{
    return (pn_tts_backend){ .self = f, .rate = RATE, .max_phonemes = 20, .phonemize = fake_phonemize,
                             .begin = fake_begin, .synth = fake_synth, .session_new = fake_session_new,
                             .session_free = fake_session_free, .turns = turns };
}

typedef struct {
    const pn_tts_backend *b;
    int i;
    pn_tts_result r;
    int rc;
    char err[128];
} job;

static void *run_job(void *arg)
{
    job *j = arg;
    char voice[8];

    snprintf(voice, sizeof(voice), "v%d", j->i);
    pn_tts_opts o = { .voice = voice, .seed = 100 + (uint64_t)j->i };
    j->rc = pn_tts_drive(j->b, k_text[j->i], &o, NULL, NULL, &j->r, j->err, sizeof(j->err));
    return NULL;
}

/* Run n jobs at once (threads), or one after the other (alone). */
static void run(const pn_tts_backend *b, job *jobs, int n, int at_once)
{
    pthread_t th[N_REQ];

    for (int i = 0; i < n; i++)
        jobs[i] = (job){ .b = b, .i = i };
    for (int i = 0; i < n; i++) {
        if (!at_once)
            run_job(&jobs[i]);
        else if (pthread_create(&th[i], NULL, run_job, &jobs[i]) != 0)
            jobs[i].rc = -2;
    }
    for (int i = 0; at_once && i < n; i++)
        if (jobs[i].rc != -2)
            pthread_join(th[i], NULL);
}

static void test_identical_and_interleaved(void)
{
    fake f = { 0 };
    pn_tts_turns *turns = pn_tts_turns_new();
    job alone[N_REQ], together[N_REQ];

    pthread_mutex_init(&f.mu, NULL);
    pthread_cond_init(&f.cv, NULL);
    pn_tts_backend b = make(&f, turns);
    run(&b, alone, N_REQ, 0);
    CHECK(pn_tts_turns_cap(turns, N_REQ) == N_REQ, "cap %d", N_REQ);
    f.barrier_on = 1;
    f.n_ev = 0;
    run(&b, together, N_REQ, 1);
    for (int i = 0; i < N_REQ; i++) {
        CHECK(alone[i].rc == 0 && together[i].rc == 0, "request %d: rc %d / %d (%s)", i, alone[i].rc, together[i].rc,
              together[i].err);
        CHECK(alone[i].r.chunks == 3 && together[i].r.chunks == 3, "request %d: 3 chunks", i);
        CHECK(alone[i].r.n == together[i].r.n && alone[i].r.n > 0 &&
                  memcmp(alone[i].r.pcm, together[i].r.pcm, sizeof(float) * alone[i].r.n) == 0,
              "request %d: four at once renders byte-identical to alone", i);
    }
    /* every request's first chunk before any request's second: new listeners first, chunks interleaved */
    double last_first = 0, first_second = 1e300;
    int firsts = 0;
    for (int e = 0; e < f.n_ev; e++) {
        if (f.ev[e].k == 0) {
            firsts++;
            last_first = f.ev[e].start > last_first ? f.ev[e].start : last_first;
        } else {
            first_second = f.ev[e].start < first_second ? f.ev[e].start : first_second;
        }
    }
    CHECK(f.n_ev == 3 * N_REQ && firsts == N_REQ && last_first < first_second,
          "four at once: all %d first chunks (%d seen) before any second chunk", N_REQ, firsts);
    /* one chunk on the device at a time */
    int overlap = 0;
    for (int a = 0; a < f.n_ev; a++)
        for (int c = 0; c < f.n_ev; c++)
            overlap += a != c && f.ev[a].start < f.ev[c].start && f.ev[c].start < f.ev[a].end;
    CHECK(overlap == 0, "chunks never overlap on the device (%d overlaps)", overlap);
    CHECK(f.made == 2 * N_REQ && f.freed == f.made, "every session freed (%d made, %d freed)", f.made, f.freed);
    for (int i = 0; i < N_REQ; i++) {
        pn_tts_result_free(&alone[i].r);
        pn_tts_result_free(&together[i].r);
    }
    pn_tts_turns_free(turns);
}

static void test_cap_one_serialises(void)
{
    fake f = { 0 };
    pn_tts_turns *turns = pn_tts_turns_new();
    job jobs[2];

    pthread_mutex_init(&f.mu, NULL);
    pthread_cond_init(&f.cv, NULL);
    pn_tts_backend b = make(&f, turns);
    run(&b, jobs, 2, 1);
    double end[2] = { 0, 0 }, start[2] = { 1e300, 1e300 };
    for (int e = 0; e < f.n_ev; e++) {
        int r = f.ev[e].req;
        start[r] = f.ev[e].start < start[r] ? f.ev[e].start : start[r];
        end[r] = f.ev[e].end > end[r] ? f.ev[e].end : end[r];
    }
    CHECK(jobs[0].rc == 0 && jobs[1].rc == 0 && f.n_ev == 6, "cap 1: both rendered");
    CHECK(end[0] <= start[1] || end[1] <= start[0], "cap 1: one request after the other");
    for (int i = 0; i < 2; i++)
        pn_tts_result_free(&jobs[i].r);
    pn_tts_turns_free(turns);
}

/* ---- the turns themselves ---- */

typedef struct {
    pn_tts_turns *t;
    double due;
    int id;
    int *order, *n_order;
    pthread_mutex_t *mu;
    int entered;
} taker;

static void *take_one(void *arg)
{
    taker *k = arg;

    pn_tts_turns_take(k->t, k->due);
    pthread_mutex_lock(k->mu);
    k->order[(*k->n_order)++] = k->id;
    pthread_mutex_unlock(k->mu);
    pn_tts_turns_give(k->t);
    return NULL;
}

static void *enter_one(void *arg)
{
    taker *k = arg;

    pn_tts_turns_enter(k->t);
    pthread_mutex_lock(k->mu);
    k->entered = 1;
    pthread_mutex_unlock(k->mu);
    pn_tts_turns_leave(k->t);
    return NULL;
}

static void test_turns(void)
{
    pn_tts_turns *t = pn_tts_turns_new();
    pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    int order[2], n_order = 0, entered;
    pthread_t b, c, d;

    pn_tts_turns_cap(t, 3);
    pn_tts_turns_take(t, 0.0);   /* the device is busy */
    taker late = { t, 10.0, 1, order, &n_order, &mu, 0 }, soon = { t, 5.0, 2, order, &n_order, &mu, 0 };
    pthread_create(&b, NULL, take_one, &late);
    sleep_ms(50);
    pthread_create(&c, NULL, take_one, &soon);   /* arrives later, due sooner */
    sleep_ms(50);
    pn_tts_turns_give(t);
    pthread_join(b, NULL);
    pthread_join(c, NULL);
    CHECK(n_order == 2 && order[0] == 2 && order[1] == 1, "turns: the earlier due goes first, not the earlier arrival");

    CHECK(pn_tts_turns_cap(t, 0) == 1 && pn_tts_turns_cap(t, 99) == PN_TTS_MAX_SESSIONS, "cap clamped");
    pn_tts_turns_cap(t, 2);
    pn_tts_turns_enter(t);
    pn_tts_turns_enter(t);
    taker over = { t, 0.0, 3, order, &n_order, &mu, 0 };
    pthread_create(&d, NULL, enter_one, &over);
    sleep_ms(50);
    pthread_mutex_lock(&mu);
    entered = over.entered;
    pthread_mutex_unlock(&mu);
    CHECK(!entered, "admission: a third request waits while two are live at cap 2");
    pn_tts_turns_leave(t);
    pthread_join(d, NULL);
    CHECK(over.entered, "admission: it enters once one leaves");
    pn_tts_turns_leave(t);
    pn_tts_turns_free(t);
}

int main(void)
{
    test_identical_and_interleaved();
    test_cap_one_serialises();
    test_turns();
    if (g_failed) {
        fprintf(stderr, "test_tts_sessions: %d failed\n", g_failed);
        return 1;
    }
    printf("test_tts_sessions: ok\n");
    return 0;
}
