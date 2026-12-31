/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   tts_turns.c
 * @brief  Admission and earliest-due-first chunk turns of one speech model (tts_turns.h).
 * @status None
 * @issues None
 * @todo   None
 */
#include "tts_turns.h"

#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>

#ifndef TTS_TURNS_RED
#define TTS_TURNS_RED 0   /* red mutation for tests/test_tts_sessions.c: 1 = turns by arrival only */
#endif

#define TURN_WAITERS (2 * PN_TTS_MAX_SESSIONS)

typedef struct {
    double due;
    uint64_t ticket;
} turn_waiter;

struct pn_tts_turns {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int cap, live;
    uint64_t next_entry, serving_entry;   /* admission: arrival order */
    int busy;                             /* a chunk is rendering */
    uint64_t next_ticket;
    turn_waiter w[TURN_WAITERS];
    int n_w;
};

double pn_tts_turns_now(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

pn_tts_turns *pn_tts_turns_new(void)
{
    pn_tts_turns *t = calloc(1, sizeof(*t));

    if (!t)
        return NULL;
    if (pthread_mutex_init(&t->mu, NULL) != 0) {
        free(t);
        return NULL;
    }
    if (pthread_cond_init(&t->cv, NULL) != 0) {
        pthread_mutex_destroy(&t->mu);
        free(t);
        return NULL;
    }
    t->cap = 1;
    return t;
}

void pn_tts_turns_free(pn_tts_turns *t)
{
    if (!t)
        return;
    pthread_cond_destroy(&t->cv);
    pthread_mutex_destroy(&t->mu);
    free(t);
}

int pn_tts_turns_cap(pn_tts_turns *t, int want)
{
    int cap = want < 1 ? 1 : want > PN_TTS_MAX_SESSIONS ? PN_TTS_MAX_SESSIONS : want;

    pthread_mutex_lock(&t->mu);
    if (t->cap != cap) {
        t->cap = cap;
        pthread_cond_broadcast(&t->cv);
    }
    pthread_mutex_unlock(&t->mu);
    return cap;
}

void pn_tts_turns_enter(pn_tts_turns *t)
{
    pthread_mutex_lock(&t->mu);
    uint64_t me = t->next_entry++;
    while (me != t->serving_entry || t->live >= t->cap)
        pthread_cond_wait(&t->cv, &t->mu);
    t->serving_entry++;
    t->live++;
    pthread_cond_broadcast(&t->cv);   /* the next in line may fit too */
    pthread_mutex_unlock(&t->mu);
}

void pn_tts_turns_leave(pn_tts_turns *t)
{
    pthread_mutex_lock(&t->mu);
    t->live--;
    pthread_cond_broadcast(&t->cv);
    pthread_mutex_unlock(&t->mu);
}

/* 1 when waiter i goes before waiter j. */
static int before(const turn_waiter *i, const turn_waiter *j)
{
#if TTS_TURNS_RED == 1
    return i->ticket < j->ticket;
#else
    return i->due < j->due || (i->due == j->due && i->ticket < j->ticket);
#endif
}

/* Index of the waiter that goes next, or -1. */
static int first_waiter(const pn_tts_turns *t)
{
    int best = -1;

    for (int i = 0; i < t->n_w; i++)
        if (best < 0 || before(&t->w[i], &t->w[best]))
            best = i;
    return best;
}

void pn_tts_turns_take(pn_tts_turns *t, double due)
{
    pthread_mutex_lock(&t->mu);
    while (t->n_w == TURN_WAITERS)   /* more callers than requests can be live: wait for a slot */
        pthread_cond_wait(&t->cv, &t->mu);
    uint64_t me = t->next_ticket++;
    t->w[t->n_w++] = (turn_waiter){ due, me };
    for (;;) {
        int f = first_waiter(t);
        if (!t->busy && f >= 0 && t->w[f].ticket == me) {
            t->w[f] = t->w[--t->n_w];
            t->busy = 1;
            break;
        }
        pthread_cond_wait(&t->cv, &t->mu);
    }
    pthread_mutex_unlock(&t->mu);
}

void pn_tts_turns_give(pn_tts_turns *t)
{
    pthread_mutex_lock(&t->mu);
    t->busy = 0;
    pthread_cond_broadcast(&t->cv);
    pthread_mutex_unlock(&t->mu);
}
