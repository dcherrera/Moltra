/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   oracle_pool.c
 * @brief  Fixed thread pool for the oracle's matvec rows (contiguous slice per thread).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#define _POSIX_C_SOURCE 200809L

#include "oracle_pool.h"

#include <pthread.h>
#include <stdlib.h>

#define POOL_MAX 64

typedef struct {
    struct pn_oracle_pool *p;
    int id;
} worker_arg;

struct pn_oracle_pool {
    int n;                      /* threads, the caller included */
    int started;                /* worker threads running */
    pthread_t th[POOL_MAX];
    worker_arg arg[POOL_MAX];
    pthread_mutex_t mu;
    pthread_cond_t go, done;
    unsigned gen;               /* bumped per job */
    int pending, quit;
    pn_oracle_range_fn fn;
    void *ctx;
    int len;
};

static void slice(const pn_oracle_pool *p, int id, int *lo, int *hi) {
    *lo = (int)((long long)p->len * id / p->n);
    *hi = (int)((long long)p->len * (id + 1) / p->n);
}

static void *worker(void *arg) {
    worker_arg *a = arg;
    pn_oracle_pool *p = a->p;
    unsigned seen = 0;
    pthread_mutex_lock(&p->mu);
    for (;;) {
        while (!p->quit && p->gen == seen)
            pthread_cond_wait(&p->go, &p->mu);
        if (p->quit)
            break;
        seen = p->gen;
        pthread_mutex_unlock(&p->mu);
        int lo, hi;
        slice(p, a->id, &lo, &hi);
        if (lo < hi)
            p->fn(p->ctx, lo, hi);
        pthread_mutex_lock(&p->mu);
        if (--p->pending == 0)
            pthread_cond_signal(&p->done);
    }
    pthread_mutex_unlock(&p->mu);
    return NULL;
}

pn_oracle_pool *pn_oracle_pool_new(int n_threads) {
    if (n_threads <= 1)
        return NULL;
    if (n_threads > POOL_MAX)
        n_threads = POOL_MAX;
    pn_oracle_pool *p = calloc(1, sizeof(*p));
    if (!p)
        return NULL;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->go, NULL);
    pthread_cond_init(&p->done, NULL);
    p->n = n_threads;
    for (int i = 1; i < n_threads; i++) {
        p->arg[i].p = p;
        p->arg[i].id = i;
        if (pthread_create(&p->th[i], NULL, worker, &p->arg[i]) != 0) {
            pn_oracle_pool_free(p);   /* run serially instead */
            return NULL;
        }
        p->started = i;
    }
    return p;
}

void pn_oracle_pool_free(pn_oracle_pool *p) {
    if (!p)
        return;
    pthread_mutex_lock(&p->mu);
    p->quit = 1;
    pthread_cond_broadcast(&p->go);
    pthread_mutex_unlock(&p->mu);
    for (int i = 1; i <= p->started; i++)
        pthread_join(p->th[i], NULL);
    pthread_cond_destroy(&p->go);
    pthread_cond_destroy(&p->done);
    pthread_mutex_destroy(&p->mu);
    free(p);
}

void pn_oracle_pool_for(pn_oracle_pool *p, int n, pn_oracle_range_fn fn, void *ctx) {
    if (!p || n < p->n) {
        if (n > 0)
            fn(ctx, 0, n);
        return;
    }
    pthread_mutex_lock(&p->mu);
    p->fn = fn;
    p->ctx = ctx;
    p->len = n;
    p->pending = p->n - 1;
    p->gen++;
    pthread_cond_broadcast(&p->go);
    pthread_mutex_unlock(&p->mu);
    int lo, hi;
    slice(p, 0, &lo, &hi);
    fn(ctx, lo, hi);
    pthread_mutex_lock(&p->mu);
    while (p->pending > 0)
        pthread_cond_wait(&p->done, &p->mu);
    pthread_mutex_unlock(&p->mu);
}
