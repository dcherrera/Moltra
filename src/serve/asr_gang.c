/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   asr_gang.c
 * @brief  Pass rounds (asr_gang.h).
 * @status complete
 * @issues None
 * @todo   None
 *
 * One mutex per gang guards its counts and the posted calls. The runner is a thread started when someone waits and
 * none runs; it runs rounds while threads wait and then ends (a fixed one at most per gang). A member has at most
 * one call posted: it posts, signals the runner and sleeps until the call is done. The runner starts a step when
 * every member has posted or left, or when the posted calls have waited PN_ASR_GANG_WAIT_US (default 1 s) with no
 * new one (a bound on a member stuck on the host). Waiting for all is what lets the calls stack: at 3 ms, four
 * talkers' word lag p50 went from 12.8 s to 20.5 s on one die. A step's encoder calls run stacked too
 * (pn_asr_encode_multi) where the op table is row-invariant (the CUDA encoder by default; PN_ASR_CUDA_GEMM=sgemm
 * keeps cuBLAS, one at a time), else one at a time. Which calls share a step never changes a
 * result (each call gets its own bits in any stacked call). PN_ASR_GANG=0: no gangs (every pass takes the model's
 * turn alone); =1: a gang also where the model cannot stack (its calls run one at a time on the runner: tests).
 * Red builds (tests): PN_ASR_GANG_RED=1 runs only a step's first call, =2 stacks every clip's encoder on the first
 * clip's mel.
 * A thread that comes while a round is under GANG_JOIN_S old joins it between two steps, so one member's longer
 * chain of calls (an exact finish, a primed window) does not hold the others' next passes until it ends; an older
 * round lets no one in, so it ends and the model's turn goes round. Red build: PN_ASR_GANG_RED=3 lets no one in.
 * PN_ASR_GANG_TRACE=1 logs a line a round: where its wall time went (prefill / step / encoder / exclusive calls, the
 * runner waiting on members busy on the host), with the round's op profile when PN_CUDA_OP_PROF is on. Diagnostics only.
 */
#include "asr_gang.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../core/pn_log.h"
#include "../models/llama.h"
#include "../models/llama_cuda_prof.h"
#include "../models/qwen3_asr.h"

#define GANG_MAX 16     /* models with a gang at once */
#define GANG_JOIN_S 2.0 /* a round this young lets a thread that comes during it in (older: it waits for the next) */

enum { CALL_ROWS, CALL_EXCLUSIVE, CALL_ENCODE };

typedef struct gang_call {
    int kind, done, rc;
    pn_llama_seq *seq;        /* CALL_ROWS */
    int (*fn)(void *);        /* CALL_EXCLUSIVE */
    void *arg;
    pn_asr_encode_call *enc;  /* CALL_ENCODE */
} gang_call;

/* Where a round's wall time went (PN_ASR_GANG_TRACE), s: stacked rows calls with prompt rows, step-only ones, the
 * encoder calls, the exclusive ones, and the runner waiting for calls (members on the host). */
typedef struct gang_trace {
    double prefill_s, step_s, enc_s, excl_s, wait_s;
    int prefill, prefill_rows, step, enc, enc_most, excl, timeouts, joined;
} gang_trace;

struct asr_gang {
    pthread_mutex_t *lock;    /* the model's turn (the key) */
    pn_model *model;
    asr_gang_lock_fn take, give;
    pthread_mutex_t mu;
    pthread_cond_t cv_wait, cv_post, cv_done;
    int waiting, members, running, n_posted;
    unsigned long tickets, admitted;   /* joiners in arrival order; the first `admitted` were let in */
    gang_call *posted[PN_LLAMA_MULTI_MAX];
    pn_asr_device_hook hook;
    unsigned long rounds;
    int most;
    long wait_us;             /* how long posted calls wait for busy members (PN_ASR_GANG_WAIT_US, default 1 s) */
    double round_t0;          /* when the running round started (monotonic s) */
    int trace;                /* PN_ASR_GANG_TRACE: one line a round (where its time went) */
    gang_trace tr;            /* the running round's times (trace) */
};

static asr_gang g_gangs[GANG_MAX];
static pthread_mutex_t g_table = PTHREAD_MUTEX_INITIALIZER;

static int post(asr_gang *g, gang_call *c)
{
    pthread_mutex_lock(&g->mu);
    g->posted[g->n_posted++] = c;
    pthread_cond_signal(&g->cv_post);
    while (!c->done)
        pthread_cond_wait(&g->cv_done, &g->mu);
    pthread_mutex_unlock(&g->mu);
    return c->rc;
}

static int hook_rows(void *ctx, pn_llama_seq *seq)
{
    gang_call c = { CALL_ROWS, 0, -1, seq, NULL, NULL, NULL };
    return post(ctx, &c);
}

static int hook_exclusive(void *ctx, int (*fn)(void *), void *arg)
{
    gang_call c = { CALL_EXCLUSIVE, 0, -1, NULL, fn, arg, NULL };
    return post(ctx, &c);
}

static int hook_encode(void *ctx, pn_asr_encode_call *e)
{
    gang_call c = { CALL_ENCODE, 0, -1, NULL, NULL, NULL, e };
    return post(ctx, &c);
}

/* The step's encoder calls: on one op table and weights, stacked (pn_asr_encode_multi); else one at a time. */
static void run_encodes(gang_call **e, int n)
{
    const float *mel[PN_LLAMA_MULTI_MAX];
    int frames[PN_LLAMA_MULTI_MAX], tok[PN_LLAMA_MULTI_MAX], same = 1;
    float *out[PN_LLAMA_MULTI_MAX];
    for (int i = 0; i < n; i++) {
        const pn_asr_encode_call *c = e[i]->enc;
        same &= c->ops == e[0]->enc->ops && c->w == e[0]->enc->w && c->hp == e[0]->enc->hp;
#if defined(PN_ASR_GANG_RED) && PN_ASR_GANG_RED == 2   /* red: every stacked clip encodes the first one's mel */
        mel[i] = e[0]->enc->mel;
        frames[i] = e[0]->enc->n_frames;
#else
        mel[i] = c->mel;
        frames[i] = c->n_frames;
#endif
        out[i] = c->out;
    }
    const pn_asr_encode_call *c0 = e[0]->enc;
    int rc = same && n > 1 ? pn_asr_encode_multi(c0->ops, c0->hp, c0->w, mel, frames, n, out, tok) : -1;
    for (int i = 0; i < n; i++) {
        const pn_asr_encode_call *c = e[i]->enc;
        if (same && n > 1) {
            *c->n_tok = tok[i];
            e[i]->rc = rc;
        } else {
            e[i]->rc = pn_asr_encode(c->ops, c->hp, c->w, c->mel, c->n_frames, c->out, c->n_tok);
        }
    }
}

static double mono_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* One step of a round: the posted calls, rows stacked, the rest one at a time (g->mu not held). */
static void run_calls(asr_gang *g, gang_call **calls, int n)
{
    pn_llama_seq seqs[PN_LLAMA_MULTI_MAX];
    gang_call *rows[PN_LLAMA_MULTI_MAX], *enc[PN_LLAMA_MULTI_MAX];
    int k = 0, ne = 0;
#if defined(PN_ASR_GANG_RED) && PN_ASR_GANG_RED == 1   /* red: only the first call runs, the rest marked done */
    n = n > 1 ? 1 : n;
#endif
    for (int i = 0; i < n; i++) {
        if (calls[i]->kind == CALL_EXCLUSIVE) {
            double t = g->trace ? mono_s() : 0;
            calls[i]->rc = calls[i]->fn(calls[i]->arg);
            if (g->trace) {
                g->tr.excl_s += mono_s() - t;
                g->tr.excl++;
            }
            continue;
        }
        if (calls[i]->kind == CALL_ENCODE) {
            enc[ne++] = calls[i];
            continue;
        }
        rows[k] = calls[i];
        seqs[k++] = *calls[i]->seq;
    }
    if (ne > 0) {
        double t = g->trace ? mono_s() : 0;
        run_encodes(enc, ne);
        if (g->trace) {
            g->tr.enc_s += mono_s() - t;
            g->tr.enc++;
            g->tr.enc_most = ne > g->tr.enc_most ? ne : g->tr.enc_most;
        }
    }
    if (k == 0) {
        g->most = ne > g->most ? ne : g->most;
        return;
    }
    int steps = 0;
    for (int i = 0; i < k; i++)
        steps += seqs[i].n == 1 && seqs[i].from < 0;
    double t = g->trace ? mono_s() : 0;
    pn_llama_rows_multi(g->model, seqs, k);
    if (g->trace) {   /* a call with prompt rows counts as prefill, one of steps only as a step */
        double d = mono_s() - t;
        if (steps == k) {
            g->tr.step_s += d;
            g->tr.step++;
        } else {
            g->tr.prefill_s += d;
            g->tr.prefill++;
            for (int i = 0; i < k; i++)
                g->tr.prefill_rows += seqs[i].n;
        }
    }
    for (int i = 0; i < k; i++) {
        *rows[i]->seq = seqs[i];
        rows[i]->rc = seqs[i].rc;
    }
    int most = steps > k - steps ? steps : k - steps;   /* the larger stacked call: steps, or prompt rows */
    most = ne > most ? ne : most;
    g->most = most > g->most ? most : g->most;
}

/* Let up to the free places of waiting threads into the round (g->mu held). */
static void admit(asr_gang *g)
{
    int k = PN_LLAMA_MULTI_MAX - g->members;
    k = g->waiting < k ? g->waiting : k;
    if (k <= 0)
        return;
    g->members += k;
    g->waiting -= k;
    g->admitted += (unsigned long)k;
    pthread_cond_broadcast(&g->cv_wait);
}

/* A thread waits and the running round is young enough to let it in (g->mu held). */
static int joinable(const asr_gang *g)
{
#if defined(PN_ASR_GANG_RED) && PN_ASR_GANG_RED == 3   /* red: a thread that comes during a round waits for the next */
    return 0;
#endif
    return g->waiting > 0 && g->members > 0 && g->members < PN_LLAMA_MULTI_MAX &&
           mono_s() - g->round_t0 < GANG_JOIN_S;
}

/* Until every member has a call posted, or calls have waited GANG_WAIT_US with no new one (the rest are busy on
 * the host: the posted ones run without them), or nobody is left, or a thread can join (g->mu held). */
static void wait_step(asr_gang *g)
{
    int seen = -1;
    while (g->members > 0 && g->n_posted < g->members) {
        if (joinable(g))
            return;   /* the runner lets one that came in first */
        if (g->n_posted == 0 || g->n_posted != seen) {
            seen = g->n_posted;
            if (seen == 0) {
                pthread_cond_wait(&g->cv_post, &g->mu);
                continue;
            }
        }
        struct timespec at;
        clock_gettime(CLOCK_REALTIME, &at);
        at.tv_nsec += g->wait_us * 1000L;
        at.tv_sec += at.tv_nsec / 1000000000L;
        at.tv_nsec %= 1000000000L;
        if (pthread_cond_timedwait(&g->cv_post, &g->mu, &at) != 0 && g->n_posted == seen) {
            g->tr.timeouts++;
            return;   /* timed out with no new call */
        }
    }
}

/* The op profile's totals since the last take (llama_cuda_prof.h), formatted into buf[768] (NULL: dropped). */
static void trace_prof(char *buf)
{
    double ms[PF_N];
    long n[PF_N];
    pn_cuda_prof_take(ms, n);
    if (buf)
        pn_cuda_prof_format(ms, n, buf, 768);
}

/* The trace's line for the round that just ended: its first members and those that joined, its wall time and where it
 * went; "other" is the runner's own time between calls (g->mu held). */
static void trace_round(asr_gang *g, int first)
{
    const gang_trace *t = &g->tr;
    double wall = mono_s() - g->round_t0;
    double other = wall - t->prefill_s - t->step_s - t->enc_s - t->excl_s - t->wait_s;
    char prof[768] = "";
    if (pn_cuda_prof_on())
        trace_prof(prof);
    pn_logf("asr gang round: %d members (+%d joined), %.0f ms: prefill %d calls %d rows %.0f ms, steps %d calls %.0f ms, "
            "encode %d calls (at most %d stacked) %.0f ms, exclusive %d calls %.0f ms, waiting %.0f ms (%d timed out), "
            "other %.0f ms%s%s\n",
            first, t->joined, 1e3 * wall, t->prefill, t->prefill_rows, 1e3 * t->prefill_s, t->step, 1e3 * t->step_s,
            t->enc, t->enc_most, 1e3 * t->enc_s, t->excl, 1e3 * t->excl_s, 1e3 * t->wait_s, t->timeouts, 1e3 * other,
            prof[0] ? "; prof " : "", prof);
}

static void *runner(void *arg)
{
    asr_gang *g = arg;
    pthread_mutex_lock(&g->mu);
    while (g->waiting > 0) {
        pthread_mutex_unlock(&g->mu);
        g->take(g->lock);
        pthread_mutex_lock(&g->mu);
        g->members = 0;
        g->round_t0 = mono_s();
        admit(g);   /* the first of those waiting now; later ones join while the round is young (joinable) */
        g->rounds++;
        int first = g->members;
        unsigned long a0 = g->admitted;
        memset(&g->tr, 0, sizeof g->tr);
        if (g->trace && pn_cuda_prof_on())
            trace_prof(NULL);   /* the op totals from here are this round's */
        while (g->members > 0) {
            if (joinable(g))
                admit(g);
            double tw = g->trace ? mono_s() : 0;
            wait_step(g);
            if (g->trace)
                g->tr.wait_s += mono_s() - tw;
            if (joinable(g))
                continue;   /* one came: let it in, then wait for its call too */
            int n = g->n_posted;
            if (n == 0)
                continue;
            gang_call *calls[PN_LLAMA_MULTI_MAX];
            memcpy(calls, g->posted, (size_t)n * sizeof(*calls));
            g->n_posted = 0;
            pthread_mutex_unlock(&g->mu);
            run_calls(g, calls, n);
            pthread_mutex_lock(&g->mu);
            for (int i = 0; i < n; i++)
                calls[i]->done = 1;
            pthread_cond_broadcast(&g->cv_done);
        }
        g->tr.joined = (int)(g->admitted - a0);
        if (g->trace)
            trace_round(g, first);
        pthread_mutex_unlock(&g->mu);
        g->give(g->lock);
        pthread_mutex_lock(&g->mu);
    }
    g->running = 0;
    pthread_mutex_unlock(&g->mu);
    return NULL;
}

asr_gang *asr_gang_for(pn_model *model, pthread_mutex_t *lock, asr_gang_lock_fn take, asr_gang_lock_fn give)
{
    const char *env = getenv("PN_ASR_GANG");
    int off = env && env[0] == '0', force = env && env[0] == '1';
    if (!model || !lock || !take || !give || off || (!force && !pn_llama_rows_multi_ready(model)))
        return NULL;
    pthread_mutex_lock(&g_table);
    asr_gang *g = NULL, *idle = NULL;
    for (int i = 0; i < GANG_MAX && !g; i++) {
        asr_gang *c = &g_gangs[i];
        if (c->lock == lock && c->model == model)
            g = c;
        else if (!idle && c->lock) {
            pthread_mutex_lock(&c->mu);   /* a gang of a model that may be gone: reusable once nothing uses it */
            if (!c->running && !c->waiting && !c->members)
                idle = c;
            pthread_mutex_unlock(&c->mu);
        } else if (!idle && !c->lock) {
            idle = c;
        }
    }
    if (!g && idle) {
        g = idle;
        if (!g->lock) {
            pthread_mutex_init(&g->mu, NULL);
            pthread_cond_init(&g->cv_wait, NULL);
            pthread_cond_init(&g->cv_post, NULL);
            pthread_cond_init(&g->cv_done, NULL);
        }
        g->lock = lock;
        g->model = model;
        g->take = take;
        g->give = give;
        g->hook = (pn_asr_device_hook){ g, hook_rows, hook_exclusive, hook_encode };
        g->rounds = 0;
        g->most = 0;
        const char *w = getenv("PN_ASR_GANG_WAIT_US");
        g->wait_us = w && atol(w) >= 0 ? atol(w) : 1000000;
        g->wait_us = g->wait_us < 1000000 ? g->wait_us : 1000000;
        const char *tr = getenv("PN_ASR_GANG_TRACE");
        g->trace = tr && tr[0] && tr[0] != '0';
    }
    pthread_mutex_unlock(&g_table);
    return g;
}

void asr_gang_enter(asr_gang *g)
{
    pthread_mutex_lock(&g->mu);
    unsigned long me = g->tickets++;
    g->waiting++;
    pthread_cond_signal(&g->cv_post);   /* a runner waiting for calls lets it into a young round */
    if (!g->running) {
        pthread_t t;
        pthread_attr_t at;
        pthread_attr_init(&at);
        pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        g->running = pthread_create(&t, &at, runner, g) == 0;
        pthread_attr_destroy(&at);
        if (!g->running)
            fprintf(stderr, "asr gang: the round runner did not start\n");
    }
    while (g->running && g->admitted <= me)
        pthread_cond_wait(&g->cv_wait, &g->mu);
    int joined = g->admitted > me;
    if (!joined) {   /* no runner: give the ticket back */
        g->waiting--;
        g->tickets--;
    }
    pthread_mutex_unlock(&g->mu);
    if (joined) {
        pn_asr_set_device_hook(&g->hook);
        return;
    }
    g->take(g->lock);   /* no runner: this pass takes the model's turn alone */
    pn_asr_set_device_hook(NULL);
}

void asr_gang_leave(asr_gang *g)
{
    if (!pn_asr_device_hook_get()) {   /* it ran alone (no runner) */
        g->give(g->lock);
        return;
    }
    pn_asr_set_device_hook(NULL);
    pthread_mutex_lock(&g->mu);
    g->members--;
    pthread_cond_signal(&g->cv_post);
    pthread_mutex_unlock(&g->mu);
}

void asr_gang_set_wait_us(asr_gang *g, long us)
{
    pthread_mutex_lock(&g->mu);
    g->wait_us = us >= 0 && us < 1000000 ? us : 1000000;
    pthread_mutex_unlock(&g->mu);
}

void asr_gang_stats(const asr_gang *g, unsigned long *rounds, int *most_stacked)
{
    asr_gang *m = (asr_gang *)g;
    pthread_mutex_lock(&m->mu);
    if (rounds)
        *rounds = m->rounds;
    if (most_stacked)
        *most_stacked = m->most;
    pthread_mutex_unlock(&m->mu);
}
