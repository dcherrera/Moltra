/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_asr_gang.c
 * @brief  Pass rounds (src/serve/asr_gang.h) on the tiny Qwen3-ASR model: three live dictations, each on its own
 *         thread and state, every push and the finish inside a round of one gang; every live text and each finish
 *         are byte-identical to that dictation run alone. CUDA build (one die, the row-invariant prefill): their
 *         decoder rows really run stacked (the largest stacked call holds 2 or more sequences). CPU / Metal builds:
 *         the gang is forced (PN_ASR_GANG=1: the calls run one at a time on the runner), which checks the rounds.
 *         A thread that comes while one member holds a young round for a whole dictation joins that round.
 * @status Done.
 * @issues None
 * @todo   None
 *
 * Red proofs: CUDA -DPN_LLAMA_CUDA_RED=12 (a stacked call attends every segment on the first sequence's KV) and
 * =13 (every stacked step at the first sequence's position) fail it; -DPN_ASR_GANG_RED=1 (a step runs only its
 * first call and marks the rest done) fails it on every build; =2 (stacked encoders all on the first clip's mel)
 * fails it where encoders stack (the die, with PN_ASR_CUDA_GEMM=rows, which the test sets); =3 (no one joins a running
 * round) fails the join.
 * Threads: three dictation threads (fixed) plus the gang's one runner; no child processes.
 */
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/models/llama.h"
#include "../src/serve/asr_gang.h"
#include "qwen3_asr_tiny.h"

#define DIR "build/test_asr_gang"
#define SR 16000
#define STEP (SR / 4)    /* a push: 0.25 s */
#define MAX_TEXTS 96
#define N_DICT 3

static int g_failed;
static pn_model *g_m;
static const pn_asr_opts g_opts = { NULL, NULL, 24, 1 };   /* raw text, 24 tokens a pass */
static pthread_mutex_t g_model_lock = PTHREAD_MUTEX_INITIALIZER;

static void check(int ok, const char *what)
{
    printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    g_failed |= !ok;
}

static void take(pthread_mutex_t *l)
{
    pthread_mutex_lock(l);
}

static void give(pthread_mutex_t *l)
{
    pthread_mutex_unlock(l);
}

static float *make_audio(size_t n, float f0, float f1, float df)
{
    float *x = malloc(n * sizeof(float));
    for (size_t i = 0; x && i < n; i++)
        x[i] = 0.3f * sinf(2.0f * 3.14159265f * f0 * (float)i / SR) +
               0.1f * sinf(2.0f * 3.14159265f * (f1 + (float)(i / 8000) * df) * (float)i / SR);
    return x;
}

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

static int same(const transcript *a, const transcript *b)
{
    if (a->n != b->n || !a->finish || !b->finish || strcmp(a->finish, b->finish) != 0)
        return 0;
    for (int i = 0; i < a->n; i++)
        if (strcmp(a->text[i], b->text[i]) != 0)
            return 0;
    return 1;
}

typedef struct {
    pn_state *st;
    const float *x;
    size_t n;
    asr_gang *gang;   /* NULL: alone, no gang */
    transcript out;
    int err;
} dictation;

static void *dictate(void *arg)
{
    dictation *d = arg;
    pn_asr_stream_opts so = { PN_ASR_STREAM_DICTATE, 1.0, 0 };
    char err[128] = "";
    if (d->gang)
        asr_gang_enter(d->gang);
    pn_asr_stream *s = pn_asr_stream_open(g_m, d->st, SR, &g_opts, &so, err, sizeof err);
    if (d->gang)
        asr_gang_leave(d->gang);
    d->err = !s;
    for (size_t at = 0; s && at + STEP <= d->n; at += STEP) {
        if (d->gang)
            asr_gang_enter(d->gang);
        int u = pn_asr_stream_push(s, d->x + at, STEP);
        pn_asr_stream_info info;
        pn_asr_stream_get(s, &info);
        if (u > 0 && d->out.n < MAX_TEXTS)
            d->out.text[d->out.n++] = strdup(info.text ? info.text : "");
        if (d->gang)
            asr_gang_leave(d->gang);
        d->err |= u < 0;
    }
    pn_asr_result r;
    if (d->gang)
        asr_gang_enter(d->gang);
    if (s && pn_asr_stream_finish(s, &r) == 0) {
        d->out.finish = strdup(r.text ? r.text : "");
        pn_asr_result_free(&r);
    } else {
        d->err = 1;
    }
    pn_asr_stream_close(s);
    if (d->gang)
        asr_gang_leave(d->gang);
    return NULL;
}

/* A thread that comes during a round joins it: A holds one round for a whole dictation (pass after pass); B enters
 * once A is in and runs one pass. B's pass ends while A is still in its round. */
static pthread_mutex_t g_join_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_join_cv = PTHREAD_COND_INITIALIZER;
static int g_a_in, g_b_done, g_a_saw_b;

typedef struct {
    asr_gang *gang;
    pn_state *st;
    const float *x;
    size_t n;
    int err;
} join_arg;

static void *long_member(void *arg)
{
    join_arg *a = arg;
    pn_asr_stream_opts so = { PN_ASR_STREAM_DICTATE, 1.0, 0 };
    char err[128] = "";
    asr_gang_enter(a->gang);
    pn_asr_stream *s = pn_asr_stream_open(g_m, a->st, SR, &g_opts, &so, err, sizeof err);
    pthread_mutex_lock(&g_join_mu);
    g_a_in = 1;
    pthread_cond_broadcast(&g_join_cv);
    pthread_mutex_unlock(&g_join_mu);
    a->err = !s;
    for (size_t at = 0; s && at + STEP <= a->n; at += STEP) {
        a->err |= pn_asr_stream_push(s, a->x + at, STEP) < 0;
        pthread_mutex_lock(&g_join_mu);
        int b = g_b_done;
        pthread_mutex_unlock(&g_join_mu);
        if (b) {
            g_a_saw_b = 1;   /* B's pass ended inside A's round */
            break;
        }
    }
    pn_asr_stream_close(s);
    asr_gang_leave(a->gang);
    return NULL;
}

static void *joiner(void *arg)
{
    join_arg *a = arg;
    pthread_mutex_lock(&g_join_mu);
    while (!g_a_in)
        pthread_cond_wait(&g_join_cv, &g_join_mu);
    pthread_mutex_unlock(&g_join_mu);
    pn_asr_stream_opts so = { PN_ASR_STREAM_DICTATE, 1.0, 0 };
    char err[128] = "";
    asr_gang_enter(a->gang);
    pn_asr_stream *s = pn_asr_stream_open(g_m, a->st, SR, &g_opts, &so, err, sizeof err);
    int u = s ? pn_asr_stream_push(s, a->x, SR) : -1;   /* 1 s: one pass */
    pn_asr_stream_close(s);
    asr_gang_leave(a->gang);
    a->err = u != 1;
    pthread_mutex_lock(&g_join_mu);
    g_b_done = 1;
    pthread_mutex_unlock(&g_join_mu);
    return NULL;
}

static void test_join(asr_gang *g, pn_state *sa, pn_state *sb, const float *xa, size_t na, const float *xb)
{
    asr_gang_set_wait_us(g, 1000000);
    join_arg a = { g, sa, xa, na, 0 }, b = { g, sb, xb, SR, 0 };
    pthread_t ta, tb;
    int ra = pthread_create(&ta, NULL, long_member, &a) == 0;
    int rb = pthread_create(&tb, NULL, joiner, &b) == 0;
    if (ra)
        pthread_join(ta, NULL);
    if (!ra) {   /* B waits for A: let it go */
        pthread_mutex_lock(&g_join_mu);
        g_a_in = 1;
        pthread_cond_broadcast(&g_join_cv);
        pthread_mutex_unlock(&g_join_mu);
    }
    if (rb)
        pthread_join(tb, NULL);
    printf("  join: B's pass %s inside A's round\n", g_a_saw_b ? "ended" : "did not end");
    check(ra && rb && !a.err && !b.err && g_a_saw_b,
          "a thread that comes during a young round joins it (one member's long chain does not hold it)");
}

int main(void)
{
    char path[256];
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    snprintf(path, sizeof path, "%s/tiny-qwen3asr.gguf", DIR);
    printf("test_asr_gang\n");
    setenv("PN_ASR_FINISH", "exact", 1);
    setenv("PN_ASR_CUDA_GEMM", "rows", 1);   /* the die: the encoder row-invariant, so a round's encoders stack */
#ifdef USE_METAL
    pn_load_opts lo = { 0 };
    lo.metal = 1;
    g_m = qwen3_asr_tiny_write(path) == 0 ? pn_load_ex(path, &lo) : NULL;
#else
    g_m = qwen3_asr_tiny_write(path) == 0 ? pn_load(path) : NULL;
#endif
    pn_state *st[N_DICT] = { 0 };
    for (int i = 0; g_m && i < N_DICT; i++)
        st[i] = pn_state_new(g_m);
    check(g_m && st[0] && st[1] && st[2], "the tiny Qwen3-ASR model loads, three states");
    size_t n[N_DICT] = { (size_t)(19.5 * SR), (size_t)(17.75 * SR), (size_t)(9.25 * SR) };
    float *x[N_DICT] = { make_audio(n[0], 220.0f, 700.0f, 150.0f), make_audio(n[1], 330.0f, 1100.0f, -120.0f),
                         make_audio(n[2], 180.0f, 520.0f, 90.0f) };
    if (!g_m || !st[0] || !st[1] || !st[2] || !x[0] || !x[1] || !x[2]) {
        printf("test_asr_gang: FAILED\n");
        return 1;
    }
    int stacks = pn_llama_rows_multi_ready(g_m);
    printf("  decoder rows %s\n", stacks ? "stack on the die" : "run one at a time (gang forced)");
    if (!stacks)
        setenv("PN_ASR_GANG", "1", 1);
    check(pn_llama_kv_sets(g_m, N_DICT) == 0, "a KV set per dictation");
    dictation alone[N_DICT], ganged[N_DICT];
    int ok = 1;
    for (int i = 0; i < N_DICT; i++) {
        alone[i] = (dictation){ st[i], x[i], n[i], NULL, { { 0 }, 0, NULL }, 0 };
        dictate(&alone[i]);
        ok &= !alone[i].err && alone[i].out.n >= 3;
        printf("  %c alone: %d live texts, finish \"%.40s\"\n", 'A' + i, alone[i].out.n,
               alone[i].out.finish ? alone[i].out.finish : "(none)");
    }
    check(ok && !same(&alone[0].out, &alone[1].out), "each dictation alone: several live passes, different texts");

    setenv("PN_ASR_GANG_WAIT_US", "1000000", 1);   /* a step waits for every member: the calls meet and stack */
    asr_gang *g = asr_gang_for(g_m, &g_model_lock, take, give);
    check(g != NULL, "the model has a gang");
    for (int pass = 0; g && pass < 2; pass++) {
        if (pass == 1) {   /* no waiting: other calls share each step; the texts stay the same */
            setenv("PN_ASR_GANG_WAIT_US", "0", 1);
            asr_gang_set_wait_us(g, 0);
        }
        pthread_t th[N_DICT];
        int started[N_DICT] = { 0 };
        for (int i = 0; i < N_DICT; i++) {
            ganged[i] = (dictation){ st[i], x[i], n[i], g, { { 0 }, 0, NULL }, 0 };
            started[i] = pthread_create(&th[i], NULL, dictate, &ganged[i]) == 0;
        }
        for (int i = 0; i < N_DICT; i++)
            if (started[i])
                pthread_join(th[i], NULL);
        unsigned long rounds = 0;
        int most = 0;
        asr_gang_stats(g, &rounds, &most);
        printf("  %s: %lu rounds, the largest stacked call %d sessions\n", pass ? "no wait" : "wait for all", rounds,
               most);
        for (int i = 0; i < N_DICT; i++) {
            int eq = started[i] && !ganged[i].err && same(&ganged[i].out, &alone[i].out);
            printf("  %c in rounds: %d live texts, finish \"%.40s\"%s\n", 'A' + i, ganged[i].out.n,
                   ganged[i].out.finish ? ganged[i].out.finish : "(none)", eq ? "" : " (differs from alone)");
            ok &= eq;
        }
        check(ok, pass ? "rounds that do not wait: each = alone, byte for byte"
                       : "three dictations at once in rounds: each = alone, byte for byte");
        if (stacks && pass == 0)
            check(most >= 2, "their steps, rows or encoders ran stacked (a call of one kind held 2 or more sessions)");
        for (int i = 0; i < N_DICT; i++)
            transcript_free(&ganged[i].out);
    }
    if (g)
        test_join(g, st[0], st[1], x[0], n[0], x[1]);
    for (int i = 0; i < N_DICT; i++) {
        transcript_free(&alone[i].out);
        free(x[i]);
        pn_state_free(st[i]);
    }
    pn_model_free(g_m);
    printf(g_failed ? "test_asr_gang: FAILED\n" : "test_asr_gang: all passed\n");
    return g_failed;
}
