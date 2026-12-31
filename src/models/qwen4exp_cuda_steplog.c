/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_cuda_steplog.c
 * @brief  `PN_QWEN4_STEP_LEDGER=<file>`: one line per Qwen4 K80 pass (step, batched step or
 *         prefill pass) that splits its host wall time by phase and counts its driver calls.
 *
 * WHY. Without graphs every kernel of a pass is one host launch call, issued by one thread
 * for all the dies. If the host's issue time is most of the wall and the final drain is
 * short, the dies wait on the host (launch-bound) and fewer host calls (graphs, fusion) is
 * the lever; if the drain is long, the dies are the limit and kernel time is.
 *
 * HOW. Host phases are CLOCK_MONOTONIC laps on the pass's thread: each lap charges the time
 * and the kernel launches since the previous lap to one phase. GPU spans come from timing
 * events on rank 0's die of each stage (stage begin / end, and the head on the last stage).
 * The call census (launches, syncs, copies and bytes) is diffed over the pass.
 * Unset, every hook is one branch.
 *
 * Line (tab-separated key=value): kind n pos wall <phase>_ms <phase>_l ... s<i>_gpu head_gpu
 * launches syncs h2d h2d_b d2h d2h_b d2d d2d_b peer peer_b.
 *
 * `PN_QWEN4_STEP_LEDGER_INJECT=<phase>:<us>` sleeps us microseconds inside that phase's lap
 * (the harness check): it must land in that phase and in wall, nowhere else.
 *
 * `PN_QWEN4_STEP_LEDGER_GPU=1` also records a timing event on rank 0's die at every lap inside
 * a stage; the span from the stage's previous point to a lap's event is charged to that lap's
 * phase as `<phase>_g` (rank 0's stream time of the kernels issued in that lap, waits on the
 * other rank included). The events cost host time, so the host laps of such a run are not
 * the plain run's. A pipelined step (`kind=pipe`) issues two stages' layers interleaved, so it
 * records no GPU laps.
 *
 * @status Instrument only.
 * @issues Single writer: one pass at a time per handle.
 * @todo   None
 */
#ifdef USE_CUDA

#include "qwen4exp_cuda_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct pn_qwen4exp_cuda pn_q4c;

#define SLOG_LAP_EV 1024                  /* GPU lap events per stage per pass (~14 per layer; one stage may hold 40) */

static const char *const PHASE[PN_Q4L_N] = { "setup", "embed", "engram", "ple", "hc", "gdn",
                                             "qsa", "xchg", "out", "moe_up", "moe_down",
                                             "combine", "handoff", "head", "drain", "read" };

struct pn_q4c_steplog {
    FILE *f;
    int inject_phase, inject_us;
    const char *kind;
    int n, pos;
    double t0, t;
    double ms[PN_Q4L_N];
    unsigned long long launches[PN_Q4L_N], l_prev;
    fc_call_census c0;
    fc_event *ev[PN_Q4C_MAX_STAGES][2];   /* stage begin / end on rank 0's die */
    fc_event *head_end;
    int ev_set[PN_Q4C_MAX_STAGES], head_set;
    int gpu_laps, in_stage;               /* PN_QWEN4_STEP_LEDGER_GPU; the open stage, or -1 */
    fc_event *lap_ev[PN_Q4C_MAX_STAGES][SLOG_LAP_EV];
    unsigned char lap_ph[PN_Q4C_MAX_STAGES][SLOG_LAP_EV];
    int n_lap[PN_Q4C_MAX_STAGES];
};

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int phase_of(const char *name, size_t len) {
    for (int i = 0; i < PN_Q4L_N; i++)
        if (strlen(PHASE[i]) == len && strncmp(PHASE[i], name, len) == 0)
            return i;
    return -1;
}

int pn_q4c_slog_open(pn_q4c *g) {
    const char *path = getenv("PN_QWEN4_STEP_LEDGER");
    if (!path || !*path)
        return 0;
    struct pn_q4c_steplog *L = calloc(1, sizeof(*L));
    if (!L)
        return -1;
    L->inject_phase = -1;
    const char *inj = getenv("PN_QWEN4_STEP_LEDGER_INJECT");
    const char *colon = inj ? strchr(inj, ':') : NULL;
    if (colon) {
        L->inject_phase = phase_of(inj, (size_t)(colon - inj));
        L->inject_us = atoi(colon + 1);
    }
    L->f = fopen(path, "a");
    for (int s = 0; L->f && s < g->n_stage; s++)
        for (int e = 0; e < 2; e++)
            L->ev[s][e] = fc_tevent_create_ctx(g->die[s][0].ctx);
    L->head_end = L->f ? fc_tevent_create_ctx(g->die[g->n_stage - 1][0].ctx) : NULL;
    const char *gl = getenv("PN_QWEN4_STEP_LEDGER_GPU");
    L->gpu_laps = gl && gl[0] == '1';
    int ok = L->f && L->head_end;
    for (int s = 0; ok && L->gpu_laps && s < g->n_stage; s++)
        for (int i = 0; ok && i < SLOG_LAP_EV; i++)
            ok = (L->lap_ev[s][i] = fc_tevent_create_ctx(g->die[s][0].ctx)) != NULL;
    if (!ok) {
        fprintf(stderr, "qwen4exp cuda: step ledger %s: cannot open or no timing events\n", path);
        pn_q4c_slog_close(L);
        return -1;
    }
    fc_call_census_enable(1);
    g->slog = L;
    return 0;
}

void pn_q4c_slog_close(struct pn_q4c_steplog *L) {
    if (!L)
        return;
    for (int s = 0; s < PN_Q4C_MAX_STAGES; s++)
        for (int e = 0; e < 2; e++)
            if (L->ev[s][e])
                fc_event_free(L->ev[s][e]);
    for (int s = 0; s < PN_Q4C_MAX_STAGES; s++)
        for (int i = 0; i < SLOG_LAP_EV; i++)
            if (L->lap_ev[s][i])
                fc_event_free(L->lap_ev[s][i]);
    if (L->head_end)
        fc_event_free(L->head_end);
    if (L->f)
        fclose(L->f);
    free(L);
}

void pn_q4c_slog_begin(pn_q4c *g, const char *kind, int n, int pos) {
    struct pn_q4c_steplog *L = g->slog;
    if (!L)
        return;
    L->kind = kind;
    L->n = n;
    L->pos = pos;
    memset(L->ms, 0, sizeof(L->ms));
    memset(L->launches, 0, sizeof(L->launches));
    memset(L->ev_set, 0, sizeof(L->ev_set));
    memset(L->n_lap, 0, sizeof(L->n_lap));
    L->head_set = 0;
    L->in_stage = -1;
    fc_call_census_read(&L->c0);
    L->l_prev = L->c0.launches;
    L->t0 = L->t = now_s();
}

void pn_q4c_slog_lap(pn_q4c *g, int phase) {
    struct pn_q4c_steplog *L = g->slog;
    if (!L || phase < 0 || phase >= PN_Q4L_N)
        return;
    if (phase == L->inject_phase && L->inject_us > 0) {
        const struct timespec d = { L->inject_us / 1000000, (long)(L->inject_us % 1000000) * 1000L };
        nanosleep(&d, NULL);
    }
    fc_call_census c;
    fc_call_census_read(&c);
    const double t = now_s();
    L->ms[phase] += 1e3 * (t - L->t);
    L->launches[phase] += c.launches - L->l_prev;
    L->l_prev = c.launches;
    const int s = L->in_stage;
    if (L->gpu_laps && s >= 0 && L->n_lap[s] < SLOG_LAP_EV &&
        fc_tevent_record_ctx(g->die[s][0].ctx, L->lap_ev[s][L->n_lap[s]]) == 0)
        L->lap_ph[s][L->n_lap[s]++] = (unsigned char)phase;
    L->t = L->gpu_laps ? now_s() : t;   /* the event record is not the next phase's host time */
}

/* A GPU point on rank 0's die of stage s: which = 0 begin, 1 end, 2 head end (last stage). */
void pn_q4c_slog_gpu(pn_q4c *g, int s, int which) {
    struct pn_q4c_steplog *L = g->slog;
    if (!L || s < 0 || s >= g->n_stage)
        return;
    if (which == 2) {
        L->head_set = fc_tevent_record_ctx(g->die[s][0].ctx, L->head_end) == 0;
        return;
    }
    if (fc_tevent_record_ctx(g->die[s][0].ctx, L->ev[s][which]) == 0)
        L->ev_set[s] |= 1 << which;
    L->in_stage = which == 0 && strcmp(L->kind, "pipe") != 0 ? s : -1;   /* pipe: stages interleave */
}

/* After the pass has drained: the line. */
void pn_q4c_slog_end(pn_q4c *g) {
    struct pn_q4c_steplog *L = g->slog;
    if (!L)
        return;
    fc_call_census c;
    fc_call_census_read(&c);
    const double wall = 1e3 * (now_s() - L->t0);
    fprintf(L->f, "kind=%s\tn=%d\tpos=%d\twall=%.3f", L->kind, L->n, L->pos, wall);
    for (int i = 0; i < PN_Q4L_N; i++)
        fprintf(L->f, "\t%s_ms=%.3f\t%s_l=%llu", PHASE[i], L->ms[i], PHASE[i], L->launches[i]);
    for (int s = 0; s < g->n_stage; s++) {
        float ms = -1.0f;
        if (L->ev_set[s] == 3 && fc_tevent_elapsed_ms(L->ev[s][0], L->ev[s][1], &ms) != 0)
            ms = -1.0f;
        fprintf(L->f, "\ts%d_gpu=%.3f", s, ms);
    }
    float hm = -1.0f;
    const int last = g->n_stage - 1;
    if (L->head_set && (L->ev_set[last] & 2) &&
        fc_tevent_elapsed_ms(L->ev[last][1], L->head_end, &hm) != 0)
        hm = -1.0f;
    fprintf(L->f, "\thead_gpu=%.3f", hm);
    if (L->gpu_laps) {
        double gm[PN_Q4L_N] = { 0 };
        for (int s = 0; s < g->n_stage; s++) {
            fc_event *prev = (L->ev_set[s] & 1) ? L->ev[s][0] : NULL;
            for (int i = 0; prev && i < L->n_lap[s]; i++) {
                float ms = 0.0f;
                if (fc_tevent_elapsed_ms(prev, L->lap_ev[s][i], &ms) == 0)
                    gm[L->lap_ph[s][i]] += ms;
                prev = L->lap_ev[s][i];
            }
        }
        for (int i = 0; i < PN_Q4L_N; i++)
            fprintf(L->f, "\t%s_g=%.3f", PHASE[i], gm[i]);
    }
    fprintf(L->f, "\tlaunches=%llu\tsyncs=%llu\th2d=%llu\th2d_b=%llu\td2h=%llu\td2h_b=%llu"
                  "\td2d=%llu\td2d_b=%llu\tpeer=%llu\tpeer_b=%llu\n",
            c.launches - L->c0.launches, c.syncs - L->c0.syncs,
            (c.h2d_sync + c.h2d_async) - (L->c0.h2d_sync + L->c0.h2d_async), c.h2d_bytes - L->c0.h2d_bytes,
            (c.d2h_sync + c.d2h_async) - (L->c0.d2h_sync + L->c0.d2h_async), c.d2h_bytes - L->c0.d2h_bytes,
            c.d2d - L->c0.d2d, c.d2d_bytes - L->c0.d2d_bytes, c.peer - L->c0.peer,
            c.peer_bytes - L->c0.peer_bytes);
    fflush(L->f);
}

#endif /* USE_CUDA */
