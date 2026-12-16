/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * G3 replay hooks (port spec §6.9): dump the discrete choices of a run (QSA top-k block selections
 * and MoE top-k routings), and replay another run's choices. Off unless one of the four environment
 * variables is set; the switches are read once.
 *
 * One record layout for both kinds: int32 il, p, n, k; float values[n]; int32 chosen[k].
 *   QWEN4EXP_IDX_DUMP / QWEN4EXP_IDX_REPLAY        indexer: n = blocks, values = scores, chosen = blocks
 *   QWEN4EXP_ROUTER_DUMP / QWEN4EXP_ROUTER_REPLAY  router:  n = experts, values = logits, chosen = experts
 */
#include "qwen4exp.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REPLAY_MAX_LAYER 64
#define REPLAY_MAX_POS   65536
#define RECORD_HEADER_BYTES 16

typedef struct {
    const char *dump_env, *replay_env, *what;
    FILE *dump;
    int dump_state;     /* 0 unchecked, 1 on, -1 off */
    int replay_state;
    char *buf;
    long *at;           /* [layer][pos] -> byte offset of the chosen ids + 1 */
} choice_file;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t g_once = PTHREAD_ONCE_INIT;
static int g_any_on, g_idx_dump_on, g_router_dump_on, g_idx_replay_on, g_router_replay_on;
static choice_file g_idx = { "QWEN4EXP_IDX_DUMP", "QWEN4EXP_IDX_REPLAY", "indexer selections", NULL, 0, 0,
                             NULL, NULL };
static choice_file g_rt = { "QWEN4EXP_ROUTER_DUMP", "QWEN4EXP_ROUTER_REPLAY", "router choices", NULL, 0, 0,
                            NULL, NULL };

static void read_switches(void) {
    g_idx_dump_on = getenv(g_idx.dump_env) != NULL;
    g_idx_replay_on = getenv(g_idx.replay_env) != NULL;
    g_router_dump_on = getenv(g_rt.dump_env) != NULL;
    g_router_replay_on = getenv(g_rt.replay_env) != NULL;
    g_any_on = g_idx_dump_on || g_idx_replay_on || g_router_dump_on || g_router_replay_on;
}

static void switches_once(void) {
    pthread_once(&g_once, read_switches);
}

int pn_qwen4exp_replay_any_on(void) {
    switches_once();
    return g_any_on;
}

int pn_qwen4exp_idx_dump_on(void) {
    switches_once();
    return g_idx_dump_on;
}

int pn_qwen4exp_router_dump_on(void) {
    switches_once();
    return g_router_dump_on;
}

static void dump_record(choice_file *f, int il, int p, int n, const float *values, const int *chosen, int k) {
    pthread_mutex_lock(&g_mu);
    if (f->dump_state == 0) {
        const char *path = getenv(f->dump_env);
        f->dump = path ? fopen(path, "wb") : NULL;
        f->dump_state = f->dump ? 1 : -1;
    }
    if (f->dump_state == 1) {
        const int hdr[4] = { il, p, n, k };
        fwrite(hdr, sizeof(int), 4, f->dump);
        fwrite(values, sizeof(float), (size_t)n, f->dump);
        fwrite(chosen, sizeof(int), (size_t)k, f->dump);
        fflush(f->dump);
    }
    pthread_mutex_unlock(&g_mu);
}

/* Index the replay file once: (layer, position) -> where that record's chosen ids start. */
static void load_replay(choice_file *f) {
    f->replay_state = -1;
    const char *path = getenv(f->replay_env);
    FILE *fp = path ? fopen(path, "rb") : NULL;
    if (!fp)
        return;
    fseek(fp, 0, SEEK_END);
    const long len = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    f->buf = malloc((size_t)len);
    f->at = calloc((size_t)REPLAY_MAX_LAYER * REPLAY_MAX_POS, sizeof(long));
    if (f->buf && f->at && fread(f->buf, 1, (size_t)len, fp) == (size_t)len) {
        long o = 0, count = 0;
        while (o + RECORD_HEADER_BYTES <= len) {
            const int *h = (const int *)(f->buf + o);
            const long need = RECORD_HEADER_BYTES + 4L * h[2] + 4L * h[3];
            if (h[0] < 0 || h[0] >= REPLAY_MAX_LAYER || h[1] < 0 || h[1] >= REPLAY_MAX_POS || o + need > len)
                break;
            f->at[(size_t)h[0] * REPLAY_MAX_POS + h[1]] = o + RECORD_HEADER_BYTES + 4L * h[2] + 1;
            o += need;
            count++;
        }
        f->replay_state = 1;
        fprintf(stderr, "qwen4exp: replaying %ld %s from %s\n", count, f->what, path);
    }
    fclose(fp);
}

/* The replay file's chosen ids at (il, p), or NULL (no replay, no record, other shape). */
static const int *replay_record(choice_file *f, int il, int p, int n, int k) {
    const int *r = NULL;
    pthread_mutex_lock(&g_mu);
    if (f->replay_state == 0)
        load_replay(f);
    if (f->replay_state == 1 && il < REPLAY_MAX_LAYER && p < REPLAY_MAX_POS) {
        const long at = f->at[(size_t)il * REPLAY_MAX_POS + p];
        const int *h = at ? (const int *)(f->buf + at - 1 - RECORD_HEADER_BYTES - 4L * n) : NULL;
        if (h && h[2] == n && h[3] == k)
            r = (const int *)(f->buf + at - 1);
    }
    pthread_mutex_unlock(&g_mu);
    return r;
}

void pn_qwen4exp_idx_dump(int il, int p, int n_blocks, const float *scores, const int *sel_blocks,
                          int budget) {
    if (pn_qwen4exp_idx_dump_on())
        dump_record(&g_idx, il, p, n_blocks, scores, sel_blocks, budget);
}

const int *pn_qwen4exp_idx_replay(int il, int p, int n_blocks, int budget) {
    switches_once();
    return g_idx_replay_on ? replay_record(&g_idx, il, p, n_blocks, budget) : NULL;
}

void pn_qwen4exp_router_dump(int il, int p, int n_expert, const float *logits, const int *top, int k) {
    if (pn_qwen4exp_router_dump_on())
        dump_record(&g_rt, il, p, n_expert, logits, top, k);
}

const int *pn_qwen4exp_router_replay(int il, int p, int n_expert, int k) {
    switches_once();
    return g_router_replay_on ? replay_record(&g_rt, il, p, n_expert, k) : NULL;
}
