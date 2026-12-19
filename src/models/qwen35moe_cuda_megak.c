/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen35moe_cuda_megak.c
 * @brief  qwen35moe K80 decode: the graph sites' capture as a megakernel (foundry fc_megak).
 *
 * @status Lever (K80 decode). Off by default (QWEN35_MEGAK=1 turns it on).
 * @issues A tensor-parallel site (two ranks' streams in one capture) still captures a graph.
 * @todo   None
 *
 * WHY. A graph pays the device's launch boundary between every two of its kernels. A recorded
 * chain replayed in one persistent kernel per die runs the same kernel bodies (same threads, same
 * order, so the same bits) with a grid barrier between dependent ops instead.
 *
 * HOW. The forward's graph sites (the single-token segment, the verify segment, the batched
 * decode's per-layer graphs) keep their keys, their lazy capture and their drop rules; only the
 * capture changes. qw_cap_begin starts a megakernel recording instead of a graph capture: the
 * body's launches become ops (a kernel with a registered body) or launch items (any other), and
 * nothing runs. qw_cap_end uploads the table and captures ONE replay of it into a graph (its
 * barrier epochs come from the device, so the graph replays it any number of times). The site
 * then launches that graph as before: per segment a few graph nodes (megakernel runs and the
 * launch items between them), no host issue. The table lives as long as its graph
 * (qw_graph_free frees both).
 *
 * Abort. Every wait inside the megakernel is bounded; a timeout sets the die's abort word and the
 * launch stops. Each replay copies the word to the host after its items; qw_megak_pass_check
 * reads it (no extra sync) after a pass's last sync and fails the pass loudly. The megakernel is
 * then off for the process: every megakernel graph refuses its next launch, its site drops it and
 * captures a plain graph (or runs direct). Logged.
 *
 * Knobs (measured arms): QWEN35_MEGAK_GRID (physical blocks; 0 = all resident),
 * QWEN35_MEGAK_BARRIER=flags (default the counter barrier), QWEN35_MEGAK_VERBOSE=1 (one line per
 * recorded table: ops, barriers, launch items). Test only: QWEN35_MEGAK_RED=drop (no barriers:
 * the rows must change), =timeout (every barrier waits for one block more than the grid: the
 * first replay must abort within ~50 ms and the pass must fail).
 */
#ifdef USE_CUDA

#include "qwen35moe_cuda_megak.h"
#include "cuda/fc_megak.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MK_CTX_MAX = 16 };

typedef struct {
    fc_graph *gr;
    fc_megak_tab *tab;
} mk_entry;

static pthread_mutex_t mk_lock = PTHREAD_MUTEX_INITIALIZER;
static int mk_env = -1;          /* QWEN35_MEGAK */
static int mk_aborted;           /* a replay aborted: off for the process */
static fc_cuda_ctx *mk_ctx[MK_CTX_MAX];
static int mk_ctx_ok[MK_CTX_MAX], mk_n_ctx;
static mk_entry *mk_tabs;
static int mk_n_tabs, mk_cap_tabs;
static _Thread_local int mk_recording;   /* this thread's open capture is a recording */

static int env_int(const char *name, int dflt)
{
    const char *v = getenv(name);
    return v && v[0] ? atoi(v) : dflt;
}

int qw_megak_on(void)
{
    if (mk_env < 0)
        mk_env = env_int("QWEN35_MEGAK", 0) == 1;
    return mk_env && !__atomic_load_n(&mk_aborted, __ATOMIC_ACQUIRE);
}

/* ctx can run the megakernel; configured the first time (lock held). */
static int mk_ctx_ready(fc_cuda_ctx *ctx)
{
    for (int i = 0; i < mk_n_ctx; i++)
        if (mk_ctx[i] == ctx)
            return mk_ctx_ok[i];
    if (mk_n_ctx == MK_CTX_MAX)
        return 0;
    const int ok = fc_megak_available_ctx(ctx);
    if (ok) {
        const char *bar = getenv("QWEN35_MEGAK_BARRIER");
        const char *red = getenv("QWEN35_MEGAK_RED");
        fc_megak_cfg c;
        memset(&c, 0, sizeof(c));
        c.grid = env_int("QWEN35_MEGAK_GRID", 0);
        c.barrier = bar && strcmp(bar, "flags") == 0 ? 1 : 0;
        c.device_epoch = 1;   /* every replay is a graph launch */
        if (red && strcmp(red, "drop") == 0)
            c.drop_barriers = 1;
        if (red && strcmp(red, "timeout") == 0) {   /* ~50 ms per wait at 875 MHz, then abort */
            c.extra_arrivals = 1;
            c.spin_clocks = 43750000LL;
        }
        fc_megak_config_ctx(ctx, &c);
    } else {
        fprintf(stderr, "qwen35moe megakernel: unavailable on a die; its graphs stay graphs\n");
    }
    mk_ctx[mk_n_ctx] = ctx;
    mk_ctx_ok[mk_n_ctx++] = ok;
    return ok;
}

int qw_cap_begin(fc_cuda_ctx *ctx)
{
    mk_recording = 0;
    if (qw_megak_on()) {
        pthread_mutex_lock(&mk_lock);
        const int ok = mk_ctx_ready(ctx);
        pthread_mutex_unlock(&mk_lock);
        if (ok) {
            if (fc_megak_record_begin(ctx) != 0)
                return -1;
            mk_recording = 1;
            return 0;
        }
    }
    return fc_graph_begin_ctx(ctx);
}

static int mk_register(fc_graph *gr, fc_megak_tab *tab)
{
    pthread_mutex_lock(&mk_lock);
    int rc = 0;
    if (mk_n_tabs == mk_cap_tabs) {
        const int cap = mk_cap_tabs ? 2 * mk_cap_tabs : 64;
        mk_entry *t = realloc(mk_tabs, (size_t)cap * sizeof(*t));
        if (t) {
            mk_tabs = t;
            mk_cap_tabs = cap;
        } else {
            rc = -1;
        }
    }
    if (rc == 0)
        mk_tabs[mk_n_tabs++] = (mk_entry){ gr, tab };
    pthread_mutex_unlock(&mk_lock);
    return rc;
}

fc_graph *qw_cap_end(fc_cuda_ctx *ctx)
{
    if (!mk_recording)
        return fc_graph_end_ctx(ctx);
    mk_recording = 0;
    fc_megak_tab *tab = fc_megak_record_end(ctx);
    if (!tab)
        return NULL;
    if (env_int("QWEN35_MEGAK_VERBOSE", 0))
        fprintf(stderr, "qwen35moe megakernel: table %d ops, %d barriers, %d megakernel runs, "
                "%d launch items, %zu bytes\n", fc_megak_tab_ops(tab), fc_megak_tab_barriers(tab),
                fc_megak_tab_runs(tab), fc_megak_tab_launches(tab), fc_megak_tab_bytes(tab));
    fc_graph *gr = NULL;
    if (fc_graph_begin_ctx(ctx) == 0) {
        const int lrc = fc_megak_launch(tab);
        gr = fc_graph_end_ctx(ctx);
        if (lrc != 0) {
            fc_graph_free(gr);
            gr = NULL;
        }
    }
    if (!gr || mk_register(gr, tab) != 0) {
        fc_graph_free(gr);
        fc_megak_tab_free(tab);
        return NULL;
    }
    return gr;
}

/* Index of gr in the table list, or -1 (lock held). */
static int mk_find(const fc_graph *gr)
{
    for (int i = 0; i < mk_n_tabs; i++)
        if (mk_tabs[i].gr == gr)
            return i;
    return -1;
}

int qw_graph_launch(fc_graph *gr)
{
    if (__atomic_load_n(&mk_aborted, __ATOMIC_ACQUIRE)) {
        pthread_mutex_lock(&mk_lock);
        const int mk = mk_find(gr) >= 0;
        pthread_mutex_unlock(&mk_lock);
        if (mk)
            return -1;
    }
    return fc_graph_launch(gr);
}

void qw_graph_free(fc_graph *gr)
{
    if (!gr)
        return;
    fc_megak_tab *tab = NULL;
    pthread_mutex_lock(&mk_lock);
    const int i = mk_find(gr);
    if (i >= 0) {
        tab = mk_tabs[i].tab;
        mk_tabs[i] = mk_tabs[--mk_n_tabs];
    }
    pthread_mutex_unlock(&mk_lock);
    fc_graph_free(gr);
    fc_megak_tab_free(tab);
}

int qw_megak_pass_check(fc_cuda_ctx *const *ctx, int n)
{
    if (mk_env != 1)
        return 0;
    int bad = 0;
    for (int i = 0; i < n; i++) {
        if (!ctx[i])
            continue;
        pthread_mutex_lock(&mk_lock);
        int known = 0;
        for (int j = 0; j < mk_n_ctx; j++)
            known |= mk_ctx[j] == ctx[i] && mk_ctx_ok[j];
        pthread_mutex_unlock(&mk_lock);
        const int ab = known ? fc_megak_poll(ctx[i]) : 0;
        if (!ab)
            continue;
        fprintf(stderr, "qwen35moe megakernel: die %d aborted at op %d (a wait timed out); the "
                "pass fails, megakernel off from now on\n", i, ab - 1);
        bad = 1;
    }
    if (bad)
        __atomic_store_n(&mk_aborted, 1, __ATOMIC_RELEASE);
    return bad ? -1 : 0;
}

#endif /* USE_CUDA */
