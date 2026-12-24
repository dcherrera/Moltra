/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_log.c
 * @brief  Log sink (pn_set_log_fn / pn_logf) and the per-thread last message.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "pn_log.h"

#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

#include "../../include/moltra.h"

#define PN_LOG_LINE_MAX 1024

typedef struct {
    pn_log_fn fn;
    void *user;
} log_sink;

static _Atomic(log_sink *) g_sink;
static log_sink g_sinks[2];
static atomic_int g_sink_next;
static _Thread_local char t_last[PN_LOG_LINE_MAX];

void pn_set_log_fn(pn_log_fn fn, void *user)
{
    /* Two slots so a reader never sees a half-written pair while the sink changes. */
    int slot = atomic_fetch_add(&g_sink_next, 1) & 1;
    g_sinks[slot].fn = fn;
    g_sinks[slot].user = user;
    atomic_store(&g_sink, fn ? &g_sinks[slot] : NULL);
}

void pn_logf(const char *fmt, ...)
{
    char line[PN_LOG_LINE_MAX];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);
    size_t n = strlen(line);
    while (n && line[n - 1] == '\n')
        line[--n] = 0;
    memcpy(t_last, line, n + 1);
    log_sink *s = atomic_load(&g_sink);
    if (s && s->fn)
        s->fn(line, s->user);
    else
        fprintf(stderr, "%s\n", line);
}

const char *pn_log_last(void)
{
    return t_last;
}

void pn_log_clear(void)
{
    t_last[0] = 0;
}
