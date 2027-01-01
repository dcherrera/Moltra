/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2027 David (Corey) Herrera */
/**
 * @file   llama_cuda_prof.c
 * @brief  The op profile (llama_cuda_prof.h). One table for the process: the die's calls are serialised (one
 *         caller at a time per model), which is all a diagnostic run needs.
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "llama_cuda_prof.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef USE_CUDA
#include "cuda/fc_cuda.h"
#endif

static const char *const k_names[PF_N] = { "stage", "norm", "qkv", "qkrope", "kvapp", "attn", "o", "add",
                                           "gateup", "silu", "down", "head", "enc_stem", "enc_gemm", "enc_attn",
                                           "enc_other", "step_mv", "step_attn", "step_other", "step_head" };
static double g_ms[PF_N], g_last;
static long g_n[PF_N];

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return 1e3 * (double)ts.tv_sec + 1e-6 * (double)ts.tv_nsec;
}

int pn_cuda_prof_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("PN_CUDA_OP_PROF");
        on = v && v[0] && v[0] != '0';
    }
    return on;
}

void pn_cuda_prof_begin(void *ctx)
{
    if (!pn_cuda_prof_on())
        return;
#ifdef USE_CUDA
    fc_sync_ctx((fc_cuda_ctx *)ctx);
#else
    (void)ctx;
#endif
    g_last = now_ms();
}

void pn_cuda_prof_mark(void *ctx, int cat)
{
    if (!pn_cuda_prof_on() || cat < 0 || cat >= PF_N)
        return;
#ifdef USE_CUDA
    fc_sync_ctx((fc_cuda_ctx *)ctx);
#else
    (void)ctx;
#endif
    double t = now_ms();
    g_ms[cat] += t - g_last;
    g_n[cat]++;
    g_last = t;
}

void pn_cuda_prof_take(double *ms, long *n)
{
    memcpy(ms, g_ms, sizeof g_ms);
    memcpy(n, g_n, sizeof g_n);
    memset(g_ms, 0, sizeof g_ms);
    memset(g_n, 0, sizeof g_n);
}

void pn_cuda_prof_format(const double *ms, const long *n, char *buf, int cap)
{
    int at = 0;
    if (cap > 0)
        buf[0] = 0;
    for (int i = 0; i < PF_N && at >= 0 && at < cap; i++)
        if (n[i] > 0)
            at += snprintf(buf + at, (size_t)(cap - at), "%s%s %.1f/%ld", at ? " " : "", k_names[i], ms[i], n[i]);
}
