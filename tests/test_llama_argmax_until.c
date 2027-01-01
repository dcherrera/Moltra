/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2027 David (Corey) Herrera */
/**
 * @file   test_llama_argmax_until.c
 * @brief  pn_llama_prefill_argmax_until and pn_llama_seq.expect on the tiny Qwen3-ASR decoder: every argmax up to
 *         and including the first that differs from expect, and every one past n_expect, equal
 *         pn_llama_prefill_argmax's, alone and in a stacked pn_llama_rows_multi call; with no difference every row
 *         equals it. On the die the head stops: the expected rows past the head batch that held the first
 *         difference come back -1 (elsewhere every row is computed).
 * @status Done.
 * @issues None
 * @todo   None
 *
 * Red proof: CUDA -DPN_LLAMA_CUDA_RED=14 (a sequence's head stops after its first batch, missed or not) fails it.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/models/llama.h"
#include "qwen3_asr_tiny.h"

#define DIR "build/test_llama_argmax_until"
#define N 200        /* rows a call */
#define FROM 10      /* argmax from this row */
#define NA (N - FROM)
#define NEXP 150     /* expected leading argmax */
#define MISS 100     /* the first difference (in the 64-row head batch [64, 128)) */
#define BATCH_END 128

static int g_failed;

static void check(int ok, const char *what)
{
    printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    g_failed |= !ok;
}

static void tokens(uint32_t *t, uint32_t seed)
{
    for (int i = 0; i < N; i++) {
        seed = seed * 1664525u + 1013904223u;
        t[i] = 8 + (seed >> 8) % 480;
    }
}

/* got[i] == want[i] for i in [lo, hi) */
static int same_range(const int *got, const int *want, int lo, int hi)
{
    for (int i = lo; i < hi; i++)
        if (got[i] != want[i])
            return 0;
    return 1;
}

static int count_unset(const int *a, int lo, int hi)
{
    int k = 0;
    for (int i = lo; i < hi; i++)
        k += a[i] == -1;
    return k;
}

int main(void)
{
    char path[256];
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    snprintf(path, sizeof path, "%s/tiny-qwen3asr.gguf", DIR);
    printf("test_llama_argmax_until\n");
    pn_model *m = qwen3_asr_tiny_write(path) == 0 ? pn_load(path) : NULL;
    pn_state *sa = m ? pn_state_new(m) : NULL, *sb = m ? pn_state_new(m) : NULL;
    check(m && sa && sb, "the tiny Qwen3-ASR decoder loads, two states");
    if (!m || !sa || !sb) {
        printf("test_llama_argmax_until: FAILED\n");
        return 1;
    }
    int die = 0;
#ifdef USE_CUDA
    die = m->forward == pn_llama_forward_cuda;
#endif
    printf("  %s\n", die ? "on the die" : "not on a die: every row computed");
    uint32_t ta[N], tb[N];
    tokens(ta, 7u);
    tokens(tb, 99u);
    int fa[NA], fb[NA], ua[NA], ub[NA], ea[NEXP], eb[NEXP];
    pn_state_reset(sa);
    pn_state_reset(sb);
    check(pn_llama_prefill_argmax(m, ta, NULL, N, FROM, sa, fa) == 0 &&
              pn_llama_prefill_argmax(m, tb, NULL, N, FROM, sb, fb) == 0,
          "the full argmax rows, two prompts");
    memcpy(ea, fa, sizeof ea);
    ea[MISS] = (fa[MISS] + 1) % 512;   /* a's first difference */
    memcpy(eb, fb, sizeof eb);         /* b: none */

    for (int i = 0; i < NA; i++)
        ua[i] = -7;
    pn_state_reset(sa);
    int rc = pn_llama_prefill_argmax_until(m, ta, NULL, N, FROM, ea, NEXP, sa, ua);
    check(rc == 0 && sa->pos == N, "alone: the call runs, every row appended");
    check(same_range(ua, fa, 0, MISS + 1), "alone: every argmax up to and including the first difference");
    check(same_range(ua, fa, NEXP, NA), "alone: every argmax past n_expect");
    if (die)
        check(count_unset(ua, BATCH_END, NEXP) == NEXP - BATCH_END && same_range(ua, fa, MISS + 1, BATCH_END),
              "alone, on the die: the head stops after the batch of the first difference");

    for (int i = 0; i < NA; i++)
        ub[i] = -7;
    pn_state_reset(sb);
    rc = pn_llama_prefill_argmax_until(m, tb, NULL, N, FROM, eb, NEXP, sb, ub);
    check(rc == 0 && same_range(ub, fb, 0, NA), "alone, no difference: every argmax");

    check(pn_llama_kv_sets(m, 2) == 0, "a KV set a sequence");
    for (int i = 0; i < NA; i++)
        ua[i] = ub[i] = -7;
    pn_state_reset(sa);
    pn_state_reset(sb);
    pn_llama_seq q[2] = { { .state = sa, .tokens = ta, .n = N, .from = FROM, .argmax = ua, .expect = ea,
                            .n_expect = NEXP, .rc = -1 },
                          { .state = sb, .tokens = tb, .n = N, .from = FROM, .argmax = ub, .expect = eb,
                            .n_expect = NEXP, .rc = -1 } };
    rc = pn_llama_rows_multi(m, q, 2);
    printf("  stacked call %s\n", pn_llama_rows_multi_ready(m) ? "on the die" : "one at a time");
    check(rc == 0 && q[0].rc == 0 && q[1].rc == 0 && sa->pos == N && sb->pos == N, "stacked: the call runs");
    check(same_range(ua, fa, 0, MISS + 1) && same_range(ua, fa, NEXP, NA),
          "stacked: a's argmax up to its first difference and past n_expect");
    check(same_range(ub, fb, 0, NA), "stacked: b (no difference) every argmax");
    if (die && pn_llama_rows_multi_ready(m))
        check(count_unset(ua, BATCH_END, NEXP) > 0, "stacked, on the die: a's head stops after its difference");

    pn_state_free(sa);
    pn_state_free(sb);
    pn_model_free(m);
    printf("test_llama_argmax_until: %s\n", g_failed ? "FAILED" : "all passed");
    return g_failed ? 1 : 0;
}
