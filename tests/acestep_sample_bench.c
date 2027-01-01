/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_sample_bench.c
 * @brief  The ACE-Step LM's codes-phase draw on the host: pn_ace_lm_sample over the 64,001 rows (the end and the
 *         codes) at the defaults (temperature 0.85, top-p 0.9, no top-k), ms per draw for logits drawn peaked to
 *         flat (a normal of the given spread), and how many tokens sit within 16 of the max (the sorted candidates).
 *
 * Usage: acestep_sample_bench [draws]   (default 200 per spread)
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/models/acestep_lm.h"

#define V 64001

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static uint64_t g_s = 0x9e3779b97f4a7c15ull;
static double unif(void)
{
    g_s ^= g_s << 13, g_s ^= g_s >> 7, g_s ^= g_s << 17;
    return ((double)(g_s >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static float normal(void) { return (float)(sqrt(-2.0 * log(unif())) * cos(6.283185307179586 * unif())); }

int main(int argc, char **argv)
{
    const int draws = argc > 1 ? atoi(argv[1]) : 200;
    const float spreads[] = { 8.0f, 4.0f, 2.0f, 1.0f };
    float *base = malloc(sizeof(float) * V), *lg = malloc(sizeof(float) * V);
    if (!base || !lg || draws <= 0)
        return 1;
    pn_ace_rng rng;
    pn_ace_rng_seed(&rng, 42);
    for (size_t k = 0; k < sizeof(spreads) / sizeof(spreads[0]); k++) {
        double t = 0, cand = 0;
        long sum = 0;
        for (int d = 0; d < draws; d++) {
            float mx = -1e30f;
            for (int i = 0; i < V; i++) {
                base[i] = spreads[k] * normal();
                mx = base[i] > mx ? base[i] : mx;
            }
            int n = 0;
            for (int i = 0; i < V; i++)
                n += base[i] / 0.85f >= mx / 0.85f - 16.0f;
            cand += n;
            memcpy(lg, base, sizeof(float) * V);
            const double t0 = now_s();
            sum += pn_ace_lm_sample(lg, V, 0.85f, 0.9f, 0, &rng);
            t += now_s() - t0;
        }
        printf("acestep_sample_bench: spread %.0f: %.3f ms per draw, %.0f candidates (checksum %ld)\n",
               (double)spreads[k], 1e3 * t / draws, cand / draws, sum);
    }
    free(base);
    free(lg);
    return 0;
}
