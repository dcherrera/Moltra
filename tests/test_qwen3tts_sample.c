/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_qwen3tts_sample.c
 * @brief  Qwen3-TTS sampling: greedy picks, the repetition penalty (divide positive, multiply negative, once per
 *         id), eos masked before min_new, the suppressed range, top-k and top-p support, draw frequencies, a seed
 *         repeats, all-masked returns -1.
 * @status None
 * @issues None
 * @todo   None
 */
#include "../src/models/qwen3tts_sample.h"

#include <math.h>
#include <string.h>

#include "audio_check.h"

static int pick(const float *v, int n, const pn_q3t_sampling *s, const int *hist, int nh, uint64_t *rng)
{
    float tmp[16];
    memcpy(tmp, v, sizeof(float) * (size_t)n);
    return pn_q3t_sample(tmp, n, s, hist, nh, rng);
}

int main(void)
{
    uint64_t rng = 12345;
    pn_q3t_sampling g = { .temperature = 0.0f, .top_p = 1.0f, .repetition_penalty = 1.0f, .eos = -1 };
    const float a[3] = { 1.0f, 5.0f, 2.0f };
    int h1[2] = { 1, 1 };

    CHECK(pick(a, 3, &g, NULL, 0, &rng) == 1, "greedy argmax");
    g.repetition_penalty = 2.0f;
    CHECK(pick(a, 3, &g, h1, 1, &rng) == 1, "positive logit divided once: 5 / 2 = 2.5 > 2");
    CHECK(pick(a, 3, &g, h1, 2, &rng) == 1, "a repeated id is penalised once, not twice (1.25 < 2)");
    const float b[2] = { -1.0f, -1.5f };
    int h0[1] = { 0 };
    CHECK(pick(b, 2, &g, h0, 1, &rng) == 1, "negative logit multiplied: -2 < -1.5");

    pn_q3t_sampling e = { .temperature = 0.0f, .top_p = 1.0f, .repetition_penalty = 1.0f, .eos = 3, .min_new = 2,
                          .suppress_lo = 2, .suppress_hi = 6 };
    const float c[6] = { 1.0f, 2.0f, 9.0f, 8.0f, 9.5f, 0.5f };
    int hh[2] = { 0, 1 };
    CHECK(pick(c, 6, &e, hh, 1, &rng) == 1, "eos masked before min_new; 2, 4, 5 suppressed");
    CHECK(pick(c, 6, &e, hh, 2, &rng) == 3, "eos allowed from min_new on, the rest of the range still suppressed");

    pn_q3t_sampling k = { .temperature = 1.0f, .top_p = 1.0f, .repetition_penalty = 1.0f, .top_k = 2, .eos = -1 };
    const float d[4] = { 0.0f, 1.0f, 0.5f, -1.0f };
    int count[4] = { 0 }, n = 4000;
    for (int i = 0; i < n; i++)
        count[pick(d, 4, &k, NULL, 0, &rng)]++;
    double p1 = exp(1.0) / (exp(1.0) + exp(0.5));
    CHECK(count[0] == 0 && count[3] == 0, "top-k 2 draws only ids 1 and 2 (%d %d)", count[0], count[3]);
    CHECK(fabs((double)count[1] / n - p1) < 0.03, "frequency of id 1 %.3f vs %.3f", (double)count[1] / n, p1);

    pn_q3t_sampling p = { .temperature = 1.0f, .top_p = 0.7f, .repetition_penalty = 1.0f, .eos = -1 };
    const float q[4] = { logf(0.5f), logf(0.3f), logf(0.15f), logf(0.05f) };
    int seen[4] = { 0 };
    for (int i = 0; i < 2000; i++)
        seen[pick(q, 4, &p, NULL, 0, &rng)]++;
    CHECK(seen[0] > 0 && seen[1] > 0 && seen[2] == 0 && seen[3] == 0, "top-p 0.7 keeps 0.5 + 0.3 only");

    uint64_t r1 = 99, r2 = 99;
    int same = 1;
    for (int i = 0; i < 50; i++)
        same &= pick(d, 4, &k, NULL, 0, &r1) == pick(d, 4, &k, NULL, 0, &r2);
    CHECK(same, "the same seed draws the same ids");

    pn_q3t_sampling all = { .temperature = 1.0f, .top_p = 1.0f, .repetition_penalty = 1.0f, .eos = -1,
                            .suppress_lo = 0, .suppress_hi = 3 };
    CHECK(pick(a, 3, &all, NULL, 0, &rng) == -1, "every id masked: -1");
    return check_report("test_qwen3tts_sample");
}
