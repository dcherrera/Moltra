/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_qwen3_asr_split.c
 * @brief  Long-audio split: short audio is one piece; a clip of loud noise with quiet gaps is cut inside the gap
 *         nearest each mark (within the search window); pieces tile the clip with no gaps; no gap -> the plain mark.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "../src/models/qwen3_asr.h"

static int failures;

#define CHECK(cond)                                                                                              \
    do {                                                                                                         \
        if (!(cond)) {                                                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                      \
            failures++;                                                                                          \
        }                                                                                                        \
    } while (0)

int main(void)
{
    int sr = 100;                       /* 100 samples/s keeps the clip small: 10 ms windows of 10 samples */
    size_t n = 35 * (size_t)sr, s[16];
    float *x = malloc(n * sizeof(float));
    unsigned seed = 1;
    for (size_t i = 0; i < n; i++) {
        seed = seed * 1103515245u + 12345u;
        x[i] = 0.5f + 0.5f * (float)((seed >> 16) & 0x7fff) / 32768.0f;   /* loud everywhere */
    }
    for (size_t i = 830; i < 860; i++)   /* a quiet gap at 8.3 - 8.6 s, inside [5, 15] around the 10 s mark */
        x[i] = 0.001f;
    x[845] = 0.0f;                       /* its quietest sample */
    CHECK(pn_asr_split_points(x, 9 * (size_t)sr, sr, 10.0, s, 16) == 1 && s[0] == 0);
    size_t k = pn_asr_split_points(x, n, sr, 10.0, s, 16);
    CHECK(k >= 4 && s[0] == 0 && s[1] == 845);   /* the quietest sample of the quietest window */
    for (size_t i = 1; i < k; i++)
        CHECK(s[i] > s[i - 1] && s[i] - s[i - 1] <= 10 * (size_t)sr + 5 * (size_t)sr && s[i] < n);
    CHECK(n - s[k - 1] <= 10 * (size_t)sr);   /* the tail fits one pass */
    for (size_t i = 0; i < n; i++)
        x[i] = 1.0f;                     /* flat: every window ties, the first one wins (np.argmin) */
    k = pn_asr_split_points(x, n, sr, 10.0, s, 16);
    CHECK(k >= 2 && s[1] == 10 * (size_t)sr - 5 * (size_t)sr);
    free(x);
    if (failures) {
        fprintf(stderr, "test_qwen3_asr_split: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_qwen3_asr_split: ok\n");
    return 0;
}
