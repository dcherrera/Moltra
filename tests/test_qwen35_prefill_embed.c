/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_qwen35_prefill_embed.c
 * @brief U.3 levers 2 and 3: the prefill's embedding gathers, against the serial gather.
 *
 *   ahead   a prefill of passes (rows 1-97, prompts up to 2,000): each pass takes the worker's
 *           buffer or gathers inline, must equal the serial gather of its rows, and its live
 *           buffer must not change while the next pass's gather runs. A take for other rows
 *           misses and leaves the live buffer alone.
 *   shift   rows 1-70: the trunk's gather plus one row, read one row in, equals the gather of
 *           `tokens[1..rows]` byte for byte.
 *
 * Reds: `-DPN_PREFILL_EMBED_RED_NO_JOIN` (take does not wait for the worker) and
 * `-DPN_PREFILL_EMBED_RED_SHIFT` (the trunk rows unshifted) must FAIL.
 */
#include "../src/models/qwen35moe_prefill_embed.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define WIDTH 48u

static long g_checks, g_fails;

#define CHECK(cond, ...)                                                                   \
    do {                                                                                   \
        g_checks++;                                                                        \
        if (!(cond)) {                                                                     \
            if (g_fails++ < 10) {                                                          \
                printf("FAIL %s:%d: ", __FILE__, __LINE__);                                \
                printf(__VA_ARGS__);                                                       \
                printf("\n");                                                              \
            }                                                                              \
        }                                                                                  \
    } while (0)

static uint32_t rng_state = 777u;
static uint32_t rng(void)
{
    rng_state = rng_state * 1103515245u + 12345u;
    return rng_state >> 8;
}

/* A slow, deterministic embedding: the worker is still running when the main thread checks. */
static void fake_embed(void *ctx, uint32_t token, float *dst)
{
    const useconds_t sleep_us = ctx ? *(const useconds_t *)ctx : 0u;

    for (uint32_t i = 0; i < WIDTH; i++)
        dst[i] = (float)token * 0.5f + (float)i * 0.001f;
    if (sleep_us)
        usleep(sleep_us);
}

static unsigned long sum_bytes(const float *p, size_t n)
{
    const unsigned char *b = (const unsigned char *)p;
    unsigned long s = 0;

    for (size_t i = 0; i < n * sizeof(float); i++)
        s = s * 131u + b[i];
    return s;
}

static void test_ahead(int prompt, int rows, useconds_t sleep_us)
{
    uint32_t *tokens = malloc((size_t)prompt * sizeof(uint32_t));
    float *live = calloc((size_t)(rows + 1) * WIDTH, sizeof(float));
    float *spare = calloc((size_t)(rows + 1) * WIDTH, sizeof(float));
    float *want = calloc((size_t)(rows + 1) * WIDTH, sizeof(float));
    pn_prefill_embed_ahead a;
    int done = 0, passes = 0, hits = 0;

    memset(&a, 0, sizeof(a));
    a.fn = fake_embed;
    a.ctx = &sleep_us;
    a.width = WIDTH;
    a.spare = spare;
    for (int i = 0; i < prompt; i++)
        tokens[i] = rng() % 150000u;
    while (done < prompt) {
        const int take = prompt - done < rows ? prompt - done : rows;
        const int next = prompt - done - take < rows ? prompt - done - take : rows;
        unsigned long before;

        if (pn_prefill_embed_ahead_take(&a, tokens + done, take, &live))
            hits++;
        else
            pn_prefill_embed_gather(fake_embed, NULL, WIDTH, tokens + done, take, live);
        pn_prefill_embed_gather(fake_embed, NULL, WIDTH, tokens + done, take, want);
        CHECK(memcmp(live, want, (size_t)take * WIDTH * sizeof(float)) == 0,
              "pass %d (rows %d at %d): live differs from the serial gather", passes, take, done);
        /* the pass runs on `live` while the worker gathers the next one */
        before = sum_bytes(live, (size_t)take * WIDTH);
        if (next > 0)
            CHECK(pn_prefill_embed_ahead_start(&a, tokens + done + take, next) == 0, "start");
        CHECK(sum_bytes(live, (size_t)take * WIDTH) == before, "live changed under the worker");
        done += take;
        passes++;
    }
    CHECK(hits == passes - 1, "%d hits in %d passes", hits, passes);
    /* A take for other rows misses and leaves `live` alone. */
    if (prompt >= 2 * rows) {
        float *held = live;

        CHECK(pn_prefill_embed_ahead_start(&a, tokens, rows) == 0, "start");
        CHECK(!pn_prefill_embed_ahead_take(&a, tokens + rows, rows, &live) && live == held,
              "a mismatched take traded buffers");
        CHECK(pn_prefill_embed_ahead_start(&a, tokens, rows) == 0, "start");
        CHECK(!pn_prefill_embed_ahead_take(&a, tokens, rows - 1, &live) && live == held,
              "a short take traded buffers");
    }
    pn_prefill_embed_ahead_cancel(&a);
    free(tokens);
    free(want);
    free(a.spare);
    free(live);
}

static void test_shift(int rows)
{
    uint32_t tokens[128];
    float *trunk = calloc((size_t)(rows + 1) * WIDTH, sizeof(float));
    float *want = calloc((size_t)rows * WIDTH, sizeof(float));
    const float *got;

    for (int i = 0; i <= rows; i++)
        tokens[i] = rng() % 150000u;
    pn_prefill_embed_gather(fake_embed, NULL, WIDTH, tokens, rows, trunk);
    got = pn_prefill_embed_next_rows(fake_embed, NULL, WIDTH, trunk, rows, tokens[rows]);
    pn_prefill_embed_gather(fake_embed, NULL, WIDTH, tokens + 1, rows, want);
    CHECK(memcmp(got, want, (size_t)rows * WIDTH * sizeof(float)) == 0,
          "rows %d: the shifted trunk differs from the gather of tokens[1..rows]", rows);
    free(trunk);
    free(want);
}

int main(void)
{
    for (int rows = 1; rows <= 70; rows++)
        test_shift(rows);
    test_ahead(2000, 97, 20u);
    test_ahead(1000, 64, 20u);
    test_ahead(65, 64, 50u);
    for (int i = 0; i < 40; i++)
        test_ahead(1 + (int)(rng() % 600u), 1 + (int)(rng() % 97u), 0u);
    printf("prefill embed: %ld checks, %ld failed\n", g_checks, g_fails);
    if (g_fails) {
        printf("test_qwen35_prefill_embed: FAIL\n");
        return 1;
    }
    printf("test_qwen35_prefill_embed: PASS\n");
    return 0;
}
