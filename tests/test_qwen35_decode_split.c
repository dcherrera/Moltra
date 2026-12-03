/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_qwen35_decode_split.c — the decode flash split defaults and how the env overrides resolve.
 *
 * Default is the soaked pair (64 splits, 128 keys). SPLIT_MAX=32 must restore the old pair
 * (32, 256) exactly; an explicit KPS always wins; bad values clamp.
 */

#include "../src/models/pn_qwen35_decode_split.h"

#include <stdio.h>

static int g_failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_failed++; \
    } \
} while (0)

static void resolve(const char *max_env, const char *kps_env, int *max, int *kps)
{
    *max = pn_qwen35_decode_split_max(max_env);
    *kps = pn_qwen35_decode_keys_per_split(kps_env, *max);
}

int main(void)
{
    int max, kps;
    printf("test_qwen35_decode_split\n");

    resolve(NULL, NULL, &max, &kps);
    CHECK(max == 64 && kps == 128, "default is 64 splits of 128 keys");

    resolve("32", NULL, &max, &kps);
    CHECK(max == 32 && kps == 256, "SPLIT_MAX=32 restores the old pair (32, 256)");
    resolve("16", NULL, &max, &kps);
    CHECK(max == 16 && kps == 256, "any cap <= 32 keeps the old keys-per-split");
    resolve("33", NULL, &max, &kps);
    CHECK(max == 33 && kps == 128, "a cap above 32 takes the new keys-per-split");

    resolve("32", "128", &max, &kps);
    CHECK(max == 32 && kps == 128, "explicit KPS wins over the pair default");
    resolve(NULL, "512", &max, &kps);
    CHECK(max == 64 && kps == 512, "explicit KPS with the default cap");

    resolve("0", NULL, &max, &kps);
    CHECK(max == 1, "cap below 1 clamps to 1");
    resolve("-5", NULL, &max, &kps);
    CHECK(max == 1, "negative cap clamps to 1");
    resolve("9999", NULL, &max, &kps);
    CHECK(max == 256, "cap above the limit clamps to 256");
    resolve("junk", NULL, &max, &kps);
    CHECK(max == 1, "unparsable cap reads as 0 and clamps to 1");

    resolve(NULL, "4", &max, &kps);
    CHECK(kps == 16, "keys-per-split floors at the tile width");

    if (g_failed) {
        printf("FAILED (%d)\n", g_failed);
        return 1;
    }
    printf("PASS\n");
    return 0;
}
