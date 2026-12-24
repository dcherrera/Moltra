/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_pn_diff_rng.c
 * @brief  The diffusion noise generator against a reference CUDA-style randn: torch's published
 *         seed-42 values, and stable-diffusion.cpp's `--rng cuda` output (seeds 42 and 1234, offset 0
 *         and 1; fixtures in tests/fixtures/diff_rng, first 1024 values of each call). On arm64 Apple,
 *         where the fixtures were made, every value and the sha256 of the 256x256 / 512x512 /
 *         1024x1024 latents must be byte-equal. Elsewhere libm's logf/sinf may round differently (each
 *         faithful to 1 ulp, so two libms can differ by 2 in each and the product s * sin v by a few): values
 *         must be within 4 ulp and at most 1% may differ at all (glibc 2.43 x86-64: 10 of 4096, worst 2 ulp).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lib/test.h"
#include "tt/convert/ft_sha256.h"

#include "../src/diffusion/pn_diff_rng.h"

#if defined(__APPLE__) && defined(__aarch64__)
#define EXACT_PLATFORM 1
#else
#define EXACT_PLATFORM 0
#endif

static int ulp_apart(float a, float b) {
    int32_t x, y;
    memcpy(&x, &a, 4);
    memcpy(&y, &b, 4);
    if ((x < 0) != (y < 0))
        return a == b ? 0 : 1 << 30;
    return abs(x - y);
}

/* Compare one fixture call: `calls_before` calls of 1024 come first (the offset). 0 = within the bar. */
static int fixture_matches(const char *name, uint64_t seed, int calls_before) {
    char path[256];
    float ref[1024], ours[1024];
    snprintf(path, sizeof(path), "tests/fixtures/diff_rng/%s", name);
    FILE *f = fopen(path, "rb");
    size_t n = f ? fread(ref, sizeof(float), 1024, f) : 0;
    if (f)
        fclose(f);
    if (n != 1024)
        return -1;
    pn_diff_rng r;
    pn_diff_rng_seed(&r, seed);
    for (int i = 0; i <= calls_before; i++)
        pn_diff_rng_randn(&r, ours, 1024, 0);
    int differ = 0, far = 0, worst = 0, wi = 0;   /* far: more than the 4-ulp libm budget */
    for (int i = 0; i < 1024; i++) {
        int u = ulp_apart(ours[i], ref[i]);
        differ += u != 0;
        far += u > 4;
        if (u > worst)
            worst = u, wi = i;
    }
    if (differ)
        printf("    %s: %d of 1024 differ (%d by more than 4 ulp; worst %d ulp at [%d]: %.9g vs %.9g)\n", name,
               differ, far, worst, wi, (double)ours[wi], (double)ref[wi]);
    return EXACT_PLATFORM ? differ : (far || differ > 10);
}

static void test_torch_seed42(void) {
    /* torch.manual_seed(42); torch.randn(4, device="cuda") */
    const float want[4] = { 0.1940f, 2.1614f, -0.1721f, 0.8491f };
    float got[4];
    pn_diff_rng r;
    pn_diff_rng_seed(&r, 42);
    pn_diff_rng_randn(&r, got, 4, 0);
    for (int i = 0; i < 4; i++)
        ASSERT_FLT_NEAR(want[i], got[i], 1e-4f);
}

static void test_fixtures(void) {
    ASSERT_INT_EQ(0, fixture_matches("seed42_off0_n1024.f32", 42, 0));
    ASSERT_INT_EQ(0, fixture_matches("seed42_off1_n1024.f32", 42, 1));
    ASSERT_INT_EQ(0, fixture_matches("seed1234_off0_n1024.f32", 1234, 0));
    ASSERT_INT_EQ(0, fixture_matches("seed1234_off1_n1024.f32", 1234, 1));
}

/* Whole latents of 16 x 32x32 / 64x64 / 128x128 (256 / 512 / 1024 pixels square). */
static void test_latent_hashes(void) {
    static const struct { uint64_t seed; size_t n; const char *sha; } want[] = {
        { 42, 16384, "dbe1472062dc591fa5f212da5f3c79e1878d733cc535ec2becd26e841659c933" },
        { 42, 65536, "7dc632dc79411eb78e07841e9958d303b55c58bef0b5c89faa347a096990fd66" },
        { 42, 262144, "cdebfc4d9b290a45f3b3b81b89b6db88a0db081b3fb4a1260818c0c0658df987" },
        { 1234, 16384, "a27a2bdc63ed34cdbac4fda7d10bab91124dfc980daa60e3089faa3bf9efed7e" },
        { 1234, 65536, "12164e2b90b52f0ba61bec791ea95c657c371f855d1c771b7a3987af43677aea" },
        { 1234, 262144, "09dabb30465446be7cadba27d3ef91928611cd99ecbe4e1d45bb5a8a9a162591" },
    };
    if (!EXACT_PLATFORM) {
        printf("    (latent hashes are arm64-Apple fixtures; skipped here)\n");
        return;
    }
    float *buf = malloc(262144 * sizeof(float));
    ASSERT_NOT_NULL(buf);
    for (size_t i = 0; i < sizeof(want) / sizeof(want[0]); i++) {
        pn_diff_rng r;
        unsigned char dig[FT_SHA256_BYTES];
        char hex[2 * FT_SHA256_BYTES + 1];
        pn_diff_rng_seed(&r, want[i].seed);
        pn_diff_rng_randn(&r, buf, want[i].n, 0);
        ft_sha256(buf, want[i].n * sizeof(float), dig);
        ft_sha256_hex(dig, hex);
        ASSERT_STR_EQ(want[i].sha, hex);
    }
    free(buf);
}

static void test_bf16_round(void) {
    float a[64], b[64];
    pn_diff_rng r1, r2;
    pn_diff_rng_seed(&r1, 7);
    pn_diff_rng_seed(&r2, 7);
    pn_diff_rng_randn(&r1, a, 64, 0);
    pn_diff_rng_randn(&r2, b, 64, 1);
    for (int i = 0; i < 64; i++) {
        uint32_t x;
        memcpy(&x, &b[i], 4);
        ASSERT_INT_EQ(0, (int)(x & 0xffffu));
        ASSERT_TRUE(fabsf(a[i] - b[i]) <= fabsf(a[i]) * (1.0f / 256.0f));
    }
}

int main(void) {
    printf("Diffusion RNG tests\n");
    RUN_TEST(torch_seed42);
    RUN_TEST(fixtures);
    RUN_TEST(latent_hashes);
    RUN_TEST(bf16_round);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
