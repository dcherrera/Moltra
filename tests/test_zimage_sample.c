/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_zimage_sample.c
 * @brief  Z-Image's single step on a tiny synthetic GGUF (G1a's per-step gate): zim_sample_step from a full
 *         run's own latent before step k gives that run's latent after it, byte for byte, at every step and
 *         with --compat sdcpp; bad requests are refused; `moltra image --step-from` writes the same steps.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "lib/test.h"

#include "../src/models/zimage.h"
#include "zimage_tiny.h"

#define DIR "build/test_zimage_sample"
#define ZPATH DIR "/tiny_zimage.gguf"

enum { W = 32, H = 32, N = TZ_IN * (H / 8) * (W / 8), NC = 5, STEPS = 8 };

static void fill(float *x, size_t n, unsigned s) {
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        x[i] = (float)(s >> 8) / 8388608.0f - 1.0f;
    }
}

/* A 1-D '<f4' .npy (version 1.0). */
static int put_npy(const char *path, const float *v, size_t n) {
    char dict[128];
    int k = snprintf(dict, sizeof(dict), "{'descr': '<f4', 'fortran_order': False, 'shape': (%zu,), }", n);
    const int hlen = (10 + k + 1 + 63) / 64 * 64 - 10;
    unsigned char pre[10] = { 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, (unsigned char)(hlen & 0xff), (unsigned char)(hlen >> 8) };
    FILE *f = fopen(path, "wb");
    int ok = f && fwrite(pre, 1, 10, f) == 10 && fwrite(dict, 1, (size_t)k, f) == (size_t)k;
    for (int i = k; ok && i < hlen - 1; i++)
        ok = fputc(' ', f) != EOF;
    ok = ok && fputc('\n', f) != EOF && fwrite(v, sizeof(float), n, f) == n;
    if (f)
        ok = fclose(f) == 0 && ok;
    return ok ? 0 : -1;
}

/* The values of a '<f4' .npy (malloc'd), *n of them. */
static float *get_npy(const char *path, size_t *n) {
    unsigned char pre[10];
    FILE *f = fopen(path, "rb");
    float *v = NULL;
    *n = 0;
    if (f && fread(pre, 1, 10, f) == 10 && fseek(f, 0, SEEK_END) == 0) {
        const long hlen = 10 + (long)(pre[8] | pre[9] << 8), end = ftell(f);
        *n = end > hlen ? (size_t)(end - hlen) / 4 : 0;
        v = *n && fseek(f, hlen, SEEK_SET) == 0 ? malloc(*n * 4) : NULL;
        if (v && fread(v, 4, *n, f) != *n)
            free(v), v = NULL, *n = 0;
    }
    if (f)
        fclose(f);
    return v;
}

static float LATS[STEPS + 1][N];   /* a full run: LATS[0] = the noise, LATS[k] = the latent after step k */

static int keep(int done, int total, const float *latent, size_t n, void *user) {
    (void)total, (void)user;
    memcpy(LATS[done], latent, n * sizeof(float));
    return 0;
}

/* Each step on its own from the full run's latent before it equals the full run's latent after it. */
static void steps_match(int sdcpp) {
    zim_model *m = zim_open(ZPATH, ZIM_TE_F32);
    ASSERT_NOT_NULL(m);
    zim_dit_set_sdcpp_compat(m, sdcpp);
    float cap[NC * TZ_CAP], out[N];
    fill(cap, sizeof(cap) / 4, 41), fill(LATS[0], N, 42);
    zim_sample_req req = { .cap = cap, .n_cap = NC, .width = W, .height = H, .noise = LATS[0], .on_step = keep };
    ASSERT_INT_EQ(0, zim_sample(m, &req, NULL, NULL));
    for (int k = 0; k < STEPS; k++) {
        ASSERT_INT_EQ(0, zim_sample_step(m, &req, k, LATS[k], out));
        ASSERT_TRUE(memcmp(out, LATS[k + 1], sizeof(out)) == 0);
    }
    ASSERT_TRUE(memcmp(LATS[STEPS], LATS[STEPS - 1], sizeof(out)) != 0);
    zim_close(m);
}

static void test_step_matches_full_run(void) { steps_match(0); }
static void test_step_matches_full_run_sdcpp(void) { steps_match(1); }

static void test_step_refusals(void) {
    zim_model *m = zim_open(ZPATH, ZIM_TE_F32);
    ASSERT_NOT_NULL(m);
    float cap[NC * TZ_CAP], x[N], out[N];
    fill(cap, sizeof(cap) / 4, 41), fill(x, N, 42);
    zim_sample_req req = { .cap = cap, .n_cap = NC, .width = W, .height = H };
    ASSERT_INT_EQ(-1, zim_sample_step(m, &req, -1, x, out));
    ASSERT_INT_EQ(-1, zim_sample_step(m, &req, STEPS, x, out));
    ASSERT_INT_EQ(-1, zim_sample_step(m, &req, 0, NULL, out));
    req.width = 40;   /* not a multiple of 16 */
    ASSERT_INT_EQ(-1, zim_sample_step(m, &req, 0, x, out));
    zim_close(m);
}

/* `--step-from REF`: REF/lat_0..lat_7 (a full CLI run's dump, lat_0 its noise) give OUT/step_1..step_8 equal to the
 * run's lat_1..lat_8; without --dump, or with --init, it is refused; a missing latent fails. */
static void test_cli_step_from(void) {
    float cap[NC * TZ_CAP], noise[N];
    fill(cap, sizeof(cap) / 4, 43), fill(noise, N, 44);
    mkdir(DIR "/ref", 0755);
    ASSERT_INT_EQ(0, put_npy(DIR "/cap.npy", cap, sizeof(cap) / 4));
    ASSERT_INT_EQ(0, put_npy(DIR "/ref/lat_0.npy", noise, N));
    char *full[] = { "image", "--model", ZPATH, "--cap", DIR "/cap.npy", "--noise", DIR "/ref/lat_0.npy", "--size", "32x32",
                     "--dump", DIR "/ref", "-o", DIR "/full.png" };
    ASSERT_INT_EQ(0, pn_zimage_cli_main(13, full));
    char *st[] = { "image", "--model", ZPATH, "--cap", DIR "/cap.npy", "--size", "32x32", "--step-from", DIR "/ref",
                   "--dump", DIR "/steps", "--init", DIR "/full.png" };
    ASSERT_INT_EQ(2, pn_zimage_cli_main(9, st));    /* no --dump */
    ASSERT_INT_EQ(2, pn_zimage_cli_main(13, st));   /* --init */
    ASSERT_INT_EQ(0, pn_zimage_cli_main(11, st));
    for (int k = 1; k <= STEPS; k++) {
        char a[128], b[128];
        size_t na = 0, nb = 0;
        snprintf(a, sizeof(a), DIR "/steps/step_%d.npy", k);
        snprintf(b, sizeof(b), DIR "/ref/lat_%d.npy", k);
        float *x = get_npy(a, &na), *y = get_npy(b, &nb);
        ASSERT_TRUE(x && y && na == (size_t)N && nb == na && memcmp(x, y, na * sizeof(float)) == 0);
        free(x), free(y);
    }
    remove(DIR "/ref/lat_3.npy");
    ASSERT_INT_EQ(1, pn_zimage_cli_main(11, st));
}

int main(void) {
    printf("Z-Image single-step tests (tiny synthetic GGUF)\n");
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    tz_model tz;
    tz_build(&tz);
    if (tz_write(&tz, ZPATH, NULL) != 0) {
        printf("cannot write the tiny model\n");
        return 1;
    }
    RUN_TEST(step_matches_full_run);
    RUN_TEST(step_matches_full_run_sdcpp);
    RUN_TEST(step_refusals);
    RUN_TEST(cli_step_from);
    tz_free(&tz);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
