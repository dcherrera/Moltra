/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_acestep_vae.c
 * @brief  The ACE-Step Oobleck VAE decoder on a tiny synthetic `oobleck-vae` GGUF (3 blocks, strides 4 / 2 / 2,
 *         channels 8 -> 4 -> 2 -> 2) against a plain double-precision reference of the decoder math (Snake with
 *         log alpha / beta and the 1e-9 eps, ConvTranspose1d k = 2s pad s/2, dilated residual units, conv2 without
 *         bias); tiled decode bit-identical to one window when the overlap covers the receptive field, and different
 *         when it does not; the loader's refusals.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "tt/convert/ft_gguf_write.h"

#include "../src/formats/gguf_kv_write.h"
#include "../src/models/acestep_vae.h"

#define LAT 3
#define AUD 2
#define DC 2
#define NB 3
#define MAXT 128

static const int MULT[NB] = { 1, 2, 4 }, RATIO[NB] = { 2, 2, 4 };
static const int CIN[NB] = { 8, 4, 2 }, COUT[NB] = { 4, 2, 2 }, STR[NB] = { 4, 2, 2 };

static int failures;
#define CHECK(cond, ...)                                                                                     \
    do {                                                                                                     \
        if (!(cond)) {                                                                                       \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                      \
            printf(__VA_ARGS__);                                                                             \
            printf("\n");                                                                                    \
            failures++;                                                                                      \
        }                                                                                                    \
    } while (0)

static unsigned seed = 11u;
static float rnd(float scale)
{
    seed = seed * 1664525u + 1013904223u;
    return ((float)((seed >> 8) & 0xffff) / 32768.0f - 1.0f) * scale;
}

typedef struct {
    char name[MAXT][80];
    void *raw[MAXT];
    double *val[MAXT];
    ft_gguf_write_tensor t[MAXT];
    int n;
} model_t;
static model_t M;

/* A tensor of HF shape d0 x d1 x d2 (outermost first), F32 (bf16 = 0) or BF16. */
static void add(const char *name, int d0, int d1, int d2, int bf16, float offset, float scale)
{
    const int nd = d2 ? 3 : d1 ? 2 : 1, n = d0 * (d1 ? d1 : 1) * (d2 ? d2 : 1);
    int i = M.n++;
    snprintf(M.name[i], sizeof(M.name[i]), "%s", name);
    M.raw[i] = malloc((size_t)n * 4);
    M.val[i] = malloc(sizeof(double) * n);
    for (int k = 0; k < n; k++) {
        float f = offset + rnd(scale);
        if (bf16) {
            uint32_t u;
            memcpy(&u, &f, 4);
            u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
            memcpy(&f, &u, 4);
            ((uint16_t *)M.raw[i])[k] = (uint16_t)(u >> 16);
        } else {
            ((float *)M.raw[i])[k] = f;
        }
        M.val[i][k] = f;
    }
    const int hf[3] = { d0, d1, d2 };
    uint64_t dims[4] = { 0 };
    for (int k = 0; k < nd; k++)
        dims[k] = (uint64_t)hf[nd - 1 - k];
    M.t[i] = (ft_gguf_write_tensor){ M.name[i], (uint32_t)nd, { dims[0], dims[1], dims[2], 0 }, bf16 ? 30u : 0u,
                                     M.raw[i], (uint64_t)n * (bf16 ? 2 : 4), NULL, NULL };
}

static const double *V(const char *fmt, int a, int b)
{
    char name[80];
    snprintf(name, sizeof(name), fmt, a, b);
    for (int i = 0; i < M.n; i++)
        if (strcmp(M.name[i], name) == 0)
            return M.val[i];
    printf("no tensor %s\n", name);
    exit(2);
}

static void add_snake(const char *prefix, int c)
{
    char n[96];
    snprintf(n, sizeof(n), "%s.alpha", prefix), add(n, 1, c, 1, 1, 0, 0.5f);
    snprintf(n, sizeof(n), "%s.beta", prefix), add(n, 1, c, 1, 1, 0, 0.5f);
}

static void build_model(void)
{
    char n[96];
    add("decoder.conv1.weight", CIN[0], LAT, 7, 0, 0, 0.3f);
    add("decoder.conv1.bias", CIN[0], 0, 0, 1, 0, 0.1f);
    for (int b = 0; b < NB; b++) {
        snprintf(n, sizeof(n), "decoder.block.%d.snake1", b), add_snake(n, CIN[b]);
        snprintf(n, sizeof(n), "decoder.block.%d.conv_t1.weight", b), add(n, CIN[b], COUT[b], 2 * STR[b], 0, 0, 0.3f);
        snprintf(n, sizeof(n), "decoder.block.%d.conv_t1.bias", b), add(n, COUT[b], 0, 0, 1, 0, 0.1f);
        for (int r = 1; r <= 3; r++) {
            snprintf(n, sizeof(n), "decoder.block.%d.res_unit%d.snake1", b, r), add_snake(n, COUT[b]);
            snprintf(n, sizeof(n), "decoder.block.%d.res_unit%d.conv1.weight", b, r),
                add(n, COUT[b], COUT[b], 7, 0, 0, 0.3f);
            snprintf(n, sizeof(n), "decoder.block.%d.res_unit%d.conv1.bias", b, r), add(n, COUT[b], 0, 0, 1, 0, 0.1f);
            snprintf(n, sizeof(n), "decoder.block.%d.res_unit%d.snake2", b, r), add_snake(n, COUT[b]);
            snprintf(n, sizeof(n), "decoder.block.%d.res_unit%d.conv2.weight", b, r),
                add(n, COUT[b], COUT[b], 1, 0, 0, 0.3f);
            snprintf(n, sizeof(n), "decoder.block.%d.res_unit%d.conv2.bias", b, r), add(n, COUT[b], 0, 0, 1, 0, 0.1f);
        }
    }
    add_snake("decoder.snake1", DC);
    add("decoder.conv2.weight", AUD, DC, 7, 0, 0, 0.3f);
}

static int write_model(const char *path, const char *arch, uint32_t hop)
{
    ft_gguf_kv_buffer kv = { 0 };
    ft_gguf_kv_add_string(&kv, "general.architecture", arch);
    ft_gguf_kv_add_u32(&kv, "oobleck.decoder_channels", DC);
    ft_gguf_kv_add_u32(&kv, "oobleck.decoder_input_channels", LAT);
    ft_gguf_kv_add_u32(&kv, "oobleck.audio_channels", AUD);
    pn_gguf_kv_add_arr(&kv, "oobleck.channel_multiples", GGUF_TYPE_INT32, MULT, NB);
    pn_gguf_kv_add_arr(&kv, "oobleck.downsampling_ratios", GGUF_TYPE_INT32, RATIO, NB);
    ft_gguf_kv_add_u32(&kv, "oobleck.hop_length", hop);
    int rc = kv.failed ? -1 : ft_gguf_write_file(path, kv.bytes, kv.used, kv.count, M.t, (uint32_t)M.n, 32);
    ft_gguf_kv_free(&kv);
    return rc;
}

#include "acestep_vae_ref.inc"

static void test_decode(pn_ace_vae *v)
{
    const int T = 13, hop = 16, n = AUD * T * hop;
    float lat[13 * LAT], *audio = malloc(sizeof(float) * n);
    double *want = malloc(sizeof(double) * n);
    for (int i = 0; i < T * LAT; i++)
        lat[i] = rnd(1.0f);
    CHECK(v->hop == hop && v->n_blocks == NB, "hop %d blocks %d", v->hop, v->n_blocks);
    CHECK(pn_ace_vae_decode(v, lat, T, audio) == 0, "decode");
    ref_decode(lat, T, want);
    double err = 0, mag = 0;
    for (int i = 0; i < n; i++) {
        err = fmax(err, fabs(audio[i] - want[i]));
        mag = fmax(mag, fabs(want[i]));
    }
    CHECK(err <= 1e-5 * fmax(1.0, mag), "decode max error %.3g (magnitude %.3g)", err, mag);
    free(audio);
    free(want);
}

static void test_tiles(pn_ace_vae *v)
{
    const int T = 100, hop = 16, n = AUD * T * hop, reach = pn_ace_vae_reach(v);
    CHECK(reach == 22, "reach %d, want 22 (3 + 1 + 9.75 + 0.25 + 4.875 + 0.125 + 2.4375 + 0.1875, rounded up)", reach);
    float lat[100 * LAT], *full = malloc(sizeof(float) * n), *tiled = malloc(sizeof(float) * n);
    for (int i = 0; i < T * LAT; i++)
        lat[i] = rnd(1.0f);
    CHECK(pn_ace_vae_decode(v, lat, T, full) == 0, "full");
    CHECK(pn_ace_vae_decode_tiled(v, lat, T, 2 * reach + 6, reach, tiled, NULL, NULL) == 0, "tiled");
    CHECK(memcmp(full, tiled, sizeof(float) * n) == 0, "tiled (overlap = reach) differs from one window");
    CHECK(pn_ace_vae_decode_tiled(v, lat, T, 20, 1, tiled, NULL, NULL) == 0, "tiled small overlap");
    CHECK(memcmp(full, tiled, sizeof(float) * n) != 0, "overlap 1 matched one window: the tiling check is blind");
    free(full);
    free(tiled);
}

static int stop_now(void *u)
{
    (void)u;
    return 1;
}

int main(void)
{
    const char *dir = "build/test_acestep_vae";
    mkdir("build", 0755);
    mkdir(dir, 0755);
    build_model();
    char path[256];
    snprintf(path, sizeof(path), "%s/tiny.gguf", dir);
    CHECK(write_model(path, "oobleck-vae", 16) == 0, "write");
    pn_gguf_file *f = pn_gguf_open(path);
    pn_ace_vae v;
    CHECK(f && pn_ace_vae_load(&v, f, pn_voc_ops_cpu()) == 0, "load");
    if (f)
        pn_gguf_close(f);  /* the decoder holds its own copies */
    if (failures) {
        printf("test_acestep_vae: the tiny model does not load\n");
        return 1;
    }
    test_decode(&v);
    test_tiles(&v);
    float lat[200 * LAT] = { 0 }, *a = malloc(sizeof(float) * AUD * 200 * 16);
    CHECK(pn_ace_vae_decode_tiled(&v, lat, 200, 20, 4, a, stop_now, NULL) == -2, "cancel");
    free(a);
    pn_ace_vae_free(&v);

    snprintf(path, sizeof(path), "%s/bad_hop.gguf", dir);
    CHECK(write_model(path, "oobleck-vae", 1920) == 0, "write");
    f = pn_gguf_open(path);
    CHECK(f && pn_ace_vae_load(&v, f, pn_voc_ops_cpu()) == -1, "a hop_length that disagrees was accepted");
    if (f)
        pn_gguf_close(f);
    snprintf(path, sizeof(path), "%s/wrong_arch.gguf", dir);
    CHECK(write_model(path, "acestep-dit", 16) == 0, "write");
    f = pn_gguf_open(path);
    CHECK(f && pn_ace_vae_load(&v, f, pn_voc_ops_cpu()) == -1, "wrong architecture accepted");
    if (f)
        pn_gguf_close(f);
    if (failures) {
        printf("test_acestep_vae: %d FAILED\n", failures);
        return 1;
    }
    printf("test_acestep_vae: all passed\n");
    return 0;
}
