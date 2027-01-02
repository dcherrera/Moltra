/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_acestep_vae.c
 * @brief  The ACE-Step Oobleck VAE decoder on a tiny synthetic `oobleck-vae` GGUF (3 blocks, strides 4 / 2 / 2,
 *         channels 8 -> 4 -> 2 -> 2) against a plain double-precision reference of the decoder math (Snake with
 *         log alpha / beta and the 1e-9 eps, ConvTranspose1d k = 2s pad s/2, dilated residual units, conv2 without
 *         bias); tiled decode bit-identical to one window when the overlap covers the receptive field, and different
 *         when it does not; the loader's refusals. The song side (acestep_audio.c): decode through the model, the
 *         vae_audio dump, the latent-width check, a backend error failing the decode, the -1 dBFS post-process.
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
#include "../src/models/acestep.h"
#include "../src/models/acestep_vae.h"

#define LAT 3
#define AUD 2
#define DC 2
#define NB 3
#define MAXT 256

static const int MULT[NB] = { 1, 2, 4 }, RATIO[NB] = { 2, 2, 4 };
static const int ECIN[NB] = { 2, 2, 4 }, ECOUT[NB] = { 2, 4, 8 };  /* encoder: DC x [1, m...], strides in order */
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
static int DEC_N;     /* tensors of the decoder alone */
static int WRITE_N;   /* tensors write_model writes (0: all) */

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
    if (snprintf(n, sizeof(n), "%s.alpha", prefix) >= (int)sizeof(n)) {   /* cut, it names another tensor */
        fprintf(stderr, "tensor name too long: %s.alpha\n", prefix);
        exit(1);
    }
    add(n, 1, c, 1, 1, 0, 0.5f);
    snprintf(n, sizeof(n), "%s.beta", prefix), add(n, 1, c, 1, 1, 0, 0.5f);   /* shorter: fits */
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
    DEC_N = M.n;  /* the encoder's tensors come after: the decoder's values do not move */
    add("encoder.conv1.weight", DC, AUD, 7, 0, 0, 0.3f);
    add("encoder.conv1.bias", DC, 0, 0, 1, 0, 0.1f);
    for (int b = 0; b < NB; b++) {
        for (int r = 1; r <= 3; r++) {
            snprintf(n, sizeof(n), "encoder.block.%d.res_unit%d.snake1", b, r), add_snake(n, ECIN[b]);
            snprintf(n, sizeof(n), "encoder.block.%d.res_unit%d.conv1.weight", b, r),
                add(n, ECIN[b], ECIN[b], 7, 0, 0, 0.3f);
            snprintf(n, sizeof(n), "encoder.block.%d.res_unit%d.conv1.bias", b, r), add(n, ECIN[b], 0, 0, 1, 0, 0.1f);
            snprintf(n, sizeof(n), "encoder.block.%d.res_unit%d.snake2", b, r), add_snake(n, ECIN[b]);
            snprintf(n, sizeof(n), "encoder.block.%d.res_unit%d.conv2.weight", b, r),
                add(n, ECIN[b], ECIN[b], 1, 0, 0, 0.3f);
            snprintf(n, sizeof(n), "encoder.block.%d.res_unit%d.conv2.bias", b, r), add(n, ECIN[b], 0, 0, 1, 0, 0.1f);
        }
        snprintf(n, sizeof(n), "encoder.block.%d.snake1", b), add_snake(n, ECIN[b]);
        snprintf(n, sizeof(n), "encoder.block.%d.conv1.weight", b), add(n, ECOUT[b], ECIN[b], 2 * RATIO[b], 0, 0, 0.3f);
        snprintf(n, sizeof(n), "encoder.block.%d.conv1.bias", b), add(n, ECOUT[b], 0, 0, 1, 0, 0.1f);
    }
    add_snake("encoder.snake1", ECOUT[NB - 1]);
    add("encoder.conv2.weight", 2 * LAT, ECOUT[NB - 1], 3, 0, 0, 0.3f);
    add("encoder.conv2.bias", 2 * LAT, 0, 0, 1, 0, 0.1f);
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
    int rc = kv.failed ? -1 : ft_gguf_write_file(path, kv.bytes, kv.used, kv.count, M.t, (uint32_t)(WRITE_N ? WRITE_N : M.n), 32);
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

/* Largest |a - b| over n, and the largest |a| in *mag. */
static double max_diff(const float *a, const float *b, int n, double *mag)
{
    double d = 0, m = 0;
    for (int i = 0; i < n; i++) {
        d = fmax(d, fabs((double)a[i] - b[i]));
        m = fmax(m, fabs(a[i]));
    }
    *mag = m;
    return d;
}

/* Without BLAS a tile is bit-exact; a BLAS sgemm may round a narrower window differently (5e-8 measured). */
#ifdef USE_BLAS
#define TILE_TOL 1e-6
#else
#define TILE_TOL 0.0
#endif

static void test_tiles(pn_ace_vae *v)
{
    const int T = 100, hop = 16, n = AUD * T * hop, reach = pn_ace_vae_reach(v);
    CHECK(reach == 22, "reach %d, want 22 (3 + 1 + 9.75 + 0.25 + 4.875 + 0.125 + 2.4375 + 0.1875, rounded up)", reach);
    float lat[100 * LAT], *full = malloc(sizeof(float) * n), *tiled = malloc(sizeof(float) * n);
    for (int i = 0; i < T * LAT; i++)
        lat[i] = rnd(1.0f);
    CHECK(pn_ace_vae_decode(v, lat, T, full) == 0, "full");
    CHECK(pn_ace_vae_decode_tiled(v, lat, T, 2 * reach + 6, reach, tiled, NULL, NULL) == 0, "tiled");
    double mag = 0, d = max_diff(full, tiled, n, &mag);
    CHECK(d <= TILE_TOL * fmax(1.0, mag), "tiled (overlap = reach) differs from one window by %.3g", d);
    CHECK(pn_ace_vae_decode_tiled(v, lat, T, 20, 1, tiled, NULL, NULL) == 0, "tiled small overlap");
    d = max_diff(full, tiled, n, &mag);
    CHECK(d > 1e3 * TILE_TOL * fmax(1.0, mag) && d > 0, "overlap 1 within %.3g of one window: the tiling check is blind", d);
    free(full);
    free(tiled);
}

static int saw_audio;
static void on_dump(const char *name, const float *d, int rows, int cols, void *user)
{
    (void)d, (void)user;
    saw_audio += strcmp(name, "vae_audio") == 0 && rows == AUD && cols == 50 * 16;
}

/* A backend whose op failed mid-decode (a scratch it could not allocate: that op's output is left unwritten). */
static int err_calls;
static int op_failed(char *err, size_t cap)
{
    err_calls++;
    snprintf(err, cap, "scratch of 4 floats: device out of memory");
    return 1;
}
static int no_error(char *err, size_t cap)
{
    (void)err, (void)cap;
    err_calls++;
    return 0;
}

/* The song side through the model: tiled decode as the VAE does it, the dump, the latent-width check; a backend's
 * error fails the decode though every tile returned 0. */
static void test_song(const char *path, pn_ace_vae *v)
{
    enum { T = 50, N = T * 16 };
    pn_acestep a;
    memset(&a, 0, sizeof(a));
    a.cond.latent_ch = LAT;
    CHECK(pn_acestep_open_vae(&a, path, 1) == 0, "open vae");
    CHECK(pn_acestep_samples(&a, T) == N, "samples %zu", pn_acestep_samples(&a, T));
    static float lat[T * LAT], got[AUD * N], want[AUD * N];
    for (int i = 0; i < T * LAT; i++)
        lat[i] = rnd(1.0f);
    CHECK(pn_acestep_decode(&a, lat, T, 20, 4, got, NULL, NULL, on_dump, NULL) == 0 && saw_audio == 1, "decode");
    CHECK(pn_ace_vae_decode_tiled(v, lat, T, 20, 4, want, NULL, NULL) == 0 && memcmp(got, want, sizeof(got)) == 0,
          "decode differs from the VAE's tiles");
    CHECK(pn_acestep_decode(&a, lat, T, 0, 0, got, NULL, NULL, NULL, NULL) == 0 &&
          pn_ace_vae_decode(v, lat, T, want) == 0 && memcmp(got, want, sizeof(got)) == 0,
          "default tiles: T within one chunk is not one window");
    a.be.take_error = op_failed;
    saw_audio = 0, err_calls = 0;
    CHECK(pn_acestep_decode(&a, lat, T, 20, 4, got, NULL, NULL, on_dump, NULL) == -1 && saw_audio == 0 &&
          err_calls == 1, "a decode the backend failed in returned its audio");
    CHECK(pn_acestep_be_check(&a, "condition", 0) == -1 && pn_acestep_be_check(&a, "condition", -2) == -2,
          "a stage the backend failed in passed");
    a.be.take_error = no_error;
    CHECK(pn_acestep_decode(&a, lat, T, 20, 4, got, NULL, NULL, on_dump, NULL) == 0 && saw_audio == 1 &&
          pn_acestep_be_check(&a, "condition", 0) == 0, "a clean backend failed");
    a.be.take_error = NULL;
    pn_acestep_close_vae(&a);
    CHECK(a.vae_f == NULL, "close");
    a.cond.latent_ch = LAT + 1;
    CHECK(pn_acestep_open_vae(&a, path, 1) == -1 && a.vae_f == NULL, "a VAE of another latent width accepted");
    CHECK(pn_acestep_decode(&a, lat, T, 0, 0, got, NULL, NULL, NULL, NULL) == -1, "decode without a VAE");
}

/* Planar -> interleaved, peak at -1 dBFS; silence left alone. */
static void test_post(void)
{
    const float planar[2 * 3] = { 0.5f, -0.25f, 0.1f, 0.2f, -2.0f, 0.0f };
    float pcm[6];
    const double g = pn_acestep_post(planar, 2, 3, pcm), peak = pow(10.0, -1.0 / 20.0);
    CHECK(fabs(g - peak / 2.0) < 1e-6, "gain %.6f", g);
    const float order[6] = { 0.5f, 0.2f, -0.25f, -2.0f, 0.1f, 0.0f };
    double e = 0;
    for (int i = 0; i < 6; i++)
        e = fmax(e, fabs(pcm[i] - order[i] * g));
    CHECK(e < 1e-6 && fabs(fabs(pcm[3]) - peak) < 1e-6, "interleave / peak (error %.3g)", e);
    const float zero[4] = { 0 };
    CHECK(pn_acestep_post(zero, 2, 2, pcm) == 1.0 && pcm[0] == 0.0f && pcm[3] == 0.0f, "silence changed");
}

static int stop_now(void *u)
{
    (void)u;
    return 1;
}

/* The encoder vs the reference (a length that is a multiple of the hop and one that is not), tiles vs one window,
 * and a decoder-only file refusing to encode. */
static void test_encode(pn_ace_vae *v, const char *dir)
{
    enum { N = 16 * 100 };
    static float a[AUD * N], got[(N / 16 + 1) * LAT], tiled[(N / 16 + 1) * LAT];
    static double want[(N / 16 + 1) * LAT];
    for (int i = 0; i < AUD * N; i++)
        a[i] = rnd(0.8f);
    CHECK(v->enc.loaded, "encoder not loaded");
    const int lens[2] = { 16 * 20, 16 * 20 + 10 };
    for (int k = 0; k < 2; k++) {
        static float pl[AUD * (16 * 20 + 10)];
        for (int c = 0; c < AUD; c++)
            memcpy(pl + c * lens[k], a + c * N, sizeof(float) * lens[k]);
        const int T = pn_ace_vae_encode(v, pl, lens[k], got), Tw = ref_encode(pl, lens[k], want);
        double e = 0, mag = 0;
        for (int i = 0; T == Tw && i < T * LAT; i++)
            e = fmax(e, fabs(got[i] - want[i])), mag = fmax(mag, fabs(want[i]));
        CHECK(T == 20 && T == Tw && e <= 2e-5 * fmax(1.0, mag), "encode n %d: T %d (want %d), error %.3g (mag %.3g)",
              lens[k], T, Tw, e, mag);
    }
    /* tiles: 60-frame windows, 20 frames of context (> the receptive field) give the one-window result */
    const int T = pn_ace_vae_encode(v, a, N, got);
    const int Tt = pn_ace_vae_encode_tiled(v, a, N, 60, 20, tiled, NULL, NULL);
    double mag = 0, off = Tt == T ? max_diff(got, tiled, T * LAT, &mag) : INFINITY;
    CHECK(T == 100 && Tt == T && off <= TILE_TOL * fmax(1.0, mag), "tiled encode: %d frames (one window %d), off by %.3g",
          Tt, T, off);
    const int Ts = pn_ace_vae_encode_tiled(v, a, N, 60, 1, tiled, NULL, NULL);
    off = Ts == T ? max_diff(got, tiled, T * LAT, &mag) : 0;
    CHECK(Ts == T && off > 1e3 * TILE_TOL * fmax(1.0, mag) && off > 0, "1 frame of context changes nothing (%.3g)", off);
    CHECK(pn_ace_vae_encode_tiled(v, a, N, 60, 20, tiled, stop_now, NULL) == -2, "cancel");
    /* a file without the encoder */
    char path[256];
    snprintf(path, sizeof(path), "%s/decoder_only.gguf", dir);
    WRITE_N = DEC_N;
    CHECK(write_model(path, "oobleck-vae", 16) == 0, "write");
    WRITE_N = 0;
    pn_gguf_file *f = pn_gguf_open(path);
    pn_ace_vae d;
    CHECK(f && pn_ace_vae_load(&d, f, pn_voc_ops_cpu()) == 0 && !d.enc.loaded && pn_ace_vae_encode(&d, a, N, got) == -1,
          "decoder-only file");
    if (f)
        pn_gguf_close(f);
    pn_ace_vae_free(&d);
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
    test_encode(&v, dir);
    float lat[200 * LAT] = { 0 }, *a = malloc(sizeof(float) * AUD * 200 * 16);
    CHECK(pn_ace_vae_decode_tiled(&v, lat, 200, 20, 4, a, stop_now, NULL) == -2, "cancel");
    free(a);
    test_song(path, &v);
    test_post();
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
