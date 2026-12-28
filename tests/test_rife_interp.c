/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * pn_interp_frames and `moltra interpolate` through libmoltra on a synthetic RIFE GGUF (random weights,
 * rife.* metadata as moltra-convert writes it): pn_open gives an interpolation model (caps, status); the
 * frames equal the network run directly (pn_rife_net on the C reference) at every time, rounded to RGB8;
 * a keyframe's Head is computed once while it stays in a slot (by content, wherever it lives); a cancel
 * stops at the frame that asked; every bad argument is refused before any frame; a kept .ingot of the
 * GGUF gives the same frames; the CLI writes the same frames as PNGs; in a CUDA build the default placement
 * runs on one die within 50 dB PSNR of the host. The reference runs on the op table
 * the model chose (the host backend with USE_BLAS), so it checks the API, not the numerics (test_rife_ops*).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "include/moltra.h"
#include "ingot/container/ingot_writer.h"
#include "src/formats/gguf.h"
#include "src/formats/gguf_kv_write.h"
#include "src/image/png.h"
#include "src/models/rife.h"
#include "src/models/rife_arch.h"
#include "src/models/rife_cli.h"
#include "src/models/rife_load.h"
#include "src/models/rife_model.h"
#include "src/core/engine.h"
#include "tt/convert/ft_gguf_write.h"

#define DIR "build/scratch/test_rife_interp"
#define GGUF DIR "/rife.gguf"
#define INGOT DIR "/rife.gguf.ingot"
#define W 72
#define H 40
#define NT 3

static int failures;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); failures++; } } while (0)

static const float times[NT] = { 0.25f, 0.5f, 0.75f };
static uint8_t img[3][H * W * 3];  /* keyframes A, B, C */
static const pn_rife_ops *g_ops;    /* the op table the loaded model runs on */

static uint32_t rng = 12345u;
static float frand(void)
{
    rng = rng * 1664525u + 1013904223u;
    return (float)(rng >> 8) / 16777216.0f;
}

static int write_model(const char *path, const char *version)
{
    pn_rife_tensor_spec spec[PN_RIFE_TENSORS];
    ft_gguf_write_tensor t[PN_RIFE_TENSORS];
    float *data[PN_RIFE_TENSORS];
    ft_gguf_kv_buffer kv = { 0 };
    int32_t scales[PN_RIFE_BLOCKS], chans[PN_RIFE_BLOCKS];
    uint32_t pad = PN_RIFE_PAD_TO;
    pn_rife_expected(spec);
    for (int b = 0; b < PN_RIFE_BLOCKS; b++)
        scales[b] = pn_rife_scale_list[b], chans[b] = pn_rife_block_channels[b];
    ft_gguf_kv_add_string(&kv, "general.architecture", "rife");
    ft_gguf_kv_add_string(&kv, "rife.version", version);
    pn_gguf_kv_add_arr(&kv, "rife.scale_list", GGUF_TYPE_INT32, scales, PN_RIFE_BLOCKS);
    pn_gguf_kv_add_arr(&kv, "rife.block_channels", GGUF_TYPE_INT32, chans, PN_RIFE_BLOCKS);
    pn_gguf_kv_add_scalar(&kv, "rife.pad_to", GGUF_TYPE_UINT32, &pad);
    rng = 777u;
    for (int i = 0; i < PN_RIFE_TENSORS; i++) {
        const int64_t n = pn_rife_numel(&spec[i]);
        data[i] = malloc((size_t)n * sizeof(float));
        for (int64_t e = 0; e < n; e++)
            data[i][e] = (frand() - 0.5f) * 0.1f;
        t[i] = (ft_gguf_write_tensor){ spec[i].name, (uint32_t)spec[i].ndim, { 1, 1, 1, 1 }, 0u, data[i],
                                       (uint64_t)n * sizeof(float), NULL, NULL };
        for (int d = 0; d < spec[i].ndim; d++)
            t[i].dims[d] = (uint64_t)spec[i].shape[spec[i].ndim - 1 - d];
    }
    const int rc = ft_gguf_write_file(path, kv.bytes, kv.used, kv.count, t, PN_RIFE_TENSORS, 32);
    for (int i = 0; i < PN_RIFE_TENSORS; i++)
        free(data[i]);
    ft_gguf_kv_free(&kv);
    return rc;
}

/* The in-betweens of keyframes a -> b straight from the network on the C reference ops, as RGB8. */
static void expected_at(const uint8_t *a, const uint8_t *b, float scale, uint8_t out[NT][H * W * 3])
{
    pn_gguf_file *g = pn_gguf_open(GGUF);
    pn_rife_weights w;
    char err[256];
    static float fa[3 * H * W], fb[3 * H * W], fo[3 * H * W];
    CHECK(g && pn_rife_bind(g, &w, err, sizeof(err)) == 0);
    pn_rife_net *n = pn_rife_net_new(g_ops, w.t, H, W, w.pad_to, scale, err, sizeof(err));
    CHECK(n != NULL);
    for (int p = 0; p < H * W; p++)
        for (int c = 0; c < 3; c++) {
            fa[c * H * W + p] = (float)a[3 * p + c] / 255.0f;
            fb[c * H * W + p] = (float)b[3 * p + c] / 255.0f;
        }
    CHECK(pn_rife_net_set_image(n, 0, fa) == 0 && pn_rife_net_set_image(n, 1, fb) == 0);
    for (int i = 0; i < NT; i++) {
        CHECK(pn_rife_net_interp(n, times[i], fo, NULL, NULL) == 0);
        for (int p = 0; p < H * W; p++)
            for (int c = 0; c < 3; c++) {
                const float v = floorf(fo[c * H * W + p] * 255.0f + 0.5f);
                out[i][3 * p + c] = (uint8_t)(v < 0.0f ? 0.0f : v > 255.0f ? 255.0f : v);
            }
    }
    pn_rife_net_free(n);
    pn_gguf_close(g);
}

static void expected(const uint8_t *a, const uint8_t *b, uint8_t out[NT][H * W * 3])
{
    expected_at(a, b, 1.0f, out);
}

typedef struct {
    pn_model *m;  /* when set: status must say busy during a frame */
    int calls, stop_at, bad_order, not_busy;
    uint8_t got[NT][H * W * 3];
} sink;

static int on_frame(int i, float t, const uint8_t *rgb, void *user)
{
    sink *s = user;
    if (i != s->calls || i >= NT || t != times[i]) {
        s->bad_order = 1;
        return 1;
    }
    memcpy(s->got[i], rgb, sizeof(s->got[i]));
    if (s->m) {
        pn_model_status st;
        s->not_busy |= pn_model_status_get(s->m, &st) != 0 || !st.busy;
    }
    s->calls++;
    return i == s->stop_at;
}

static int gap_at(pn_model *m, const uint8_t *a, const uint8_t *b, float scale, sink *s, char *err)
{
    pn_interp_opts o = { a, b, W, H, times, NT, scale };
    memset(s, 0, sizeof(*s));
    s->m = m;
    s->stop_at = -1;
    return pn_interp_frames(m, &o, on_frame, s, err, 256);
}

static int gap(pn_model *m, const uint8_t *a, const uint8_t *b, sink *s, char *err)
{
    return gap_at(m, a, b, 1.0f, s, err);
}

/* n frames equal: exactly on the C reference; on BLAS (GEMM sums that depend on where the buffers sit) at most
 * 16 bytes off by 1. A wrong Head or slot is off by far more. */
static int frames_match(const uint8_t *got, const uint8_t *want, int n)
{
    const int exact = strcmp(g_ops->name, "cpu") == 0;
    int off = 0, worst = 0;
    for (size_t p = 0; p < (size_t)n * H * W * 3; p++) {
        const int d = abs((int)got[p] - (int)want[p]);
        off += d != 0;
        worst = d > worst ? d : worst;
    }
    return exact ? off == 0 : off <= 16 && worst <= 1;
}

static int same_frames(const sink *s, uint8_t want[NT][H * W * 3])
{
    return s->calls == NT && !s->bad_order && !s->not_busy && frames_match(s->got[0], want[0], NT);
}

static uint64_t heads(pn_model *m)
{
    return pn_rife_model_heads((pn_rife_model *)m->weights);
}

static void test_frames_and_heads(pn_model *m)
{
    static uint8_t want_ab[NT][H * W * 3], want_bc[NT][H * W * 3], want_half[NT][H * W * 3];
    static uint8_t copy_b[H * W * 3], copy_c[H * W * 3];
    static sink s;
    char err[256];
    expected(img[0], img[1], want_ab);
    expected(img[1], img[2], want_bc);
    CHECK(gap(m, img[0], img[1], &s, err) == 0 && same_frames(&s, want_ab));
    CHECK(heads(m) == 2);
    CHECK(gap(m, img[1], img[2], &s, err) == 0 && same_frames(&s, want_bc));  /* B shifts down */
    CHECK(heads(m) == 3);
    memcpy(copy_b, img[1], sizeof(copy_b));
    memcpy(copy_c, img[2], sizeof(copy_c));
    CHECK(gap(m, copy_b, copy_c, &s, err) == 0 && same_frames(&s, want_bc));  /* same bytes elsewhere */
    CHECK(heads(m) == 3);
    copy_b[7] ^= 0x40;  /* new content at the same address */
    CHECK(gap(m, copy_b, copy_c, &s, err) == 0 && s.calls == NT);
    CHECK(heads(m) == 4);
    CHECK(gap(m, img[0], img[1], &s, err) == 0 && same_frames(&s, want_ab));
    CHECK(heads(m) == 6);
    expected_at(img[0], img[1], 0.5f, want_half);
    CHECK(gap_at(m, img[0], img[1], 0.5f, &s, err) == 0 && same_frames(&s, want_half));  /* new net */
    CHECK(heads(m) == 8);
    pn_model_status st;
    CHECK(pn_model_status_get(m, &st) == 0 && strcmp(st.arch, "rife") == 0);
    CHECK(st.frames_total == 6 * NT && st.s_per_frame_last > 0.0 && !st.busy);
}

static void test_cancel(pn_model *m)
{
    static sink s;
    pn_model_status a, b;
    pn_interp_opts o = { img[0], img[1], W, H, times, NT, 1.0f };
    char err[256];
    memset(&s, 0, sizeof(s));
    s.stop_at = 1;
    pn_model_status_get(m, &a);
    CHECK(pn_interp_frames(m, &o, on_frame, &s, err, sizeof(err)) == 1);
    pn_model_status_get(m, &b);
    CHECK(s.calls == 2 && b.frames_total == a.frames_total + 2);
}

static void refused(pn_model *m, const pn_interp_opts *o, const char *want)
{
    static sink s;
    char err[256] = "";
    memset(&s, 0, sizeof(s));
    s.stop_at = -1;
    const int rc = pn_interp_frames(m, o, on_frame, &s, err, sizeof(err));
    if (rc != -1 || s.calls != 0 || !strstr(err, want)) {
        printf("FAIL refused(%s): rc %d, %d frames, err '%s'\n", want, rc, s.calls, err);
        failures++;
    }
}

static void test_refusals(pn_model *m)
{
    const uint32_t nan_bits = 0x7fc00000u;
    float tn[1];
    memcpy(tn, &nan_bits, sizeof(tn));
    const float t0[1] = { 0.0f }, t1[1] = { 1.0f };
    pn_interp_opts ok = { img[0], img[1], W, H, times, NT, 1.0f }, o;
    refused(NULL, &ok, "not a frame interpolation model");
    pn_model other = *m;
    other.config.arch = PN_ARCH_KOKORO;
    refused(&other, &ok, "not a frame interpolation model");
    refused(m, NULL, "missing");
    o = ok, o.rgb1 = NULL; refused(m, &o, "missing");
    o = ok, o.times = NULL; refused(m, &o, "missing");
    o = ok, o.width = 0; refused(m, &o, "frame size");
    o = ok, o.height = PN_RIFE_MAX_SIDE + 1; refused(m, &o, "frame size");
    o = ok, o.n_times = 0; refused(m, &o, "no times");
    o = ok, o.times = t0, o.n_times = 1; refused(m, &o, "not in (0, 1)");
    o = ok, o.times = t1, o.n_times = 1; refused(m, &o, "not in (0, 1)");
    o = ok, o.times = tn, o.n_times = 1; refused(m, &o, "not in (0, 1)");
    o = ok, o.scale = 0.7f; refused(m, &o, "scale");
    char err[256] = "";
    pn_open_opts oo = { .profile = "cpu" };
    CHECK(write_model(DIR "/bad.gguf", "4.26") == 0);
    CHECK(pn_open(DIR "/bad.gguf", &oo, err, sizeof(err)) == NULL && strstr(err, "4.26"));
    unlink(DIR "/bad.gguf");
}

static void test_ingot(void)
{
    static uint8_t want[NT][H * W * 3];
    static sink s;
    char err[256] = "";
    ingot_encode_options opt = { .threads = 1 };
    ingot_encode_stats st;
    pn_open_opts oo = { .profile = "cpu" };
    CHECK(ingot_encode_file(GGUF, INGOT, &opt, &st) == 0);
    pn_model *m = pn_open(INGOT, &oo, err, sizeof(err));
    CHECK(m != NULL && pn_model_caps(m) == PN_CAP_INTERPOLATE);
    if (!m)
        return;
    expected(img[1], img[2], want);
    CHECK(gap(m, img[1], img[2], &s, err) == 0 && same_frames(&s, want));
    pn_model_free(m);
    unlink(INGOT);
}

static int write_png(const char *path, const uint8_t *rgb)
{
    unsigned char *png = NULL;
    size_t n = 0;
    FILE *f = NULL;
    int ok = pn_png_encode(rgb, W, H, &png, &n) == 0 && (f = fopen(path, "wb")) && fwrite(png, 1, n, f) == n;
    if (f)
        ok &= fclose(f) == 0;
    free(png);
    return ok ? 0 : -1;
}

static int frame_is(const char *path, const uint8_t *want)
{
    FILE *f = fopen(path, "rb");
    static unsigned char buf[1 << 16];
    uint8_t *rgb = NULL;
    int w = 0, h = 0, same = 0;
    if (!f)
        return 0;
    const size_t n = fread(buf, 1, sizeof(buf), f);
    fclose(f);
    if (pn_png_decode(buf, n, &rgb, &w, &h, NULL) == 0)
        same = w == W && h == H && frames_match(rgb, want, 1);
    free(rgb);
    unlink(path);
    return same;
}

#ifdef USE_CUDA
/* The default placement in a CUDA build: one die (backend "cuda"), its frames within 50 dB PSNR of the host's. */
static void test_die(pn_model *host)
{
    static sink s;
    static uint8_t want[NT][H * W * 3];
    char err[256] = "";
    pn_model_status st;
    pn_model *m = pn_open(GGUF, NULL, err, sizeof(err));
    CHECK(m != NULL);
    if (!m) {
        printf("die: %s\n", err);
        return;
    }
    CHECK(pn_model_status_get(m, &st) == 0 && strcmp(st.backend, "cuda") == 0);
    CHECK(gap(host, img[0], img[1], &s, err) == 0 && s.calls == NT);
    memcpy(want, s.got, sizeof(want));
    CHECK(gap(m, img[0], img[1], &s, err) == 0 && s.calls == NT && !s.not_busy);
    double se = 0.0;
    for (size_t p = 0; p < sizeof(want); p++) {
        const double d = (double)s.got[0][p] - (double)want[0][p];
        se += d * d;
    }
    const double psnr = se == 0.0 ? 99.0 : 10.0 * log10(255.0 * 255.0 / (se / (double)sizeof(want)));
    printf("die vs host: %.2f dB\n", psnr);
    CHECK(psnr >= 50.0);
    pn_model_free(m);
}
#endif

static void test_cli(void)
{
    static uint8_t want[NT][H * W * 3];
    char *ok[] = { "interpolate", "--cpu", "--model", GGUF, "--a", DIR "/a.png", "--b", DIR "/b.png", "--n", "3",
                   "--out", DIR "/out", NULL };
    char *both[] = { "interpolate", "--cpu", "--model", GGUF, "--a", DIR "/a.png", "--b", DIR "/b.png", "--n", "3",
                     "--times", "0.5", "--out", DIR "/out", NULL };
    char *small[] = { "interpolate", "--cpu", "--model", GGUF, "--a", DIR "/a.png", "--b", DIR "/s.png", "--times",
                      "0.5", "--out", DIR "/out", NULL };
    static uint8_t tiny[H * W * 3];
    unsigned char *png = NULL;
    size_t n = 0;
    FILE *f;
    CHECK(write_png(DIR "/a.png", img[0]) == 0 && write_png(DIR "/b.png", img[1]) == 0);
    CHECK(pn_png_encode(tiny, W - 8, H, &png, &n) == 0 && (f = fopen(DIR "/s.png", "wb")) &&
          fwrite(png, 1, n, f) == n && fclose(f) == 0);
    free(png);
    expected(img[0], img[1], want);
    CHECK(pn_rife_cli_main(12, ok) == 0);
    CHECK(frame_is(DIR "/out/frame_01.png", want[0]));
    CHECK(frame_is(DIR "/out/frame_02.png", want[1]));
    CHECK(frame_is(DIR "/out/frame_03.png", want[2]));
    CHECK(pn_rife_cli_main(14, both) == 2);
    CHECK(pn_rife_cli_main(12, small) == 1);
    unlink(DIR "/a.png");
    unlink(DIR "/b.png");
    unlink(DIR "/s.png");
    rmdir(DIR "/out");
}

int main(void)
{
    char err[256] = "";
    mkdir("build", 0755);
    mkdir("build/scratch", 0755);
    mkdir(DIR, 0755);
    rng = 4242u;
    for (int k = 0; k < 3; k++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                for (int c = 0; c < 3; c++)  /* a soft pattern moving right, plus noise */
                    img[k][(y * W + x) * 3 + c] = (uint8_t)(
                        127.0f + 90.0f * sinf(0.21f * (float)(x - 3 * k) + 0.9f * (float)c) * cosf(0.17f * (float)y) +
                        20.0f * (frand() - 0.5f));
    CHECK(write_model(GGUF, "4.25") == 0);
    pn_open_opts oo = { .profile = "cpu" };
    pn_model *m = pn_open(GGUF, &oo, err, sizeof(err));
    if (!m) {
        printf("FAIL pn_open: %s\n", err);
        return 1;
    }
    g_ops = pn_rife_model_ops((pn_rife_model *)m->weights);
    printf("ops: %s\n", g_ops->name);
    CHECK(pn_model_caps(m) == PN_CAP_INTERPOLATE);
    test_frames_and_heads(m);
    test_cancel(m);
    test_refusals(m);
#ifdef USE_CUDA
    test_die(m);
#endif
    pn_model_free(m);
    test_ingot();
    test_cli();
    unlink(GGUF);
    rmdir(DIR);
    printf("%s (%d failures)\n", failures ? "FAIL test_rife_interp" : "ok test_rife_interp", failures);
    return failures ? 1 : 0;
}
