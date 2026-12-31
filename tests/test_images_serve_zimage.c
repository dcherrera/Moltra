/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_images_serve_zimage.c — the engine's image path on a tiny synthetic Z-Image (the CPU), no fakes
 *
 *   A. pn_load reports PN_CAP_IMAGE; pn_image_generate's text-to-image equals `moltra image` (same prompt, seed,
 *      size) byte for byte; the same seed again is the same image, another seed another;
 *   B. image-to-image and inpaint equal `moltra image --init [--mask]` byte for byte (the init resized, the
 *      default strengths 0.6 / 1.0); inpaint keeps every pixel outside the mask;
 *   C. on_step cancels (1); refusals: another step count, a mask without an init, strength 1.5, a size not a
 *      multiple of 16, a model that makes no images;
 *   D. POST /v1/images/generations through oai_images_answer with the engine's backend: 200, the PNG equals
 *      pn_image_generate's image.
 *
 * Red proof (by hand): drop the paste-back in zimage_api.c and B fails; pass on_step's result through
 * unchecked and C's cancel fails; keep the text encoder on the CPU (zim_te_resident) and A fails.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/image/png.h"
#include "../src/image/rgb.h"
#include "../src/models/zimage.h"
#include "../src/serve/base64.h"
#include "../src/serve/json_reader.h"
#include "../src/serve/openai_images.h"
#include "zimage_tiny.h"

#define DIR "build/test_images_serve_zimage"
#define ZPATH DIR "/tiny_zimage.gguf"
#define W 256
#define H 256

static int g_failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_failed++; \
    } else { \
        printf("  ok: %s\n", (msg)); \
    } \
} while (0)

static tz_model TZ;

static uint8_t *read_png(const char *path, int *w, int *h) {
    FILE *f = fopen(path, "rb");
    static unsigned char buf[1 << 22];
    size_t n = f ? fread(buf, 1, sizeof(buf), f) : 0;
    if (f)
        fclose(f);
    uint8_t *rgb = NULL;
    return n && pn_png_decode(buf, n, &rgb, w, h, NULL) == 0 ? rgb : NULL;
}

static int write_png(const char *path, const uint8_t *rgb, int w, int h) {
    unsigned char *png = NULL;
    size_t n = 0;
    FILE *f = pn_png_encode(rgb, w, h, &png, &n) == 0 ? fopen(path, "wb") : NULL;
    int ok = f && fwrite(png, 1, n, f) == n;
    if (f)
        fclose(f);
    free(png);
    return ok ? 0 : -1;
}

/* `moltra image` with extra args into DIR/name, decoded (W x H expected). */
static uint8_t *cli(const char *name, const char *const *extra) {
    char out[256];
    snprintf(out, sizeof out, DIR "/%s", name);
    char *argv[32] = { "image", "--model", ZPATH, "--prompt", "a red fox", "--seed", "11", "-o", out };
    int argc = 9;
    for (int i = 0; extra && extra[i] && argc < 31; i++)
        argv[argc++] = (char *)extra[i];
    if (pn_zimage_cli_main(argc, argv) != 0)
        return NULL;
    int w = 0, h = 0;
    uint8_t *rgb = read_png(out, &w, &h);
    if (rgb && (w != W || h != H))
        free(rgb), rgb = NULL;
    return rgb;
}

/* The route's answer on a thread (the reply is larger than a socket buffer); the caller reads. */
typedef struct {
    int fd, n;
    const oai_images_target *t;
    const pn_im_request *ir;
    const char *finish;
} answer_job;

static void *answer(void *arg) {
    answer_job *j = arg;
    j->finish = oai_images_answer(j->fd, j->t, j->ir, &j->n);
    close(j->fd);
    return NULL;
}

static int stop_at;
static int on_step(int step, int n, void *user) {
    (void)n, (void)user;
    return stop_at && step >= stop_at;
}

static void test_engine(pn_model *m) {
    CHECK((pn_model_caps(m) & PN_CAP_IMAGE) != 0, "A: the model reports PN_CAP_IMAGE");
    pn_image_opts o = { "a red fox", W, H, 11, 0, NULL, 0, 0, 0.0, NULL };
    pn_image_result a = {0}, b = {0}, c = {0};
    char err[256];
    CHECK(pn_image_generate(m, &o, on_step, NULL, &a, err, sizeof err) == 0 && a.rgb && a.width == W, "A: t2i");
    CHECK(!((zim_model *)m->weights)->te && pn_image_max_pixels(m) == 0,
          "A: on the CPU the text encoder is unloaded after the prompt; no size limit of its own");
    const char *const t2i[] = { "--size", "256x256", NULL };
    uint8_t *ref = cli("t2i.png", t2i);
    CHECK(ref && a.rgb && memcmp(ref, a.rgb, (size_t)W * H * 3) == 0, "A: t2i equals moltra image byte for byte");
    free(ref);
    CHECK(pn_image_generate(m, &o, NULL, NULL, &b, err, sizeof err) == 0 && memcmp(a.rgb, b.rgb, (size_t)W * H * 3) == 0,
          "A: the same seed is the same image");
    o.seed = 12;
    CHECK(pn_image_generate(m, &o, NULL, NULL, &c, err, sizeof err) == 0 && memcmp(a.rgb, c.rgb, (size_t)W * H * 3) != 0,
          "A: another seed another image");
    pn_image_result_free(&b), pn_image_result_free(&c);

    /* B: the init is a 300 x 280 image (resized), the mask its right half */
    enum { IW = 300, IH = 280 };
    uint8_t *init = malloc((size_t)IW * IH * 3), *mask = malloc((size_t)IW * IH), *mrgb = malloc((size_t)IW * IH * 3);
    for (int i = 0; i < IW * IH; i++) {
        for (int k = 0; k < 3; k++)
            init[3 * i + k] = (uint8_t)((i * 13 + k * 71) & 0xff);
        mask[i] = (i % IW) >= IW / 2;
        memset(mrgb + 3 * i, mask[i] ? 255 : 0, 3);
    }
    write_png(DIR "/init.png", init, IW, IH);
    write_png(DIR "/mask.png", mrgb, IW, IH);
    o = (pn_image_opts){ "a red fox", W, H, 11, 0, init, IW, IH, 0.0, NULL };
    const char *const i2i[] = { "--size", "256x256", "--init", DIR "/init.png", NULL };
    ref = cli("i2i.png", i2i);
    CHECK(pn_image_generate(m, &o, NULL, NULL, &b, err, sizeof err) == 0 && ref &&
          memcmp(ref, b.rgb, (size_t)W * H * 3) == 0, "B: image-to-image equals moltra image --init");
    free(ref);
    o.mask = mask;
    const char *const inp[] = { "--size", "256x256", "--init", DIR "/init.png", "--mask", DIR "/mask.png", NULL };
    ref = cli("inp.png", inp);
    CHECK(pn_image_generate(m, &o, NULL, NULL, &c, err, sizeof err) == 0 && ref &&
          memcmp(ref, c.rgb, (size_t)W * H * 3) == 0, "B: inpaint equals moltra image --init --mask");
    free(ref);
    /* kept pixels: the resized init, outside the resized mask (the left half; the column at the edge is mixed) */
    uint8_t *small = malloc((size_t)W * H * 3);
    pn_u8_resize_lanczos(init, IW, IH, 3, small, W, H);
    int kept = c.rgb != NULL, changed = 0;
    for (int y = 0; kept && y < H; y++)
        for (int x = 0; x < W / 2 - 4; x++)
            kept &= memcmp(c.rgb + 3 * (y * W + x), small + 3 * (y * W + x), 3) == 0;
    for (int y = 0; c.rgb && y < H; y++)
        for (int x = W / 2 + 12; x < W; x++)
            changed |= memcmp(c.rgb + 3 * (y * W + x), small + 3 * (y * W + x), 3) != 0;
    CHECK(kept && changed, "B: inpaint keeps every pixel outside the mask, repaints inside");
    free(small);
    pn_image_result_free(&b), pn_image_result_free(&c);

    /* C */
    o = (pn_image_opts){ "a red fox", W, H, 11, 0, NULL, 0, 0, 0.0, NULL };
    stop_at = 3;
    CHECK(pn_image_generate(m, &o, on_step, NULL, &b, err, sizeof err) == 1 && !b.rgb, "C: on_step cancels");
    stop_at = 0;
    o.steps = 4;
    CHECK(pn_image_generate(m, &o, NULL, NULL, &b, err, sizeof err) == -1 && strstr(err, "steps"), "C: another step count");
    o.steps = 0, o.mask = mask;
    CHECK(pn_image_generate(m, &o, NULL, NULL, &b, err, sizeof err) == -1, "C: a mask without an init");
    o = (pn_image_opts){ "a red fox", W, H, 11, 0, init, IW, IH, 1.5, NULL };
    CHECK(pn_image_generate(m, &o, NULL, NULL, &b, err, sizeof err) == -1, "C: strength 1.5");
    o = (pn_image_opts){ "a red fox", 250, H, 11, 0, NULL, 0, 0, 0.0, NULL };
    CHECK(pn_image_generate(m, &o, NULL, NULL, &b, err, sizeof err) == -1, "C: a size not a multiple of 16");
    CHECK(pn_image_generate(NULL, &o, NULL, NULL, &b, err, sizeof err) == -1, "C: no model");
    free(init), free(mask), free(mrgb);

    /* D: the route with the engine's backend */
    oai_images_set_backend(oai_images_engine_backend());
    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    oai_images_target t = { "z", m, &lock };
    pn_im_request *ir = malloc(sizeof *ir);
    pn_im_refusal why;
    const char *json = "{\"prompt\":\"a red fox\",\"size\":\"256x256\",\"seed\":11}";
    int sv[2];
    pthread_t th;
    answer_job aj = { -1, 0, &t, ir, NULL };
    if (ir && pn_im_generation_parse(json, strlen(json), ir, &why) == 0 && socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0 &&
        (aj.fd = sv[1], pthread_create(&th, NULL, answer, &aj) == 0)) {
        static char reply[1 << 22];
        size_t len = 0;
        ssize_t r;
        while (len < sizeof reply - 1 && (r = read(sv[0], reply + len, sizeof reply - 1 - len)) > 0)
            len += (size_t)r;
        reply[len] = '\0';
        close(sv[0]);
        pthread_join(th, NULL);
        const char *finish = aj.finish;
        const int n = aj.n;
        const char *body = strstr(reply, "\r\n\r\n");
        jr_value *root = body ? jr_parse(body + 4) : NULL;
        size_t pn = 0;
        unsigned char *png = pn_base64_decode(jr_as_string(jr_object_get(jr_array_get(jr_object_get(root, "data"), 0),
                                                                          "b64_json")), &pn);
        uint8_t *rgb = NULL;
        int w = 0, h = 0;
        CHECK(finish && strcmp(finish, "stop") == 0 && n == 1 && png && pn_png_decode(png, pn, &rgb, &w, &h, NULL) == 0 &&
              w == W && h == H && a.rgb && memcmp(rgb, a.rgb, (size_t)W * H * 3) == 0,
              "D: the route's PNG is pn_image_generate's image");
        free(png), free(rgb);
        jr_free(root);
    } else {
        CHECK(0, "D: the request");
    }
    free(ir);
    oai_images_set_backend(NULL);
    pn_image_result_free(&a);
}

int main(void) {
    printf("test_images_serve_zimage\n");
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    (void)tz_get;
    tz_build(&TZ);
    if (tz_write(&TZ, ZPATH, NULL) != 0 || tz_write_qwen3(&TZ, DIR "/tiny_qwen3.gguf") != 0) {
        printf("cannot write the tiny model\n");
        return 1;
    }
    pn_model *m = pn_load(ZPATH);
    CHECK(m != NULL, "pn_load the tiny Z-Image");
    if (m)
        test_engine(m);
    pn_model *chat = pn_load(DIR "/tiny_qwen3.gguf");
    pn_image_opts o = { "x", W, H, 1, 0, NULL, 0, 0, 0.0, NULL };
    pn_image_result r = {0};
    char err[128];
    CHECK(chat && !(pn_model_caps(chat) & PN_CAP_IMAGE) && pn_image_generate(chat, &o, NULL, NULL, &r, err, sizeof err) == -1,
          "C: a model that makes no images");
    pn_model_free(chat);
    pn_model_free(m);
    tz_free(&TZ);
    printf(g_failed ? "FAILED: %d\n" : "all passed\n", g_failed);
    return g_failed ? 1 : 0;
}
